//! RW-3 (docs/design/rw3-slots.md): write-time state per (entity, attribute),
//! on E27/E28's units and measure. Reader-free.
//!
//! Given structure: one slot per (entity, attribute) a question can ask about;
//! an event's candidate slots are those of the entities its text names (word
//! match against the domain's entity list). Learned: the write policy, i.e.
//! for each candidate slot, whether this event overwrites it. A slot holds the
//! last event written to it; a question reads its (entity, attribute) slot.
//!
//!   MODGRAD_BACKEND=cpu rw3_slots --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!                                 [--e28-rows benchmarks/e28_token_key/test/rows.jsonl]
//!
//! Policy input, per (event, named entity): the frozen SmolLM2-360M hidden
//! state after block 22 at the entity's tokens (mean) and at the event's last
//! token, plus the mention's relative position; z-scored with Train statistics.
//! Policy: MLP → one logit per attribute (PEOPLE place, PEOPLE manager, INVENTORY location).
//!
//! Arms:
//! - RULE-ALL: every candidate slot is written (a slot = the last event naming its entity).
//! - RULE-FIRST: only the first-named entity's slots.
//! - SUP: the policy trained on the simulator's change log (Train split).
//! - RL: the policy trained on the questions alone, no log. The reward of a slot is 1 if the
//!   event it finally holds set the asked key to its current value. With independent write
//!   decisions P(final = i) = p_i · Π_{j later} (1 − p_j), so the expected reward is exact;
//!   the loss is −log of it. Only the slots a Train question asks about give a signal.
//! - ORACLE: written from the log (harness check, must be 100%).

use std::io::Write;
use std::path::PathBuf;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::FrozenLm;
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::state_track::{build_split, slot_entities, Domain, Split, Unit};

const LAYER: usize = 21; // hidden state after block 22
const HID: usize = 256;
const N_ATTR: usize = 3;

/// Byte offset of the first whole-word occurrence of `name` in `text`.
fn find_word(text: &str, name: &str) -> Option<usize> {
    let b = text.as_bytes();
    let mut from = 0;
    while let Some(i) = text[from..].find(name) {
        let s = from + i;
        let e = s + name.len();
        let left = s == 0 || !b[s - 1].is_ascii_alphanumeric();
        let right = e == b.len() || !b[e].is_ascii_alphanumeric();
        if left && right { return Some(s); }
        from = s + 1;
    }
    None
}

/// Global attribute id of a domain's attribute.
fn attr_id(d: Domain, a: usize) -> usize { match d { Domain::People => a, _ => 2 } }

/// One candidate: an (event, named entity) pair of a unit.
struct Cand { event: usize, entity: usize, first: bool, heldout_tpl: bool }

struct UnitData {
    domain: Domain,
    cands: Vec<Cand>,
    /// `[cands × feat]`
    x: Vec<f32>,
    /// Per candidate and domain attribute: the log says this event changes that key.
    y: Vec<Vec<bool>>,
    n_attr: usize,
}

fn key_of(d: Domain, entity: usize, a: usize) -> String { let (names, suf) = slot_entities(d); format!("{}{}", names[entity], suf[a]) }

fn extract(lm: &FrozenLm, u: &Unit, dim: usize) -> UnitData {
    let (names, suf) = slot_entities(u.domain);
    let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
    let toks: Vec<Vec<u32>> = lines.iter().map(|l| lm.encode(l)).collect();
    let hid = lm.token_hidden_packed(&toks, LAYER);
    let (mut cands, mut x, mut y) = (Vec::new(), Vec::new(), Vec::new());
    for (e, line) in lines.iter().enumerate() {
        let t = toks[e].len();
        let h = &hid[e];
        let mut found: Vec<(usize, usize)> = names.iter().enumerate().filter_map(|(i, n)| find_word(line, n).map(|s| (s, i))).collect();
        found.sort();
        let heldout_tpl = line.contains("->") || line.starts_with("Log:") || line.starts_with("Org change:");
        for (rank, &(s, ent)) in found.iter().enumerate() {
            let a = lm.encode(&line[..s]).len().min(t - 1);
            let b = lm.encode(&line[..s + names[ent].len()]).len().clamp(a + 1, t);
            let mut f = vec![0.0f32; 2 * dim + 1];
            for k in a..b { for j in 0..dim { f[j] += h[k * dim + j] / (b - a) as f32; } }
            f[dim..2 * dim].copy_from_slice(&h[(t - 1) * dim..t * dim]);
            f[2 * dim] = a as f32 / t as f32;
            x.extend_from_slice(&f);
            y.push((0..suf.len()).map(|at| { let k = key_of(u.domain, ent, at); u.ep.changes.iter().any(|(ev, key)| *ev == e && *key == k) }).collect());
            cands.push(Cand { event: e, entity: ent, first: rank == 0, heldout_tpl });
        }
    }
    UnitData { domain: u.domain, cands, x, y, n_attr: suf.len() }
}

/// The asked slot of a question: (entity, attribute) of its domain.
fn asked(d: Domain, text: &str, kind: &str) -> Option<(usize, usize)> {
    let (names, _) = slot_entities(d);
    let ent = names.iter().enumerate().filter_map(|(i, n)| find_word(text, n).map(|s| (s, i))).min()?.1;
    Some((ent, if kind == "manager" { 1 } else { 0 }))
}

struct Mlp { din: usize, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>, m: Vec<Vec<f32>>, v: Vec<Vec<f32>>, t: i32 }

fn gelu(x: f32) -> f32 { 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()) }
fn gelu_grad(x: f32) -> f32 { let t = (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh(); 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.797_884_6 * (1.0 + 3.0 * 0.044715 * x * x) }
fn sigmoid(z: f32) -> f32 { 1.0 / (1.0 + (-z).exp()) }

impl Mlp {
    fn new(din: usize, seed: u64) -> Self {
        let mut r = SimpleRng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x3107));
        let b = 1.0 / (din as f32).sqrt();
        let w1: Vec<f32> = (0..HID * din).map(|_| (r.next_f32() * 2.0 - 1.0) * b).collect();
        let b2 = 1.0 / (HID as f32).sqrt();
        let w2: Vec<f32> = (0..N_ATTR * HID).map(|_| (r.next_f32() * 2.0 - 1.0) * b2).collect();
        let sizes = [HID * din, HID, N_ATTR * HID, N_ATTR];
        Self { din, w1, b1: vec![0.0; HID], w2, b2: vec![0.0; N_ATTR], m: sizes.iter().map(|&n| vec![0.0; n]).collect(), v: sizes.iter().map(|&n| vec![0.0; n]).collect(), t: 0 }
    }
    /// Pre-activations `[n × HID]` and logits `[n × N_ATTR]`.
    fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n = x.len() / self.din;
        let mut pre = vec![0.0f32; n * HID];
        let mut z = vec![0.0f32; n * N_ATTR];
        for i in 0..n {
            let xi = &x[i * self.din..(i + 1) * self.din];
            for h in 0..HID { pre[i * HID + h] = self.b1[h] + self.w1[h * self.din..(h + 1) * self.din].iter().zip(xi).map(|(a, b)| a * b).sum::<f32>(); }
            for a in 0..N_ATTR { z[i * N_ATTR + a] = self.b2[a] + (0..HID).map(|h| self.w2[a * HID + h] * gelu(pre[i * HID + h])).sum::<f32>(); }
        }
        (pre, z)
    }
    /// One Adam step from d loss / d logits.
    fn step(&mut self, x: &[f32], pre: &[f32], dz: &[f32], lr: f32) {
        let n = x.len() / self.din;
        let mut g = [vec![0.0f32; HID * self.din], vec![0.0f32; HID], vec![0.0f32; N_ATTR * HID], vec![0.0f32; N_ATTR]];
        for i in 0..n {
            let mut dh = vec![0.0f32; HID];
            for a in 0..N_ATTR {
                let d = dz[i * N_ATTR + a];
                if d == 0.0 { continue; }
                g[3][a] += d;
                for h in 0..HID { g[2][a * HID + h] += d * gelu(pre[i * HID + h]); dh[h] += d * self.w2[a * HID + h]; }
            }
            let xi = &x[i * self.din..(i + 1) * self.din];
            for h in 0..HID {
                let d = dh[h] * gelu_grad(pre[i * HID + h]);
                if d == 0.0 { continue; }
                g[1][h] += d;
                for (gw, xv) in g[0][h * self.din..(h + 1) * self.din].iter_mut().zip(xi) { *gw += d * xv; }
            }
        }
        let norm = g.iter().flatten().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        self.t += 1;
        let (c1, c2) = (1.0 - 0.9f32.powi(self.t), 1.0 - 0.999f32.powi(self.t));
        let ps: [&mut Vec<f32>; 4] = [&mut self.w1, &mut self.b1, &mut self.w2, &mut self.b2];
        for (k, p) in ps.into_iter().enumerate() {
            for i in 0..p.len() {
                let gi = g[k][i] * scale;
                self.m[k][i] = 0.9 * self.m[k][i] + 0.1 * gi;
                self.v[k][i] = 0.999 * self.v[k][i] + 0.001 * gi * gi;
                p[i] -= lr * (self.m[k][i] / c1) / ((self.v[k][i] / c2).sqrt() + 1e-8);
            }
        }
    }
}

/// Final slot contents under write decisions `w[cand][attr]`: slot (entity, attr) → last written event.
fn slots(d: &UnitData, w: &dyn Fn(usize, usize) -> bool) -> std::collections::HashMap<(usize, usize), usize> {
    let mut s = std::collections::HashMap::new();
    for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr { if w(i, a) { s.insert((c.entity, a), c.event); } } }
    s
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let out = PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (n_train, n_test, epochs) = (num("--train-episodes", 100), num("--test-episodes", 60), num("--epochs", 30));

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let dim = lm.model.config.model_dim.get();
    let din = 2 * dim + 1;

    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split(&doms, n_train, &[40, 60, 80], 1, Split::Train);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    let t0 = std::time::Instant::now();
    let feats = |units: &[Unit], label: &str| -> Vec<UnitData> {
        units.iter().enumerate().map(|(i, u)| {
            if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun to redo)"); std::process::exit(3); }
            if i % 20 == 0 { eprintln!("{label} features: unit {i}/{} ({:.0}s)", units.len(), t0.elapsed().as_secs_f32()); }
            extract(&lm, u, dim)
        }).collect()
    };
    let mut train = feats(&train_u, "train");
    let mut test = feats(&test_u, "test");

    // z-score with Train statistics.
    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in &train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for d in train.iter_mut().chain(test.iter_mut()) { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }

    // How often the log's changing entity is among the candidates (mention coverage).
    let cover = |units: &[Unit], data: &[UnitData]| -> f64 {
        let (mut hit, mut tot) = (0usize, 0usize);
        for (u, d) in units.iter().zip(data) {
            let (names, suf) = slot_entities(u.domain);
            for (ev, key) in &u.ep.changes {
                let Some((ent, at)) = names.iter().enumerate().find_map(|(i, n)| suf.iter().position(|s| format!("{n}{s}") == *key).map(|a| (i, a))) else { continue };
                tot += 1;
                hit += usize::from(d.cands.iter().zip(&d.y).any(|(c, y)| c.event == *ev && c.entity == ent && y[at]));
            }
        }
        hit as f64 / tot.max(1) as f64
    };
    eprintln!("train: {} units, {} candidates | test: {} units, {} candidates | change coverage train {:.4} test {:.4}",
        train.len(), n, test.len(), test.iter().map(|d| d.cands.len()).sum::<usize>(), cover(&train_u, &train), cover(&test_u, &test));

    // Train the two learned arms, 3 seeds each.
    let lr = 1e-3f32;
    let mut models: Vec<(String, Mlp)> = Vec::new();
    for arm in ["SUP", "RL"] { for seed in 0..3u64 {
        let mut m = Mlp::new(din, seed);
        let mut order: Vec<usize> = (0..train.len()).collect();
        let mut rng = SimpleRng::new(seed + 77);
        for ep in 0..epochs {
            for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
            let mut tot = 0.0f64;
            for &ui in &order {
                let (d, u) = (&train[ui], &train_u[ui]);
                let (pre, z) = m.forward(&d.x);
                let mut dz = vec![0.0f32; z.len()];
                if arm == "SUP" {
                    let k = (d.cands.len() * d.n_attr).max(1) as f32;
                    for i in 0..d.cands.len() { for a in 0..d.n_attr {
                        let g = attr_id(d.domain, a);
                        let p = sigmoid(z[i * N_ATTR + g]);
                        let y = if d.y[i][a] { 1.0 } else { 0.0 };
                        tot -= (if d.y[i][a] { p } else { 1.0 - p }).max(1e-9).ln() as f64 / k as f64;
                        dz[i * N_ATTR + g] = (p - y) / k;
                    } }
                } else {
                    // Reward from the questions alone: the asked slot's final event must be a value event.
                    let qs: Vec<((usize, usize), &Vec<usize>)> = u.ep.questions.iter().filter(|q| q.last_event.is_some())
                        .filter_map(|q| asked(d.domain, &q.text, q.kind).map(|s| (s, &q.value_events))).collect();
                    let k = qs.len().max(1) as f32;
                    for ((ent, a), good) in qs {
                        let g = attr_id(d.domain, a);
                        let idx: Vec<usize> = (0..d.cands.len()).filter(|&i| d.cands[i].entity == ent).collect();
                        let p: Vec<f32> = idx.iter().map(|&i| sigmoid(z[i * N_ATTR + g])).collect();
                        // P(final = i) = p_i · Π_{j > i} (1 − p_j)
                        let mut pf = vec![0.0f32; idx.len()];
                        let mut later = 1.0f32;
                        for i in (0..idx.len()).rev() { pf[i] = p[i] * later; later *= 1.0 - p[i]; }
                        let r: f32 = (0..idx.len()).filter(|&i| good.contains(&d.cands[idx[i]].event)).map(|i| pf[i]).sum();
                        if !(0..idx.len()).any(|i| good.contains(&d.cands[idx[i]].event)) { continue; }
                        let r = r.max(1e-6);
                        tot -= r.ln() as f64 / k as f64;
                        // d(−log R)/dz_k = −(1/R) Σ_{i good} P_i · ((1 − p_k)[k = i] − p_k [k > i])
                        for kk in 0..idx.len() {
                            let mut s = 0.0f32;
                            for i in 0..idx.len() { if !good.contains(&d.cands[idx[i]].event) { continue; }
                                if kk == i { s += pf[i] * (1.0 - p[kk]); } else if kk > i { s -= pf[i] * p[kk]; } }
                            dz[idx[kk] * N_ATTR + g] += -s / r / k;
                        }
                    }
                }
                m.step(&d.x, &pre, &dz, lr);
            }
            if ep % 5 == 4 || ep + 1 == epochs { eprintln!("{arm} s{seed} epoch {} mean loss {:.4}", ep + 1, tot / train.len() as f64); }
        }
        models.push((format!("{arm}-S{seed}"), m));
    } }

    // Evaluate on Test.
    let arms: Vec<String> = ["ORACLE", "RULE-ALL", "RULE-FIRST"].iter().map(|s| s.to_string()).chain(models.iter().map(|(n, _)| n.clone())).collect();
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    // decision quality vs the log, per learned model: (tp, fp, fn) overall and on held-out-template events
    let mut conf = vec![[[0usize; 3]; 2]; models.len()];
    let mut n_rows = 0;
    for (ui, (u, d)) in test_u.iter().zip(&test).enumerate() {
        let zs: Vec<Vec<f32>> = models.iter().map(|(_, m)| m.forward(&d.x).1).collect();
        for (mi, z) in zs.iter().enumerate() { for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr {
            let w = z[i * N_ATTR + attr_id(d.domain, a)] > 0.0;
            let k = if w && d.y[i][a] { 0 } else if w { 1 } else if d.y[i][a] { 2 } else { continue };
            conf[mi][0][k] += 1;
            if c.heldout_tpl { conf[mi][1][k] += 1; }
        } } }
        let mut tables = vec![slots(d, &|i, a| d.y[i][a]), slots(d, &|_, _| true), slots(d, &|i, _| d.cands[i].first)];
        for z in &zs { tables.push(slots(d, &|i, a| z[i * N_ATTR + attr_id(d.domain, a)] > 0.0)); }
        for q in &u.ep.questions {
            let Some(last) = q.last_event else { continue };
            let slot = asked(d.domain, &q.text, q.kind);
            let got: Vec<Option<usize>> = tables.iter().map(|t| slot.and_then(|s| t.get(&s).copied())).collect();
            writeln!(f, "{}", serde_json::json!({"unit": ui, "domain": d.domain.label(), "kind": q.kind, "bin": q.age.bin(), "question": q.text, "last": last,
                "arms": arms, "exact": got.iter().map(|g| *g == Some(last)).collect::<Vec<_>>(),
                "value": got.iter().map(|g| g.map_or(false, |e| q.value_events.contains(&e))).collect::<Vec<_>>()})).unwrap();
            n_rows += 1;
        }
    }
    let prf = |c: [usize; 3]| { let (p, r) = (c[0] as f64 / (c[0] + c[1]).max(1) as f64, c[0] as f64 / (c[0] + c[2]).max(1) as f64); format!("P {:.3} R {:.3} F1 {:.3}", p, r, 2.0 * p * r / (p + r).max(1e-9)) };
    let mut s = format!("RW-3 | Test seed 0 | {} units | {n_rows} questions with a single answering event | train {} units, {epochs} epochs\n", test.len(), train.len());
    for (mi, (n, _)) in models.iter().enumerate() { s += &format!("write decisions vs log, {n}: all events {} | held-out-template events {}\n", prf(conf[mi][0]), prf(conf[mi][1])); }
    std::fs::write(out.join("decisions.txt"), &s).unwrap();
    print!("{s}");
}

//! RW-3b (docs/design/rw3b-judgement.md): the frozen LM's own yes/no reading of each
//! (event, entity, attribute) as input to RW-3's write policy. Reader-free; same
//! units, candidates, slots and measure as RW-3 (`rw3_slots`).
//!
//!   MODGRAD_BACKEND=cpu rw3b_judge --out DIR [--train-episodes 100] [--test-episodes 60] [--epochs 30]
//!
//! Judgement feature, per (candidate, domain attribute): the prompt
//! `Sentence: {event}\nQuestion: {question}\nAnswer:` to SmolLM2-360M and
//! j = log p(" Yes") − log p(" No") for the next token (one forward per prompt;
//! the library exposes no packed-logits path). j is cached in DIR
//! (`judge_train.bin`, `judge_test.bin`: one JSON header line `{"count":N}` then N
//! little-endian f32, candidate-major then attribute) with a per-unit checkpoint
//! (`judge_*_{units}.part`) so a stop (dota2 running, exit 3) resumes on rerun.
//!
//! Arms (all evaluated on Test, rows.jsonl in rw3_slots's row format):
//! - ORACLE, RULE-ALL, RULE-FIRST: as RW-3.
//! - J-ZERO: write iff j > 0.
//! - J-CAL: per global attribute, a logistic on j alone (2 parameters), BCE on the Train log.
//! - SUP-S{0,1,2}: RW-3's policy, unchanged input.
//! - HYB-SUP-S{0,1,2}: the same MLP with 3 extra inputs: the candidate's j for each global
//!   attribute id (PEOPLE place, PEOPLE manager, INVENTORY location), 0 where the attribute does
//!   not apply, z-scored with Train statistics.
//! - HYB-RL-S{0,1,2}: the same input, RL objective as in RW-3.
//!
//! decisions.txt: precision/recall/F1 against the log (all events and held-out-template events)
//! for every learned arm, J-ZERO and J-CAL, and the AUROC of j against the log label per attribute.

use std::io::Write;
use std::path::{Path, PathBuf};

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::carried;
use modgrad_lm_memory_bench::slots::{asked, attr_id, extract, sigmoid, slots, train_policy, Mlp, UnitData, N_ATTR};
use modgrad_lm_memory_bench::state_track::{build_split, slot_entities, Domain, Split, Unit};

const ATTR_NAMES: [&str; N_ATTR] = ["PEOPLE place", "PEOPLE manager", "INVENTORY location"];

fn judge_prompt(d: Domain, event: &str, name: &str, a: usize) -> String {
    let q = match (d, a) {
        (Domain::People, 0) => format!("Does this sentence say where {name} is now?"),
        (Domain::People, _) => format!("Does this sentence say who {name}'s manager is now?"),
        _ => format!("Does this sentence say where the {name} is now?"),
    };
    format!("Sentence: {event}\nQuestion: {q}\nAnswer:")
}

fn bail_if_playing() {
    if carried::user_playing() { eprintln!("dota2 is running: stopping (rerun resumes from the checkpoint)"); std::process::exit(3); }
}

fn read_f32(p: &Path, skip: usize) -> Option<Vec<f32>> {
    let b = std::fs::read(p).ok()?;
    let b = b.get(skip..)?;
    Some(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// j for every (candidate, domain attribute) of every unit; `[unit][cand * n_attr + a]`.
fn judge(lm: &FrozenLm, units: &[Unit], data: &[UnitData], out: &Path, label: &str, yes: u32, no: u32) -> Vec<Vec<f32>> {
    let sizes: Vec<usize> = data.iter().map(|d| d.cands.len() * d.n_attr).collect();
    let total: usize = sizes.iter().sum();
    let fin = out.join(format!("judge_{label}.bin"));
    let header = format!("{{\"count\":{total}}}\n");
    let split = |flat: &[f32]| -> Vec<Vec<f32>> { let mut o = 0; sizes.iter().map(|&s| { let v = flat[o..o + s].to_vec(); o += s; v }).collect() };
    if let Ok(b) = std::fs::read(&fin) {
        if b.starts_with(header.as_bytes()) && b.len() == header.len() + 4 * total {
            eprintln!("{label}: j cache hit ({total} values)");
            return split(&read_f32(&fin, header.len()).unwrap());
        }
        eprintln!("{label}: j cache present but count mismatch: recomputing");
    }
    let part = out.join(format!("judge_{label}_{}.part", units.len()));
    let mut done: Vec<Vec<f32>> = Vec::new();
    let have = read_f32(&part, 0).unwrap_or_default();
    let mut o = 0;
    for &s in &sizes { if o + s <= have.len() { done.push(have[o..o + s].to_vec()); o += s; } else { break; } }
    // Rewrite the part file to the whole units only (drops a truncated tail).
    let mut pf = std::io::BufWriter::new(std::fs::File::create(&part).unwrap());
    for v in &done { for x in v { pf.write_all(&x.to_le_bytes()).unwrap(); } }
    pf.flush().unwrap();
    if !done.is_empty() { eprintln!("{label}: resuming at unit {}/{}", done.len(), units.len()); }
    let vocab = lm.model.config.vocab_size.get();
    let t0 = std::time::Instant::now();
    let mut n_prompts = 0usize;
    for ui in done.len()..units.len() {
        bail_if_playing();
        let (u, d) = (&units[ui], &data[ui]);
        let (names, _) = slot_entities(u.domain);
        let lines: Vec<&String> = u.ep.chunks[1..].iter().flatten().collect();
        let mut v = Vec::with_capacity(sizes[ui]);
        for c in &d.cands { for a in 0..d.n_attr {
            let p = judge_prompt(u.domain, lines[c.event], names[c.entity], a);
            let toks = lm.encode(&p);
            let logits = lm.logits_tapped(&toks, &LmInputs::default(), &mut |_, _| {});
            let row = &logits[..vocab];
            let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
            let j = (row[yes as usize] - lse) - (row[no as usize] - lse);
            if ui == 0 && v.is_empty() { eprintln!("{label} example prompt:\n{p}\n=> j = {j:.4}"); }
            v.push(j);
            n_prompts += 1;
        } }
        for x in &v { pf.write_all(&x.to_le_bytes()).unwrap(); }
        pf.flush().unwrap();
        done.push(v);
        eprintln!("{label} judge: unit {}/{} | {:.3} s/prompt", ui + 1, units.len(), t0.elapsed().as_secs_f32() / n_prompts as f32);
    }
    let mut bytes = header.clone().into_bytes();
    for v in &done { for x in v { bytes.extend_from_slice(&x.to_le_bytes()); } }
    let tmp = out.join(format!("judge_{label}.bin.tmp"));
    std::fs::write(&tmp, &bytes).unwrap();
    std::fs::rename(&tmp, &fin).unwrap();
    std::fs::remove_file(&part).ok();
    done
}

/// AUROC of `score` against boolean `label` (ties averaged); NaN when a class is empty.
fn auroc(mut p: Vec<(f32, bool)>) -> f64 {
    let (np, nn) = (p.iter().filter(|x| x.1).count() as f64, p.iter().filter(|x| !x.1).count() as f64);
    if np == 0.0 || nn == 0.0 { return f64::NAN; }
    p.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let (mut i, mut rank_sum) = (0, 0.0f64);
    while i < p.len() {
        let mut k = i;
        while k < p.len() && p[k].0 == p[i].0 { k += 1; }
        let avg = (i + 1 + k) as f64 / 2.0; // mean of ranks i+1..=k
        rank_sum += avg * p[i..k].iter().filter(|x| x.1).count() as f64;
        i = k;
    }
    (rank_sum - np * (np + 1.0) / 2.0) / (np * nn)
}

/// `(j, label)` pairs per global attribute over units.
fn pairs(data: &[UnitData], j: &[Vec<f32>]) -> Vec<Vec<(f32, bool)>> {
    let mut o = vec![Vec::new(); N_ATTR];
    for (d, jv) in data.iter().zip(j) { for i in 0..d.cands.len() { for a in 0..d.n_attr { o[attr_id(d.domain, a)].push((jv[i * d.n_attr + a], d.y[i][a])); } } }
    o
}

/// Logistic `sigmoid(w·(j−mu)/sd + b)` by full-batch Adam on BCE: (mu, sd, w, b).
fn fit_logistic(p: &[(f32, bool)]) -> (f32, f32, f32, f32) {
    let n = p.len().max(1) as f32;
    let mu = p.iter().map(|x| x.0).sum::<f32>() / n;
    let sd = (p.iter().map(|x| (x.0 - mu).powi(2)).sum::<f32>() / n).sqrt().max(1e-6);
    let (mut w, mut b) = (0.0f32, 0.0f32);
    let (mut m, mut v) = ([0.0f32; 2], [0.0f32; 2]);
    for t in 1..=2000 {
        let (mut gw, mut gb) = (0.0f32, 0.0f32);
        for &(j, y) in p { let x = (j - mu) / sd; let d = sigmoid(w * x + b) - if y { 1.0 } else { 0.0 }; gw += d * x / n; gb += d / n; }
        for (k, (par, g)) in [(&mut w, gw), (&mut b, gb)].into_iter().enumerate() {
            m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g;
            *par -= 0.05 * (m[k] / (1.0 - 0.9f32.powi(t))) / ((v[k] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
        }
    }
    (mu, sd, w, b)
}

/// Widen each unit's `x` (width `din`) by the 3 per-global-attribute j inputs, z-scored with `(mu, sd)`.
fn widen(data: &mut [UnitData], j: &[Vec<f32>], din: usize, st: &[(f32, f32)]) {
    for (d, jv) in data.iter_mut().zip(j) {
        let mut x = Vec::with_capacity(d.cands.len() * (din + N_ATTR));
        for i in 0..d.cands.len() {
            x.extend_from_slice(&d.x[i * din..(i + 1) * din]);
            let mut e = [0.0f32; N_ATTR];
            for a in 0..d.n_attr { let g = attr_id(d.domain, a); e[g] = (jv[i * d.n_attr + a] - st[g].0) / st[g].1; }
            x.extend_from_slice(&e);
        }
        d.x = x;
    }
}

type Writes = Vec<Vec<Vec<bool>>>; // [unit][cand][attr]

fn policy_writes(m: &Mlp, data: &[UnitData]) -> Writes {
    data.iter().map(|d| { let z = m.forward(&d.x).1; (0..d.cands.len()).map(|i| (0..d.n_attr).map(|a| z[i * N_ATTR + attr_id(d.domain, a)] > 0.0).collect()).collect() }).collect()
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
    let (yes, no) = (lm.encode(" Yes"), lm.encode(" No"));
    assert!(yes.len() == 1 && no.len() == 1, "\" Yes\"/\" No\" must be single tokens: {yes:?} {no:?}");
    let (yes, no) = (yes[0], no[0]);
    eprintln!("token ids: \" Yes\" = {yes}, \" No\" = {no}");

    let doms = [Domain::People, Domain::Inventory];
    let train_u = build_split(&doms, n_train, &[40, 60, 80], 1, Split::Train);
    let test_u = build_split(&doms, n_test, &[40, 60, 80], 0, Split::Test);
    let t0 = std::time::Instant::now();
    let feats = |units: &[Unit], label: &str| -> Vec<UnitData> {
        units.iter().enumerate().map(|(i, u)| {
            bail_if_playing();
            if i % 20 == 0 { eprintln!("{label} features: unit {i}/{} ({:.0}s)", units.len(), t0.elapsed().as_secs_f32()); }
            extract(&lm, u, dim)
        }).collect()
    };
    let mut train = feats(&train_u, "train");
    let mut test = feats(&test_u, "test");

    // z-score with Train statistics (as rw3_slots).
    let n: f64 = train.iter().map(|d| d.cands.len() as f64).sum();
    let (mut mu, mut sd) = (vec![0.0f64; din], vec![0.0f64; din]);
    for d in &train { for r in d.x.chunks_exact(din) { for j in 0..din { mu[j] += r[j] as f64; sd[j] += (r[j] as f64).powi(2); } } }
    for j in 0..din { mu[j] /= n; sd[j] = (sd[j] / n - mu[j] * mu[j]).max(0.0).sqrt(); }
    let floor = 1e-3 * sd.iter().cloned().fold(0.0, f64::max);
    for d in train.iter_mut().chain(test.iter_mut()) { for r in d.x.chunks_exact_mut(din) { for j in 0..din { r[j] = ((r[j] as f64 - mu[j]) / sd[j].max(floor)) as f32; } } }
    eprintln!("train: {} units, {} candidates | test: {} units, {} candidates", train.len(), n, test.len(), test.iter().map(|d| d.cands.len()).sum::<usize>());

    // The judgement feature.
    let jtrain = judge(&lm, &train_u, &train, &out, "train", yes, no);
    let jtest = judge(&lm, &test_u, &test, &out, "test", yes, no);
    let (ptr, pte) = (pairs(&train, &jtrain), pairs(&test, &jtest));

    // J-CAL and the Train z-score statistics of j, per global attribute.
    let cal: Vec<(f32, f32, f32, f32)> = ptr.iter().map(|p| fit_logistic(p)).collect();
    let st: Vec<(f32, f32)> = cal.iter().map(|c| (c.0, c.1)).collect();
    let jwrites = |data: &[UnitData], j: &[Vec<f32>], f: &dyn Fn(usize, f32) -> bool| -> Writes {
        data.iter().zip(j).map(|(d, jv)| (0..d.cands.len()).map(|i| (0..d.n_attr).map(|a| f(attr_id(d.domain, a), jv[i * d.n_attr + a])).collect()).collect()).collect()
    };

    // Policies: RW-3's SUP on its input, then HYB-SUP / HYB-RL on the input widened by j.
    let lr = 1e-3f32;
    let mut learned: Vec<(String, Writes)> = Vec::new();
    for seed in 0..3u64 {
        let m = train_policy("SUP", "SUP", din, seed, epochs, lr, &train, &train_u);
        learned.push((format!("SUP-S{seed}"), policy_writes(&m, &test)));
    }
    widen(&mut train, &jtrain, din, &st);
    widen(&mut test, &jtest, din, &st);
    for (kind, label) in [("SUP", "HYB-SUP"), ("RL", "HYB-RL")] { for seed in 0..3u64 {
        let m = train_policy(kind, label, din + N_ATTR, seed, epochs, lr, &train, &train_u);
        learned.push((format!("{label}-S{seed}"), policy_writes(&m, &test)));
    } }
    // Order: SUP, HYB-SUP, HYB-RL (SUP trained first, so already in place).

    let mut arms: Vec<(String, Writes)> = Vec::new();
    arms.push(("ORACLE".into(), test.iter().map(|d| d.y.clone()).collect()));
    arms.push(("RULE-ALL".into(), test.iter().map(|d| vec![vec![true; d.n_attr]; d.cands.len()]).collect()));
    arms.push(("RULE-FIRST".into(), test.iter().map(|d| d.cands.iter().map(|c| vec![c.first; d.n_attr]).collect()).collect()));
    let n_rule = arms.len();
    arms.push(("J-ZERO".into(), jwrites(&test, &jtest, &|_, j| j > 0.0)));
    arms.push(("J-CAL".into(), jwrites(&test, &jtest, &|g, j| { let c = cal[g]; c.2 * (j - c.0) / c.1 + c.3 > 0.0 })));
    arms.extend(learned);
    let names: Vec<String> = arms.iter().map(|a| a.0.clone()).collect();

    // Evaluate on Test.
    let mut f = std::fs::File::create(out.join("rows.jsonl")).unwrap();
    let mut conf = vec![[[0usize; 3]; 2]; arms.len()];
    let mut n_rows = 0;
    for (ui, (u, d)) in test_u.iter().zip(&test).enumerate() {
        for (ai, (_, w)) in arms.iter().enumerate().skip(n_rule) { for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr {
            let wr = w[ui][i][a];
            let k = if wr && d.y[i][a] { 0 } else if wr { 1 } else if d.y[i][a] { 2 } else { continue };
            conf[ai][0][k] += 1;
            if c.heldout_tpl { conf[ai][1][k] += 1; }
        } } }
        let tables: Vec<_> = arms.iter().map(|(_, w)| slots(d, &|i, a| w[ui][i][a])).collect();
        for q in &u.ep.questions {
            let Some(last) = q.last_event else { continue };
            let slot = asked(d.domain, &q.text, q.kind);
            let got: Vec<Option<usize>> = tables.iter().map(|t| slot.and_then(|s| t.get(&s).copied())).collect();
            writeln!(f, "{}", serde_json::json!({"unit": ui, "domain": d.domain.label(), "kind": q.kind, "bin": q.age.bin(), "question": q.text, "last": last,
                "arms": names, "exact": got.iter().map(|g| *g == Some(last)).collect::<Vec<_>>(),
                "value": got.iter().map(|g| g.map_or(false, |e| q.value_events.contains(&e))).collect::<Vec<_>>()})).unwrap();
            n_rows += 1;
        }
    }
    let prf = |c: [usize; 3]| { let (p, r) = (c[0] as f64 / (c[0] + c[1]).max(1) as f64, c[0] as f64 / (c[0] + c[2]).max(1) as f64); format!("P {:.3} R {:.3} F1 {:.3}", p, r, 2.0 * p * r / (p + r).max(1e-9)) };
    let mut s = format!("RW-3b | Test seed 0 | {} units | {n_rows} questions with a single answering event | train {} units, {epochs} epochs\n", test.len(), train.len());
    for (ai, n) in names.iter().enumerate().skip(n_rule) { s += &format!("write decisions vs log, {n}: all events {} | held-out-template events {}\n", prf(conf[ai][0]), prf(conf[ai][1])); }
    for (label, p) in [("Train", &ptr), ("Test", &pte)] {
        for g in 0..N_ATTR { s += &format!("AUROC of j vs log label, {label}, {}: {:.3} (n {}, positives {})\n", ATTR_NAMES[g], auroc(p[g].clone()), p[g].len(), p[g].iter().filter(|x| x.1).count()); }
    }
    for g in 0..N_ATTR { s += &format!("J-CAL {}: j mean {:.3} sd {:.3} w {:.3} b {:.3}\n", ATTR_NAMES[g], cal[g].0, cal[g].1, cal[g].2, cal[g].3); }
    std::fs::write(out.join("decisions.txt"), &s).unwrap();
    print!("{s}");
}

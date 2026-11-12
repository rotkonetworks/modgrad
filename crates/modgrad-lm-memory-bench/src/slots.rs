//! Shared pieces of the RW-3 family (docs/design/rw3-slots.md, rw3b-judgement.md):
//! candidate slots, feature extraction, the write-policy MLP and its two
//! training objectives (SUP on the change log, RL on the questions alone).
//! Moved verbatim out of `bin/rw3_slots.rs`.

use modgrad_compute::neuron::SimpleRng;
use modgrad_lm_memory::FrozenLm;

use crate::state_track::{slot_entities, Domain, Unit};

pub const LAYER: usize = 21; // hidden state after block 22
pub const HID: usize = 256;
pub const N_ATTR: usize = 3;


/// Byte offset of the first whole-word occurrence of `name` in `text`.
pub fn find_word(text: &str, name: &str) -> Option<usize> {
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
pub fn attr_id(d: Domain, a: usize) -> usize { match d { Domain::People => a, _ => 2 } }

/// One candidate: an (event, named entity) pair of a unit.
pub struct Cand { pub event: usize, pub entity: usize, pub first: bool, pub heldout_tpl: bool }

pub struct UnitData {
    pub domain: Domain,
    pub cands: Vec<Cand>,
    /// `[cands × feat]`
    pub x: Vec<f32>,
    /// Per candidate and domain attribute: the log says this event changes that key.
    pub y: Vec<Vec<bool>>,
    pub n_attr: usize,
}

pub fn key_of(d: Domain, entity: usize, a: usize) -> String { let (names, suf) = slot_entities(d); format!("{}{}", names[entity], suf[a]) }

pub fn extract(lm: &FrozenLm, u: &Unit, dim: usize) -> UnitData {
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
pub fn asked(d: Domain, text: &str, kind: &str) -> Option<(usize, usize)> {
    let (names, _) = slot_entities(d);
    let ent = names.iter().enumerate().filter_map(|(i, n)| find_word(text, n).map(|s| (s, i))).min()?.1;
    Some((ent, if kind == "manager" { 1 } else { 0 }))
}

pub struct Mlp { pub din: usize, w1: Vec<f32>, b1: Vec<f32>, w2: Vec<f32>, b2: Vec<f32>, m: Vec<Vec<f32>>, v: Vec<Vec<f32>>, t: i32 }

pub fn gelu(x: f32) -> f32 { 0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh()) }
pub fn gelu_grad(x: f32) -> f32 { let t = (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh(); 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.797_884_6 * (1.0 + 3.0 * 0.044715 * x * x) }
pub fn sigmoid(z: f32) -> f32 { 1.0 / (1.0 + (-z).exp()) }

impl Mlp {
    pub fn new(din: usize, seed: u64) -> Self {
        let mut r = SimpleRng::new(seed.wrapping_mul(0x9E37_79B9).wrapping_add(0x3107));
        let b = 1.0 / (din as f32).sqrt();
        let w1: Vec<f32> = (0..HID * din).map(|_| (r.next_f32() * 2.0 - 1.0) * b).collect();
        let b2 = 1.0 / (HID as f32).sqrt();
        let w2: Vec<f32> = (0..N_ATTR * HID).map(|_| (r.next_f32() * 2.0 - 1.0) * b2).collect();
        let sizes = [HID * din, HID, N_ATTR * HID, N_ATTR];
        Self { din, w1, b1: vec![0.0; HID], w2, b2: vec![0.0; N_ATTR], m: sizes.iter().map(|&n| vec![0.0; n]).collect(), v: sizes.iter().map(|&n| vec![0.0; n]).collect(), t: 0 }
    }
    /// Pre-activations `[n × HID]` and logits `[n × N_ATTR]`.
    pub fn forward(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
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
    pub fn step(&mut self, x: &[f32], pre: &[f32], dz: &[f32], lr: f32) {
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
pub fn slots(d: &UnitData, w: &dyn Fn(usize, usize) -> bool) -> std::collections::HashMap<(usize, usize), usize> {
    let mut s = std::collections::HashMap::new();
    for (i, c) in d.cands.iter().enumerate() { for a in 0..d.n_attr { if w(i, a) { s.insert((c.entity, a), c.event); } } }
    s
}

/// Train the write policy on `train` (inputs `d.x`, width `din`). `kind` is
/// "SUP" (the change log) or "RL" (the questions alone); `label` names the
/// arm in the progress lines.
pub fn train_policy(kind: &str, label: &str, din: usize, seed: u64, epochs: usize, lr: f32, train: &[UnitData], train_u: &[Unit]) -> Mlp {
    let arm = kind;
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
            if ep % 5 == 4 || ep + 1 == epochs { eprintln!("{label} s{seed} epoch {} mean loss {:.4}", ep + 1, tot / train.len() as f64); }
        }
    m
}

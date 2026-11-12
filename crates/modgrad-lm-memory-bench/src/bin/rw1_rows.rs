//! RW-1 (docs/design/rw1-routed-rows.md): can a routed-row writer bind two
//! people's facts in language? JG-0's world, renderings, splits and test
//! protocol (`modgrad_lm_memory_bench::jg0`); the writer and its reader are
//! trained end to end on the questions (supervised).
//!
//!   MODGRAD_BACKEND=cpu rw1_rows --arm rows|pooled|bag|hebb-sparse|hebb-dense --out DIR
//!                                [--steps N] [--batch 16] [--seed 0] [--lr 1e-3]
//!                                [--every 1000] [--test-n 1000] [--variety 0] [--gradcheck]
//!
//! Input per step: the frozen SmolLM2-360M input-embedding row of each token
//! (a lookup; the LM never runs), as in JG-0.
//!
//! Writer (arms `rows`, `pooled`): a GRU controller reads the tokens. At each
//! token it emits an address over R rows (softmax of a query against R
//! learned row keys, blended with the previous address by a learned "switch"
//! gate, so an address can persist across a sentence), a write gate and a
//! value; row r moves toward the value by address × gate. Rows are never
//! pooled.
//! - `rows`:   R = 4 rows × 64 floats.
//! - `pooled`: R = 1 row × 256 floats (the same floats, one vector, no routing).
//! - `bag`:    no writer; the reader attends over the projected token
//!   embeddings of the rendering (lexical floor: sees every value, cannot bind).
//!
//! Reader (all arms, same form): the question's mean token embedding → MLP →
//! a query that attends over the rows; [attended row; question features] →
//! MLP → 64 answer classes. Scored by the argmax inside the asked kind's
//! class range.
//!
//! HEBB-1 (docs/design/hebb1-pair-state.md), arms `hebb-sparse` and `hebb-dense`:
//! the same GRU controller (same sizes, same input projection) emits at each
//! token a key k = Wk·h + bk, a value v = Wv·h + bv (64 floats) and a write
//! gate g = sigmoid(wg·h + bg) × the live mask. Write σ ← σ + g · k̂ vᵀ, read
//! a = σᵀ q̂, computed in the equivalent linear-attention form
//! a = Σ_t g_t (k̂_t · q̂) v_t over the world's tokens (σ is never
//! materialised). The query is q = Wq·qp + bq from the reader's question
//! features qp; the reader is then [a; qp] → MLP → 64 classes as above.
//! - `hebb-sparse`: key and query 4,096 wide with ReLU (positive, sparse).
//! - `hebb-dense`:  key and query 64 wide, signed, no ReLU.
//! Biases start at 0. The Tape has no L2-normalise op and none was added:
//! keys and queries are normalised with `rms_norm` and an all-ones scale
//! (= x·√width/‖x‖, eps width-scaled so it matches max(‖x‖, 1e-6)), and
//! the scores are multiplied by 1/width, so k̂ · q̂ is exactly the cosine.
//! Memory is O(B·Tmax·width) on the tape, never B·Tmax·width·64.
//! `separated` is not defined for these arms (null in summary.json).
//! The log line and summary report the mean active fraction of the sparse key
//! (share of entries > 0 over live tokens) and the mean write gate over live tokens.
//!
//! Diagnostic sets (hebb arms only; the TEST set is JG-0's, unchanged), 1,000
//! fresh worlds each, `World::from_id(BASE + i, names split)`, rendered and
//! questioned with a `SimpleRng` seeded from the id (as `test_items`) with
//! the templates split of the set. Never trained on; training worlds come
//! from the run's own rng, so a collision with a set A/B world is possible
//! only by chance, and accepted.
//!   A: training-pool names, training templates   BASE 0xA11A_0000_0000
//!   B: training-pool names, held-out templates   BASE 0xB22B_0000_0000
//!   C: held-out names,      training templates   BASE 0xC33C_0000_0000
//! (TEST_BASE is 0x7E57_0000_0000, JG-0's DEV_BASE 0xDE70_0000_0000.) They are
//! scored once at the end (`m1_raw_a/b/c` with `attrs_a/b/c`); the periodic
//! log evaluates TEST(200) only.
//! `--variety N` (VAR-1, docs/design/var1-phrasing-variety.md; default 0 = HEBB-1): the
//! variety level of the extra training-only wordings (`jg0::render_v`). It applies to the
//! training worlds and questions, to the vocabulary, and to diagnostic set A only; sets B, C
//! and TEST are identical at every level. Written to summary.json as `variety`.
//! `--gradcheck` (hebb arms): finite-difference check of the read path on 2
//! training worlds (3 entries each of Wk, Wv, wg, Wq, plus one directional check per tensor; eps 1e-2); then exits.

use std::collections::{BTreeSet, HashMap};
use std::io::Write;

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_compute::neuron::{mix_seed, SimpleRng};
use modgrad_lm_memory_bench::jg0::{all_pieces_v, kind_classes, render, render_v, Question, Rendering, SentKind, Split, World, N_ATTRS, N_CLASSES};

const TEST_BASE: u64 = 0x7E57_0000_0000; // JG-0's test worlds
const A_BASE: u64 = 0xA11A_0000_0000; // HEBB-1 diagnostic set A: train names, train templates
const B_BASE: u64 = 0xB22B_0000_0000; // set B: train names, held-out templates
const C_BASE: u64 = 0xC33C_0000_0000; // set C: held-out names, train templates

struct Env { de: usize, emb: Vec<f32>, tok: HashMap<String, Vec<u32>> }

impl Env {
    /// SmolLM2-360M tokenizer and input-embedding table from the local HF cache (as JG-0).
    /// `variety` (VAR-1): the vocabulary also covers the extra training wordings of that level.
    fn from_hf(variety: usize) -> Env {
        use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
        use modgrad_io::tokenizer::HfTokenizer;
        let name = "HuggingFaceTB/SmolLM2-360M";
        let snap = hf_cache_snapshot(name).unwrap_or_else(|| { eprintln!("{name} is not in the local HF cache"); std::process::exit(2) });
        let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
        let raw: Vec<(String, Vec<u32>)> = all_pieces_v(variety).into_iter().map(|k| { let ids = tok.encode(&k).unwrap(); (k, ids) }).collect();
        let ids: BTreeSet<u32> = raw.iter().flat_map(|(_, v)| v.iter().copied()).collect();
        let vocab: Vec<u32> = ids.into_iter().collect();
        let dense: HashMap<u32, u32> = vocab.iter().enumerate().map(|(i, &t)| (t, i as u32)).collect();
        let model = load_hf_llama_family(&snap, 64, Some(0)).unwrap();
        let de = model.config.model_dim.get();
        let emb = model.embed_seq(&vocab);
        Env { de, emb, tok: raw.into_iter().map(|(k, v)| (k, v.iter().map(|t| dense[t]).collect())).collect() }
    }
    fn row(&self, id: u32) -> &[f32] { &self.emb[id as usize * self.de..(id as usize + 1) * self.de] }
}

/// One world prepared for the model: token ids, the person each token's
/// sentence is about (2 = none), and its questions (mean embedding, class, kind, attribute).
struct Item { toks: Vec<u32>, who: Vec<u8>, qs: Vec<(Vec<f32>, usize, usize, usize)> }

fn item(env: &Env, r: &Rendering, qs: &[Question]) -> Item {
    let (mut toks, mut who) = (Vec::new(), Vec::new());
    for s in &r.sents {
        let p = match s.kind { SentKind::Stamp(p) => p as u8, SentKind::Fact(p, _) => p as u8, _ => 2 };
        for piece in &s.pieces { let t = &env.tok[piece.as_str()]; toks.extend_from_slice(t); who.extend(std::iter::repeat(p).take(t.len())); }
    }
    let qs = qs.iter().map(|q| {
        let ids = &env.tok[&format!(" {}", q.text)];
        let mut m = vec![0.0f32; env.de];
        for &i in ids { for (a, b) in m.iter_mut().zip(env.row(i)) { *a += b; } }
        for a in &mut m { *a /= ids.len() as f32; }
        (m, q.class(), q.kind, q.attr)
    }).collect();
    Item { toks, who, qs }
}

#[derive(Clone, Copy, PartialEq)]
enum Arm { Rows, Pooled, Bag, HebbSparse, HebbDense }

struct P { w: Vec<f32>, r: usize, c: usize, m: Vec<f32>, v: Vec<f32> }

struct Model { arm: Arm, rows: usize, d: usize, kw: usize, par: Vec<P> }

const DX: usize = 64; const H: usize = 128; const DK: usize = 32; const DQ: usize = 128;
// Parameter indices.
const PIN: usize = 0; const GZ: usize = 1; const GZB: usize = 2; const GR: usize = 3; const GRB: usize = 4; const GN: usize = 5; const GNB: usize = 6; const H0: usize = 7;
const KEYS: usize = 8; const WQ: usize = 9; const WS: usize = 10; const WSB: usize = 11; const WG: usize = 12; const WGB: usize = 13; const WV: usize = 14; const WVB: usize = 15; const M0: usize = 16;
// HEBB-1 parameters (present only in the hebb arms): key, query projections.
const WK: usize = 25; const WKB: usize = 26; const WQK: usize = 27; const WQKB: usize = 28;
const Q1: usize = 17; const Q1B: usize = 18; const QA: usize = 19; const O1: usize = 20; const O1B: usize = 21; const O2: usize = 22; const O2B: usize = 23; const PBAG: usize = 24;

impl Model {
    fn new(arm: Arm, de: usize, seed: u64) -> Self {
        let (rows, d) = match arm { Arm::Rows => (4, 64), Arm::Pooled => (1, 256), Arm::Bag | Arm::HebbSparse | Arm::HebbDense => (0, 64) };
        let kw = match arm { Arm::HebbSparse => 4096, Arm::HebbDense => 64, _ => 0 };
        let mut rng = SimpleRng::new(mix_seed(seed, 0x0521));
        let mut mat = |r: usize, c: usize| { let b = 1.0 / (c as f32).sqrt(); P { w: (0..r * c).map(|_| (rng.next_f32() * 2.0 - 1.0) * b).collect(), r, c, m: vec![0.0; r * c], v: vec![0.0; r * c] } };
        let mut par = vec![
            mat(DX, de), mat(H, DX + H), mat(1, H), mat(H, DX + H), mat(1, H), mat(H, DX + H), mat(1, H), mat(1, H),
            mat(rows.max(1), DK), mat(DK, H), mat(1, H), mat(1, 1), mat(1, H), mat(1, 1), mat(d, H), mat(1, d), mat(rows.max(1), d),
            mat(DQ, de), mat(1, DQ), mat(d, DQ), mat(DQ, d + DQ), mat(1, DQ), mat(N_CLASSES, DQ), mat(1, N_CLASSES), mat(d, de),
        ];
        if kw > 0 { par.push(mat(kw, H)); par.push(mat(1, kw)); par.push(mat(kw, DQ)); par.push(mat(1, kw)); }
        let mut m = Self { arm, rows, d, kw, par };
        for i in [GZB, GRB, GNB, WSB, WGB, WVB, Q1B, O1B, O2B, M0, H0] { m.par[i].w.iter_mut().for_each(|x| *x = 0.0); }
        if kw > 0 { for i in [WKB, WQKB] { m.par[i].w.iter_mut().for_each(|x| *x = 0.0); } }
        m
    }
    fn n_params(&self) -> usize {
        let used: &[usize] = if self.kw > 0 { &[PIN, GZ, GZB, GR, GRB, GN, GNB, H0, WG, WGB, WV, WVB, WK, WKB, WQK, WQKB, Q1, Q1B, O1, O1B, O2, O2B] } else if self.arm == Arm::Bag { &[Q1, Q1B, QA, O1, O1B, O2, O2B, PBAG] } else { &[PIN, GZ, GZB, GR, GRB, GN, GNB, H0, KEYS, WQ, WS, WSB, WG, WGB, WV, WVB, M0, Q1, Q1B, QA, O1, O1B, O2, O2B] };
        used.iter().map(|&i| self.par[i].w.len()).sum()
    }

    /// HEBB-1 forward (arms `hebb-sparse`, `hebb-dense`): see the file header. Returns the
    /// parameter leaves, the logits `[Q, 64]` (questions in item order; every world has the
    /// same number of questions) and the live-token statistics.
    fn forward_hebb(&self, tape: &mut Tape, env: &Env, items: &[&Item]) -> (Vec<Var>, Var, Stats) {
        let b = items.len();
        let lv: Vec<Var> = self.par.iter().map(|p| tape.leaf(Tensor::from_slice(&p.w, p.r, p.c))).collect();
        let l = |i: usize| lv[i];
        let tmax = items.iter().map(|it| it.toks.len()).max().unwrap();
        let (kw, sparse) = (self.kw, self.arm == Arm::HebbSparse);
        let nqw = items[0].qs.len();
        assert!(items.iter().all(|it| it.qs.len() == nqw), "hebb read needs the same question count per world");
        let mut st = Stats::default();
        let (mut ks, mut vs, mut gs) = (Vec::with_capacity(tmax), Vec::with_capacity(tmax), Vec::with_capacity(tmax));
        let mut h = tape.repeat_rows(l(H0), b);
        for t in 0..tmax {
            let mut x = vec![0.0f32; b * env.de];
            let mut live = vec![0.0f32; b];
            for (g, it) in items.iter().enumerate() { if let Some(&id) = it.toks.get(t) { x[g * env.de..(g + 1) * env.de].copy_from_slice(env.row(id)); live[g] = 1.0; } }
            let xl = tape.leaf(Tensor::from_slice(&x, b, env.de));
            h = gru_step(tape, &lv, xl, h);
            let k0 = tape.linear(h, l(WK), Some(l(WKB)));
            let k = if sparse { tape.relu(k0) } else { k0 };
            let v = tape.linear(h, l(WV), Some(l(WVB)));
            let g0 = tape.linear(h, l(WG), Some(l(WGB))); let g1 = tape.sigmoid(g0);
            let lm = tape.leaf(Tensor::from_slice(&live, b, 1));
            let gate = tape.mul(g1, lm);
            for g in 0..b { if live[g] > 0.0 {
                st.live += 1.0;
                st.gate += tape.val(g1).data[g] as f64;
                st.active += tape.val(k).data[g * kw..(g + 1) * kw].iter().filter(|&&x| x > 0.0).count() as f64 / kw as f64;
            } }
            ks.push(k); vs.push(v); gs.push(gate);
        }
        // Time-major stacks (row t·b + g) → world-major (row g·tmax + t).
        let perm: Vec<usize> = (0..b).flat_map(|g| (0..tmax).map(move |t| t * b + g)).collect();
        let ones_k = tape.leaf(Tensor::from_slice(&vec![1.0; kw], 1, kw));
        let eps = 1e-12 / kw as f32; // mean-square eps ⇔ max(‖x‖, 1e-6)
        let kt = tape.vcat(&ks);
        let kn = tape.rms_norm(kt, ones_k, eps);
        let kwm = tape.gather_rows(kn, perm.clone());
        let vt = tape.vcat(&vs);
        let vwm = tape.gather_rows(vt, perm.clone());
        let gt = tape.vcat(&gs);
        let gw = tape.gather_rows(gt, perm);
        let gmat = tape.reshape(gw, b, tmax);
        // Reader
        let nq = b * nqw;
        let mut qm = Vec::with_capacity(nq * env.de);
        let mut qworld = Vec::with_capacity(nq);
        for (g, it) in items.iter().enumerate() { for q in &it.qs { qm.extend_from_slice(&q.0); qworld.push(g); } }
        let ql = tape.leaf(Tensor::from_slice(&qm, nq, env.de));
        let q0 = tape.linear(ql, l(Q1), Some(l(Q1B))); let qp = tape.gelu(q0);
        let qk0 = tape.linear(qp, l(WQK), Some(l(WQKB)));
        let qk = if sparse { tape.relu(qk0) } else { qk0 };
        let qn = tape.rms_norm(qk, ones_k, eps);
        let sc0 = tape.bmm(qn, kwm, b, nqw, kw, tmax, true); // [nq, tmax] = kw · cos
        let sc = tape.scalar_mul(sc0, 1.0 / kw as f32);
        let gq = tape.gather_rows(gmat, qworld); // [nq, tmax]
        let w = tape.mul(sc, gq);
        let got = tape.bmm(w, vwm, b, nqw, tmax, self.d, false); // [nq, 64]
        let cat = tape.hcat(got, qp);
        let o0 = tape.linear(cat, l(O1), Some(l(O1B))); let o = tape.gelu(o0);
        let logits = tape.linear(o, l(O2), Some(l(O2B)));
        (lv, logits, st)
    }

    /// Forward over a batch. Returns the parameter leaves, the logits `[Q, 64]`
    /// (questions in item order), and per item per token the write mass per row
    /// (address × gate; empty for `bag`).
    fn forward(&self, tape: &mut Tape, env: &Env, items: &[&Item]) -> (Vec<Var>, Var, Vec<Vec<Vec<f32>>>) {
        let b = items.len();
        let lv: Vec<Var> = self.par.iter().map(|p| tape.leaf(Tensor::from_slice(&p.w, p.r, p.c))).collect();
        let l = |i: usize| lv[i];
        let tmax = items.iter().map(|it| it.toks.len()).max().unwrap();
        let (r, d) = (self.rows, self.d);
        let mut trace: Vec<Vec<Vec<f32>>> = vec![Vec::new(); b];
        // Rows the reader attends over: `[b·n_rows, d]`, and an additive score mask per item `[b, n_rows]`.
        let (mem, n_rows, pad_mask): (Var, usize, Vec<f32>) = if self.arm == Arm::Bag {
            let mut x = vec![0.0f32; b * tmax * env.de];
            let mut mask = vec![-1e9f32; b * tmax];
            for (g, it) in items.iter().enumerate() { for (t, &id) in it.toks.iter().enumerate() {
                x[(g * tmax + t) * env.de..(g * tmax + t + 1) * env.de].copy_from_slice(env.row(id)); mask[g * tmax + t] = 0.0;
            } }
            let xl = tape.leaf(Tensor::from_slice(&x, b * tmax, env.de));
            (tape.linear(xl, l(PBAG), None), tmax, mask)
        } else {
            let ones_r = tape.leaf(Tensor::from_slice(&vec![1.0; r], 1, r));
            let ones_d = tape.leaf(Tensor::from_slice(&vec![1.0; d], 1, d));
            let mut h = tape.repeat_rows(l(H0), b);
            let mut m = tape.vcat(&vec![l(M0); b]);
            let mut a_prev = tape.leaf(Tensor::from_slice(&vec![1.0 / r as f32; b * r], b, r));
            for t in 0..tmax {
                let mut x = vec![0.0f32; b * env.de];
                let mut live = vec![0.0f32; b];
                for (g, it) in items.iter().enumerate() { if let Some(&id) = it.toks.get(t) { x[g * env.de..(g + 1) * env.de].copy_from_slice(env.row(id)); live[g] = 1.0; } }
                let xl = tape.leaf(Tensor::from_slice(&x, b, env.de));
                // GRU controller
                h = gru_step(tape, &lv, xl, h);
                // address: softmax(query · keys), blended with the previous address by the switch gate
                let q = tape.linear(h, l(WQ), None);
                let sc = tape.linear(q, l(KEYS), None);
                let a_new = tape.softmax_rows(sc);
                let s0 = tape.linear(h, l(WS), Some(l(WSB))); let s = tape.sigmoid(s0);
                let se = tape.matmul(s, ones_r);
                let ns = tape.scalar_mul(se, -1.0); let oms = tape.add_scalar(ns, 1.0);
                let aa = tape.mul(se, a_new); let ab = tape.mul(oms, a_prev); let a = tape.add(aa, ab);
                a_prev = a;
                // write: row r moves toward the value by address × gate (0 on padded steps)
                let g0 = tape.linear(h, l(WG), Some(l(WGB))); let g1 = tape.sigmoid(g0);
                let lm = tape.leaf(Tensor::from_slice(&live, b, 1));
                let gate = tape.mul(g1, lm);
                let ge = tape.matmul(gate, ones_r);
                let w = tape.mul(a, ge);
                for g in 0..b { if live[g] > 0.0 { trace[g].push(tape.val(w).data[g * r..(g + 1) * r].to_vec()); } }
                let wc = tape.reshape(w, b * r, 1);
                let we = tape.matmul(wc, ones_d);
                let v = tape.linear(h, l(WV), Some(l(WVB)));
                let vr = tape.repeat_rows(v, r);
                let diff = tape.sub(vr, m);
                let up = tape.mul(we, diff);
                m = tape.add(m, up);
            }
            (m, r, vec![0.0; b * r])
        };
        // Reader
        let nq: usize = items.iter().map(|it| it.qs.len()).sum();
        let mut qm = Vec::with_capacity(nq * env.de);
        let mut row_idx = Vec::with_capacity(nq * n_rows);
        let mut qmask = Vec::with_capacity(nq * n_rows);
        for (g, it) in items.iter().enumerate() { for q in &it.qs {
            qm.extend_from_slice(&q.0);
            row_idx.extend((0..n_rows).map(|k| g * n_rows + k));
            qmask.extend_from_slice(&pad_mask[g * n_rows..(g + 1) * n_rows]);
        } }
        let ql = tape.leaf(Tensor::from_slice(&qm, nq, env.de));
        let q0 = tape.linear(ql, l(Q1), Some(l(Q1B))); let qp = tape.gelu(q0);
        let qa = tape.linear(qp, l(QA), None);
        let mq = tape.gather_rows(mem, row_idx);
        let sc0 = tape.bmm(qa, mq, nq, 1, d, n_rows, true);
        let km = tape.leaf(Tensor::from_slice(&qmask, nq, n_rows));
        let sc = tape.add(sc0, km);
        let att = tape.softmax_rows(sc);
        let got = tape.bmm(att, mq, nq, 1, n_rows, d, false);
        let cat = tape.hcat(got, qp);
        let o0 = tape.linear(cat, l(O1), Some(l(O1B))); let o = tape.gelu(o0);
        let logits = tape.linear(o, l(O2), Some(l(O2B)));
        (lv, logits, trace)
    }
}

/// One step of the GRU controller (shared by every arm): input leaf `xl` `[b, de]`, state `h` `[b, H]`.
fn gru_step(tape: &mut Tape, lv: &[Var], xl: Var, h: Var) -> Var {
    let l = |i: usize| lv[i];
    let xt = tape.linear(xl, l(PIN), None);
    let xh = tape.hcat(xt, h);
    let z0 = tape.linear(xh, l(GZ), Some(l(GZB))); let z = tape.sigmoid(z0);
    let r0 = tape.linear(xh, l(GR), Some(l(GRB))); let rg = tape.sigmoid(r0);
    let rh = tape.mul(rg, h);
    let xr = tape.hcat(xt, rh);
    let n0 = tape.linear(xr, l(GN), Some(l(GNB)));
    let n1 = tape.scalar_mul(n0, 2.0); let n2 = tape.sigmoid(n1); let n3 = tape.scalar_mul(n2, 2.0); let n = tape.add_scalar(n3, -1.0);
    let nz = tape.scalar_mul(z, -1.0); let omz = tape.add_scalar(nz, 1.0);
    let ha = tape.mul(omz, n); let hb = tape.mul(z, h);
    tape.add(ha, hb)
}

/// Live-token sums for the hebb arms: tokens, active key entries (share > 0), write gate.
#[derive(Default, Clone, Copy)]
struct Stats { live: f64, active: f64, gate: f64 }
impl Stats {
    fn add(&mut self, o: Stats) { self.live += o.live; self.active += o.active; self.gate += o.gate; }
    fn active_frac(&self) -> f64 { self.active / self.live.max(1.0) }
    fn mean_gate(&self) -> f64 { self.gate / self.live.max(1.0) }
}

/// Test worlds, JG-0's protocol: held-out names, one fixed held-out rendering, 12 held-out-template questions.
fn test_items(env: &Env, n: usize) -> Vec<Item> {
    (0..n as u64).map(|i| {
        let id = TEST_BASE + i;
        let w = World::from_id(id, Split::HeldOut);
        let r = render(&w, Split::HeldOut, &mut SimpleRng::new(mix_seed(id, 0x5E7_0000)));
        let qs = w.questions(&mut SimpleRng::new(mix_seed(id, 0x0E57)), Split::HeldOut);
        item(env, &r, &qs)
    }).collect()
}

/// Per world: correct per attribute `[6]` (two questions each, so 0, 0.5 or 1), and whether
/// the two people's write mass peaks on different rows.
fn evaluate(m: &Model, env: &Env, test: &[Item], batch: usize) -> (Vec<[f32; N_ATTRS]>, f64) {
    let mut per = Vec::with_capacity(test.len());
    let mut separated = 0usize;
    for chunk in test.chunks(batch) {
        let refs: Vec<&Item> = chunk.iter().collect();
        let mut tape = Tape::new();
        let (_, logits, trace) = m.forward(&mut tape, env, &refs);
        let lg = tape.val(logits);
        let mut qi = 0;
        for (g, it) in chunk.iter().enumerate() {
            let mut acc = [0.0f32; N_ATTRS];
            for q in &it.qs {
                let (off, n) = kind_classes(q.2);
                let row = &lg.data[qi * N_CLASSES + off..qi * N_CLASSES + off + n];
                let best = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                if off + best == q.1 { acc[q.3] += 0.5; }
                qi += 1;
            }
            per.push(acc);
            if m.rows > 1 {
                let mut mass = [[0.0f32; 8]; 2];
                for (t, w) in trace[g].iter().enumerate() { let p = it.who[t] as usize; if p < 2 { for (k, x) in w.iter().enumerate() { mass[p][k] += x; } } }
                let top = |p: usize| (0..m.rows).max_by(|&a, &b| mass[p][a].total_cmp(&mass[p][b])).unwrap();
                separated += usize::from(top(0) != top(1));
            }
        }
    }
    (per, separated as f64 / test.len() as f64)
}

/// A diagnostic set (HEBB-1): world `base + i` with `names`' pool, rendered and questioned with `tmpl`'s templates.
/// `level` is the variety level of the templates (only `Split::Train` has extras; B and C pass 0).
fn set_items(env: &Env, base: u64, names: Split, tmpl: Split, level: usize, n: usize) -> Vec<Item> {
    (0..n as u64).map(|i| {
        let id = base + i;
        let w = World::from_id(id, names);
        let r = render_v(&w, tmpl, level, &mut SimpleRng::new(mix_seed(id, 0x5E7_0000)));
        let qs = w.questions_v(&mut SimpleRng::new(mix_seed(id, 0x0E57)), tmpl, level);
        item(env, &r, &qs)
    }).collect()
}

/// `evaluate` for the hebb arms: per-world correct per attribute and the live-token statistics.
fn evaluate_hebb(m: &Model, env: &Env, test: &[Item], batch: usize) -> (Vec<[f32; N_ATTRS]>, Stats) {
    let mut per = Vec::with_capacity(test.len());
    let mut st = Stats::default();
    for chunk in test.chunks(batch) {
        let refs: Vec<&Item> = chunk.iter().collect();
        let mut tape = Tape::new();
        let (_, logits, s) = m.forward_hebb(&mut tape, env, &refs);
        st.add(s);
        let lg = tape.val(logits);
        let mut qi = 0;
        for it in chunk.iter() {
            let mut acc = [0.0f32; N_ATTRS];
            for q in &it.qs {
                let (off, n) = kind_classes(q.2);
                let row = &lg.data[qi * N_CLASSES + off..qi * N_CLASSES + off + n];
                let best = (0..n).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                if off + best == q.1 { acc[q.3] += 0.5; }
                qi += 1;
            }
            per.push(acc);
        }
    }
    (per, st)
}

/// Training loss of the hebb arms on `items`.
fn hebb_loss(m: &Model, env: &Env, items: &[Item]) -> (f32, Tape, Var, Vec<Var>) {
    let refs: Vec<&Item> = items.iter().collect();
    let mut tape = Tape::new();
    let (lv, logits, _) = m.forward_hebb(&mut tape, env, &refs);
    let tgt: Vec<usize> = items.iter().flat_map(|it| it.qs.iter().map(|q| q.1)).collect();
    let loss = tape.softmax_cross_entropy(logits, tgt);
    let v = tape.val(loss).data[0];
    (v, tape, loss, lv)
}

/// Finite-difference check of the read path: 3 entries each of Wk, Wv, wg, Wq (the 3 of largest
/// analytic gradient, so none is ~0), central difference with eps 1e-2.
fn gradcheck(m: &mut Model, env: &Env, seed: u64, variety: usize) {
    let mut rng = SimpleRng::new(mix_seed(seed, 0x6C4E));
    let items: Vec<Item> = (0..2).map(|_| {
        let w = World::sample(&mut rng, Split::Train);
        let r = render_v(&w, Split::Train, variety, &mut rng);
        let qs = w.questions_v(&mut rng, Split::Train, variety);
        item(env, &r, &qs)
    }).collect();
    // At init the gate gradient is ~1e-5, below the f32 loss resolution; scale (x20) the value
    // projection and the first reader layer so the read matters (a conditioning change only).
    for pi in [WV, O1] { m.par[pi].w.iter_mut().for_each(|x| *x *= 20.0); }
    let (l0, tape, loss, lv) = hebb_loss(m, env, &items);
    let grads = tape.backward(loss);
    eprintln!("gradcheck: loss {l0:.5}");
    let (mut worst, mut dir_worst) = (0.0f64, 0.0f64);
    for (name, pi) in [("Wk", WK), ("Wv", WV), ("wg", WG), ("Wq", WQK)] {
        let g = grads.get(lv[pi]).data.clone();
        let mut idx: Vec<usize> = (0..g.len()).collect();
        idx.sort_by(|&a, &b| g[b].abs().total_cmp(&g[a].abs()));
        for &i in idx.iter().take(3) {
            let orig = m.par[pi].w[i];
            let eps = 1e-2f32;
            m.par[pi].w[i] = orig + eps; let lp = hebb_loss(m, env, &items).0;
            m.par[pi].w[i] = orig - eps; let lm = hebb_loss(m, env, &items).0;
            m.par[pi].w[i] = orig;
            let num = (lp as f64 - lm as f64) / (2.0 * eps as f64);
            let ana = g[i] as f64;
            let rel = (ana - num).abs() / ana.abs().max(num.abs()).max(1e-12);
            // The loss is f32 (resolution ~5e-7), so a central difference at eps 1e-2 resolves
            // gradients only above ~1e-4; smaller entries are printed but not counted.
            let counted = ana.abs() >= 1e-4;
            if counted { worst = worst.max(rel); }
            eprintln!("  {name}[{i}] analytic {ana:+.6e} numeric {num:+.6e} rel {rel:.2e}{}", if counted { "" } else { " (below f32 resolution, not counted)" });
        }
        // Directional check along the unit analytic gradient of the whole tensor (much larger
        // signal than one entry): (L(P + eps d) − L(P − eps d)) / 2 eps should equal ‖g‖.
        let gn = g.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
        if gn > 0.0 {
            let eps = 1e-2f64;
            let orig = m.par[pi].w.clone();
            for (w, (&o, &gi)) in m.par[pi].w.iter_mut().zip(orig.iter().zip(&g)) { *w = o + (eps * gi as f64 / gn) as f32; }
            let lp = hebb_loss(m, env, &items).0;
            for (w, (&o, &gi)) in m.par[pi].w.iter_mut().zip(orig.iter().zip(&g)) { *w = o - (eps * gi as f64 / gn) as f32; }
            let lm = hebb_loss(m, env, &items).0;
            m.par[pi].w = orig;
            let num = (lp as f64 - lm as f64) / (2.0 * eps);
            let rel = (num - gn).abs() / gn;
            dir_worst = dir_worst.max(rel);
            eprintln!("  {name} directional: ‖g‖ {gn:.6e} numeric {num:+.6e} rel {rel:.2e}");
        }
    }
    println!("gradcheck worst relative error: entries (|g| >= 1e-4) {worst:.3e}, directional {dir_worst:.3e}");
}

/// Peak resident memory in MB (Linux /proc), if readable.
fn peak_rss_mb() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    let l = s.lines().find(|l| l.starts_with("VmHWM:"))?;
    Some(l.split_whitespace().nth(1)?.parse::<f64>().ok()? / 1024.0)
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let num = |k: &str, d: usize| val(k).map_or(d, |x| x.parse().unwrap());
    let arm_name = val("--arm").expect("--arm rows|pooled|bag|hebb-sparse|hebb-dense");
    let arm = match arm_name.as_str() { "rows" => Arm::Rows, "pooled" => Arm::Pooled, "bag" => Arm::Bag, "hebb-sparse" => Arm::HebbSparse, "hebb-dense" => Arm::HebbDense, x => panic!("unknown arm {x}") };
    let hebb = matches!(arm, Arm::HebbSparse | Arm::HebbDense);
    let act = |st: &Stats| if arm == Arm::HebbSparse { format!("{:.3}", st.active_frac()) } else { "-".to_string() };
    let out = std::path::PathBuf::from(val("--out").expect("--out"));
    std::fs::create_dir_all(&out).unwrap();
    let (steps, bsz, seed, every, test_n) = (num("--steps", 1000), num("--batch", 16), num("--seed", 0) as u64, num("--every", 1000), num("--test-n", 1000));
    let lr: f32 = val("--lr").map_or(1e-3, |x| x.parse().unwrap());
    let variety = num("--variety", 0);
    assert!(variety <= modgrad_lm_memory_bench::jg0::MAX_VARIETY, "--variety 0|1|2");
    let env = Env::from_hf(variety);
    let test = test_items(&env, test_n);
    let mut m = Model::new(arm, env.de, seed);
    if hebb { eprintln!("{arm_name}: {} parameters, pair-state key {} × value {} | {} test worlds", m.n_params(), m.kw, m.d, test.len()); }
    else { eprintln!("{arm_name}: {} parameters, memory {} rows × {} | {} test worlds", m.n_params(), m.rows, m.d, test.len()); }
    if v.iter().any(|a| a == "--gradcheck") {
        assert!(hebb, "--gradcheck is for the hebb arms");
        gradcheck(&mut m, &env, seed, variety);
        return;
    }

    let mut rng = SimpleRng::new(mix_seed(seed, 0x7124));
    let mut log = std::fs::File::create(out.join("log.jsonl")).unwrap();
    let t0 = std::time::Instant::now();
    let (b1, b2, eps) = (0.9f32, 0.999f32, 1e-8f32);
    let mut run = 0.0f32;
    let summarize = |per: &[[f32; N_ATTRS]]| -> ([f64; N_ATTRS], f64, f64) {
        let n = per.len() as f64;
        let mut a = [0.0f64; N_ATTRS];
        for p in per { for k in 0..N_ATTRS { a[k] += p[k] as f64 / n; } }
        let wm: Vec<f64> = per.iter().map(|p| p.iter().map(|&x| x as f64).sum::<f64>() / N_ATTRS as f64).collect();
        let mean = wm.iter().sum::<f64>() / n;
        let se = (wm.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt() / n.sqrt();
        (a, mean, se)
    };
    for step in 1..=steps {
        let items: Vec<Item> = (0..bsz).map(|_| {
            let w = World::sample(&mut rng, Split::Train);
            let r = render_v(&w, Split::Train, variety, &mut rng);
            let qs = w.questions_v(&mut rng, Split::Train, variety);
            item(&env, &r, &qs)
        }).collect();
        let refs: Vec<&Item> = items.iter().collect();
        let mut tape = Tape::new();
        let (lv, logits) = if hebb { let (lv, lg, _) = m.forward_hebb(&mut tape, &env, &refs); (lv, lg) } else { let (lv, lg, _) = m.forward(&mut tape, &env, &refs); (lv, lg) };
        let tgt: Vec<usize> = items.iter().flat_map(|it| it.qs.iter().map(|q| q.1)).collect();
        let loss = tape.softmax_cross_entropy(logits, tgt);
        let lval = tape.val(loss).data[0];
        let grads = tape.backward(loss);
        let norm = lv.iter().map(|x| grads.get(*x).data.iter().map(|&g| (g as f64) * (g as f64)).sum::<f64>()).sum::<f64>().sqrt() as f32;
        let scale = if norm > 1.0 { 1.0 / norm } else { 1.0 };
        let (c1, c2) = (1.0 - b1.powi(step as i32), 1.0 - b2.powi(step as i32));
        for (p, x) in m.par.iter_mut().zip(&lv) {
            for (i, &g0) in grads.get(*x).data.iter().enumerate() {
                let g = g0 * scale;
                p.m[i] = b1 * p.m[i] + (1.0 - b1) * g; p.v[i] = b2 * p.v[i] + (1.0 - b2) * g * g;
                p.w[i] -= lr * (p.m[i] / c1) / ((p.v[i] / c2).sqrt() + eps);
            }
        }
        run = if step == 1 { lval } else { 0.98 * run + 0.02 * lval };
        if step % every == 0 || step == steps {
            if hebb {
                let (per, st) = evaluate_hebb(&m, &env, &test[..test.len().min(200)], bsz);
                let (a, mean, _) = summarize(&per);
                eprintln!("step {step} train CE {run:.4} | test(200) M1 {:.3} [rel {:.2} {:.2} {:.2} day {:.2} place {:.2} feel {:.2}] active {} gate {:.3} | {:.3} s/step", mean, a[0], a[1], a[2], a[3], a[4], a[5], act(&st), st.mean_gate(), t0.elapsed().as_secs_f32() / step as f32);
                writeln!(log, "{}", serde_json::json!({"step": step, "train_ce": run, "m1": mean, "attrs": a.to_vec(), "active_frac": if arm == Arm::HebbSparse { serde_json::json!(st.active_frac()) } else { serde_json::Value::Null }, "mean_gate": st.mean_gate()})).unwrap();
                continue;
            }
            let (per, sep) = evaluate(&m, &env, &test[..test.len().min(200)], bsz);
            let (a, mean, _) = summarize(&per);
            eprintln!("step {step} train CE {run:.4} | test(200) M1 {:.3} [rel {:.2} {:.2} {:.2} day {:.2} place {:.2} feel {:.2}] separated {:.2} | {:.3} s/step", mean, a[0], a[1], a[2], a[3], a[4], a[5], sep, t0.elapsed().as_secs_f32() / step as f32);
            writeln!(log, "{}", serde_json::json!({"step": step, "train_ce": run, "m1": mean, "attrs": a.to_vec(), "separated": sep})).unwrap();
        }
    }
    if hebb {
        let (per, st) = evaluate_hebb(&m, &env, &test, bsz);
        let (a, mean, se) = summarize(&per);
        let mut summary = serde_json::json!({"arm": arm_name, "steps": steps, "batch": bsz, "seed": seed, "lr": lr, "variety": variety, "params": m.n_params(), "rows": 0, "row_dim": m.d, "key_width": m.kw,
            "test_n": test.len(), "m1_raw": mean, "m1_se": se, "attrs": {"rel0": a[0], "rel1": a[1], "rel2": a[2], "day": a[3], "place": a[4], "feeling": a[5]},
            "separated": serde_json::Value::Null, "active_frac": if arm == Arm::HebbSparse { serde_json::json!(st.active_frac()) } else { serde_json::Value::Null }, "mean_gate": st.mean_gate(),
            "final_train_ce": run,
            "per_world": per.iter().map(|p| p.iter().map(|&x| x as f64).sum::<f64>() / N_ATTRS as f64).collect::<Vec<_>>()});
        let mut line = format!("{arm_name} s{seed}: M1 raw {:.4} (s.e. {:.4}) | rel {:.3} {:.3} {:.3} day {:.3} place {:.3} feeling {:.3}", mean, se, a[0], a[1], a[2], a[3], a[4], a[5]);
        for (tag, base, names, tmpl, lvl) in [("a", A_BASE, Split::Train, Split::Train, variety), ("b", B_BASE, Split::Train, Split::HeldOut, 0), ("c", C_BASE, Split::HeldOut, Split::Train, 0)] {
            let set = set_items(&env, base, names, tmpl, lvl, 1000);
            let (pe, _) = evaluate_hebb(&m, &env, &set, bsz);
            let (sa, sm, sse) = summarize(&pe);
            summary[format!("m1_raw_{tag}")] = serde_json::json!(sm);
            summary[format!("m1_se_{tag}")] = serde_json::json!(sse);
            summary[format!("attrs_{tag}")] = serde_json::json!({"rel0": sa[0], "rel1": sa[1], "rel2": sa[2], "day": sa[3], "place": sa[4], "feeling": sa[5]});
            line += &format!(" | {} {:.4}", tag.to_uppercase(), sm);
        }
        summary["seconds"] = serde_json::json!(t0.elapsed().as_secs_f32());
        std::fs::write(out.join("summary.json"), serde_json::to_string(&summary).unwrap()).unwrap();
        println!("{line} | active {} gate {:.3}", act(&st), st.mean_gate());
        if let Some(mb) = peak_rss_mb() { eprintln!("peak RSS {mb:.0} MB"); }
        return;
    }
    let (per, sep) = evaluate(&m, &env, &test, bsz);
    let (a, mean, se) = summarize(&per);
    let summary = serde_json::json!({"arm": arm_name, "steps": steps, "batch": bsz, "seed": seed, "lr": lr, "variety": variety, "params": m.n_params(), "rows": m.rows, "row_dim": m.d,
        "test_n": test.len(), "m1_raw": mean, "m1_se": se, "attrs": {"rel0": a[0], "rel1": a[1], "rel2": a[2], "day": a[3], "place": a[4], "feeling": a[5]},
        "separated": sep, "final_train_ce": run, "seconds": t0.elapsed().as_secs_f32(),
        "per_world": per.iter().map(|p| p.iter().map(|&x| x as f64).sum::<f64>() / N_ATTRS as f64).collect::<Vec<_>>()});
    std::fs::write(out.join("summary.json"), serde_json::to_string(&summary).unwrap()).unwrap();
    println!("{arm_name} s{seed}: M1 raw {:.4} (s.e. {:.4}) | rel {:.3} {:.3} {:.3} day {:.3} place {:.3} feeling {:.3} | separated {:.3}", mean, se, a[0], a[1], a[2], a[3], a[4], a[5], sep);
}

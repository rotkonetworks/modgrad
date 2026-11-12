//! D1 student (docs/design/chess-distill.md, item 4): a CTM that reads the
//! frozen BT5 encoder's 64 square states (multi-token batched attention, one
//! query per tick from the action sync) and outputs a policy over the legal
//! moves, trained on a teacher's move distribution.
//!
//! Head: `output_proj` gives `F` features `h` per tick; a move's logit is
//! `h · (FROM[from] + TO[to] + PROMO[promo])`, with squares in the planes' POV
//! frame (ranks mirrored when black is to move: `sq ^ 56`), so the head sees
//! the same orientation as the encoder's tokens. Masked to the legal moves.
//!
//! Loss: cross-entropy to the teacher distribution, `−Σ p log q`, at the last
//! tick (`LossTicks::Last`) or averaged over every tick (`LossTicks::Mean`).

use modgrad_ctm::config::{CtmConfig, ExitStrategy};
use modgrad_ctm::forward::{ctm_backward_typed_batched, ctm_forward_typed_batched_with_cache_tokens};
use modgrad_ctm::synapse::UNetGradsTyped;
use modgrad_ctm::weights::{CtmGradientsTyped, CtmWeights, CtmWeightsTyped};
use modgrad_device::backend::tensor::{Cpu, Tensor};
use rand::SeedableRng;

use crate::ctm_core::{core_pairs, CtmSize};
use crate::nn::{self, AdamHyper, Param};

pub const SQUARES: usize = 64;
/// Promotion slots: none, n, b, r, q.
pub const PROMOS: usize = 5;

/// One training or evaluation position: encoder states and the legal moves.
pub struct Pos {
    /// `[64 × hidden]` f32, POV square order.
    pub states: Vec<f32>,
    /// (from, to, promo) per legal move, POV frame.
    pub moves: Vec<(usize, usize, usize)>,
    /// Teacher probabilities over `moves` (sums to 1); empty when unlabelled.
    pub p: Vec<f32>,
}

/// Parse a UCI move into (from, to, promo) in the POV frame.
pub fn move_feat(uci: &str, black_to_move: bool) -> (usize, usize, usize) {
    let b = uci.as_bytes();
    assert!(b.len() == 4 || b.len() == 5, "bad uci {uci}");
    let sq = |f: u8, r: u8| -> usize {
        assert!((b'a'..=b'h').contains(&f) && (b'1'..=b'8').contains(&r), "bad uci {uci}");
        let s = (r - b'1') as usize * 8 + (f - b'a') as usize;
        if black_to_move { s ^ 56 } else { s }
    };
    let promo = match b.get(4) { None => 0, Some(b'n') => 1, Some(b'b') => 2, Some(b'r') => 3, Some(b'q') => 4, Some(c) => panic!("bad promo {}", *c as char) };
    (sq(b[0], b[1]), sq(b[2], b[3]), promo)
}

fn softmax(l: &[f32]) -> Vec<f32> {
    let m = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let e: Vec<f32> = l.iter().map(|x| (x - m).exp()).collect();
    let z: f32 = e.iter().sum();
    e.iter().map(|x| x / z).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossTicks { Last, Mean }

pub struct Student {
    pub w: CtmWeightsTyped<Cpu>,
    pub hidden: usize,
    pub feat: usize,
    pub from: Param,
    pub to: Param,
    pub promo: Param,
    /// Optional per-square read (`wf`, `wt`, each `[hidden]`): adds
    /// `wf · x_from + wt · x_to` to a move's logit at every tick, read from the
    /// move's own two square states. Off by default.
    pub skip: Option<(Param, Param)>,
    core_m: Vec<(Vec<f32>, Vec<f32>)>,
    hyper: AdamHyper,
    pub clip: f32,
}

impl Student {
    /// `ticks` CTM iterations; no attention sink (multi-token refuses one).
    pub fn new(size: CtmSize, hidden: usize, ticks: usize, seed: u64) -> Self {
        let cfg = CtmConfig {
            iterations: ticks,
            attn_sink: modgrad_ctm::AttnSink::Off,
            exit_strategy: ExitStrategy::None,
            ..size.config()
        };
        let feat = cfg.out_dims;
        let cw = CtmWeights::new_seeded(cfg, hidden, seed);
        let mut w = CtmWeightsTyped::<Cpu>::from_untyped(&cw).expect("typed weights");
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x5eed_c4e5);
        let from = Param::uniform(SQUARES * feat, feat, &mut rng);
        let to = Param::uniform(SQUARES * feat, feat, &mut rng);
        let promo = Param::uniform(PROMOS * feat, feat, &mut rng);
        let g = CtmGradientsTyped::<Cpu>::zeros(&w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&w.synapse).unwrap();
        let core_m = core_pairs(&mut w, &g, &ug).iter().map(|(t, _)| (vec![0.0; t.len()], vec![0.0; t.len()])).collect();
        Self { w, hidden, feat, from, to, promo, skip: None, core_m, hyper: AdamHyper::new(1e-3), clip: 1.0 }
    }

    pub fn ticks(&self) -> usize { self.w.config.iterations }

    /// Turn on the per-square read, zero-initialised (the student starts as without it).
    pub fn enable_skip(&mut self) { self.skip = Some((Param::zeros(self.hidden), Param::zeros(self.hidden))); }

    /// The per-square read's logit per move (zeros when off).
    fn skip_logits(&self, pos: &Pos) -> Vec<f32> {
        let Some((wf, wt)) = &self.skip else { return vec![0.0; pos.moves.len()] };
        let hd = self.hidden;
        let dot = |w: &[f32], sq: usize| -> f32 { w.iter().zip(&pos.states[sq * hd..(sq + 1) * hd]).map(|(a, b)| a * b).sum() };
        let (mut lf, mut lt) = ([f32::NAN; SQUARES], [f32::NAN; SQUARES]);
        pos.moves.iter().map(|&(a, b, _)| {
            if lf[a].is_nan() { lf[a] = dot(&wf.w, a); }
            if lt[b].is_nan() { lt[b] = dot(&wt.w, b); }
            lf[a] + lt[b]
        }).collect()
    }

    fn obs(&self, batch: &[&Pos]) -> Vec<f32> {
        let mut o = Vec::with_capacity(batch.len() * SQUARES * self.hidden);
        for p in batch { assert_eq!(p.states.len(), SQUARES * self.hidden); o.extend_from_slice(&p.states); }
        o
    }

    fn start(&self, b: usize) -> (Vec<f32>, Vec<f32>) {
        (self.w.start_activated.to_vec().unwrap().repeat(b), self.w.start_trace.to_vec().unwrap().repeat(b))
    }

    /// Logits over `pos.moves` from features `h` (`[feat]`).
    pub fn logits(&self, h: &[f32], pos: &Pos) -> Vec<f32> {
        let f = self.feat;
        let sk = self.skip_logits(pos);
        pos.moves.iter().zip(sk).map(|(&(a, b, c), s)| {
            s + (0..f).map(|j| h[j] * (self.from.w[a * f + j] + self.to.w[b * f + j] + self.promo.w[c * f + j])).sum::<f32>()
        }).collect()
    }

    /// Per-tick features `[ticks][batch × feat]` (forward only).
    pub fn features(&self, batch: &[&Pos]) -> Vec<Vec<f32>> {
        let (mut a, mut t) = self.start(batch.len());
        let (preds, _) = ctm_forward_typed_batched_with_cache_tokens(&self.w, &mut a, &mut t, &self.obs(batch), batch.len(), SQUARES).unwrap();
        preds
    }

    /// One AdamW step on the teacher cross-entropy. Returns the mean loss.
    pub fn train_step(&mut self, batch: &[&Pos], lr: f32, ticks: LossTicks) -> f32 {
        let (loss, g, ug) = self.loss_grads(batch, ticks);
        let mut sq = 0.0f64;
        for (_, gt) in &core_pairs(&mut self.w, &g, &ug) { sq += gt.buffer().as_slice().iter().map(|&x| (x as f64).powi(2)).sum::<f64>(); }
        for p in [&self.from, &self.to, &self.promo] { sq += p.grad_sq(); }
        if let Some((wf, wt)) = &self.skip { sq += wf.grad_sq() + wt.grad_sq(); }
        let norm = sq.sqrt() as f32;
        let scale = if norm > self.clip { self.clip / norm } else { 1.0 };
        self.hyper.t += 1;
        self.hyper.lr = lr;
        let h = self.hyper;
        for p in [&mut self.from, &mut self.to, &mut self.promo] { p.adamw(&h, scale); }
        if let Some((wf, wt)) = &mut self.skip { wf.adamw(&h, scale); wt.adamw(&h, scale); }
        for ((wt, gt), (m, v)) in core_pairs(&mut self.w, &g, &ug).into_iter().zip(self.core_m.iter_mut()) {
            nn::adamw_slice(wt.buffer_mut().as_mut_slice(), gt.buffer().as_slice(), m, v, &h, scale, false);
        }
        loss
    }

    /// The loss alone (forward only).
    pub fn loss(&self, batch: &[&Pos], ticks: LossTicks) -> f32 {
        let (f, k) = (self.feat, self.ticks());
        let preds = self.features(batch);
        let used: Vec<usize> = match ticks { LossTicks::Last => vec![k - 1], LossTicks::Mean => (0..k).collect() };
        let wt = 1.0 / (batch.len() * used.len()) as f32;
        let mut loss = 0.0f32;
        for &tk in &used { for (b, pos) in batch.iter().enumerate() {
            let q = softmax(&self.logits(&preds[tk][b * f..(b + 1) * f], pos));
            for m in 0..pos.moves.len() { loss -= wt * pos.p[m] * q[m].max(1e-12).ln(); }
        } }
        loss
    }

    /// Loss and gradients: head grads land in `from/to/promo.g`, core grads
    /// are returned.
    pub fn loss_grads(&mut self, batch: &[&Pos], ticks: LossTicks) -> (f32, CtmGradientsTyped<Cpu>, UNetGradsTyped<Cpu>) {
        let (bsz, f, k) = (batch.len(), self.feat, self.ticks());
        for p in [&mut self.from, &mut self.to, &mut self.promo] { p.zero_grad(); }
        if let Some((wf, wt)) = &mut self.skip { wf.zero_grad(); wt.zero_grad(); }
        // Per position and square: d loss / d (from-square read), d loss / d (to-square read), summed over ticks.
        let mut d_sq: Vec<([f32; SQUARES], [f32; SQUARES])> = vec![([0.0; SQUARES], [0.0; SQUARES]); bsz];
        let (mut a, mut t) = self.start(bsz);
        let (preds, cache) = ctm_forward_typed_batched_with_cache_tokens(&self.w, &mut a, &mut t, &self.obs(batch), bsz, SQUARES).unwrap();
        let used: Vec<usize> = match ticks { LossTicks::Last => vec![k - 1], LossTicks::Mean => (0..k).collect() };
        let wt = 1.0 / (bsz * used.len()) as f32;
        let mut d_preds: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; bsz * f]).collect();
        let mut loss = 0.0f32;
        for &tk in &used {
            for (b, pos) in batch.iter().enumerate() {
                let h = &preds[tk][b * f..(b + 1) * f];
                let q = softmax(&self.logits(h, pos));
                for (m, &(fa, tb, pc)) in pos.moves.iter().enumerate() {
                    loss -= wt * pos.p[m] * q[m].max(1e-12).ln();
                    let dl = wt * (q[m] - pos.p[m]);
                    if dl == 0.0 { continue; }
                    d_sq[b].0[fa] += dl;
                    d_sq[b].1[tb] += dl;
                    let dh = &mut d_preds[tk][b * f..(b + 1) * f];
                    for j in 0..f {
                        let e = self.from.w[fa * f + j] + self.to.w[tb * f + j] + self.promo.w[pc * f + j];
                        dh[j] += dl * e;
                        let gh = dl * h[j];
                        self.from.g[fa * f + j] += gh;
                        self.to.g[tb * f + j] += gh;
                        self.promo.g[pc * f + j] += gh;
                    }
                }
            }
        }
        if let Some((wf, wt)) = &mut self.skip {
            let hd = self.hidden;
            for (pos, (df, dt)) in batch.iter().zip(&d_sq) {
                for sq in 0..SQUARES {
                    let x = &pos.states[sq * hd..(sq + 1) * hd];
                    if df[sq] != 0.0 { for (g, xv) in wf.g.iter_mut().zip(x) { *g += df[sq] * xv; } }
                    if dt[sq] != 0.0 { for (g, xv) in wt.g.iter_mut().zip(x) { *g += dt[sq] * xv; } }
                }
            }
        }
        let mut g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let mut ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(bsz * SQUARES * self.hidden).unwrap();
        ctm_backward_typed_batched(&self.w, &cache, &d_preds, &mut g, &mut ug, &mut d_obs).unwrap();
        (loss, g, ug)
    }

    /// Per tick: (mean CE to the teacher, top-1 agreement with the teacher's
    /// argmax) over labelled positions, and the argmax move index per position.
    pub fn evaluate(&self, positions: &[&Pos], batch: usize) -> (Vec<(f64, f64)>, Vec<Vec<usize>>) {
        let (k, f) = (self.ticks(), self.feat);
        let mut ce = vec![0.0f64; k];
        let mut agree = vec![0.0f64; k];
        let mut choice: Vec<Vec<usize>> = vec![Vec::with_capacity(positions.len()); k];
        let mut labelled = 0usize;
        for chunk in positions.chunks(batch) {
            let preds = self.features(chunk);
            for (b, pos) in chunk.iter().enumerate() {
                if !pos.p.is_empty() { labelled += 1; }
                for tk in 0..k {
                    let l = self.logits(&preds[tk][b * f..(b + 1) * f], pos);
                    let best = nn::argmax(&l) as usize;
                    choice[tk].push(best);
                    if !pos.p.is_empty() {
                        let q = softmax(&l);
                        ce[tk] -= pos.p.iter().zip(&q).map(|(p, q)| (*p as f64) * (q.max(1e-12) as f64).ln()).sum::<f64>();
                        if best == nn::argmax(&pos.p) as usize { agree[tk] += 1.0; }
                    }
                }
            }
        }
        let n = labelled.max(1) as f64;
        ((0..k).map(|t| (ce[t] / n, agree[t] / n)).collect(), choice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_feat_mirrors_ranks_for_black() {
        assert_eq!(move_feat("e2e4", false), (12, 28, 0));
        // Black's e7e5 is "e2e4" from black's point of view.
        assert_eq!(move_feat("e7e5", true), (12, 28, 0));
        assert_eq!(move_feat("a7a8q", false), (48, 56, 4));
    }

    /// Finite differences of the teacher CE against the analytic gradient,
    /// for the head (`from`) and a core weight the head feeds (`output_proj`,
    /// so the head → CTM `d_preds` link is checked), with mean-over-ticks loss.
    #[test]
    fn student_gradients_match_finite_differences() {
        let size = CtmSize { d_model: 16, d_input: 8, d_obs: 8, d_feat: 8, memory_length: 4, synapse_depth: 2 };
        let hidden = 6;
        let mut s = Student::new(size, hidden, 3, 11);
        let data: Vec<Pos> = (0..3).map(|seed| Pos {
            states: (0..SQUARES * hidden).map(|i| (((i * 29 + seed * 13) % 19) as f32 - 9.0) * 0.08).collect(),
            moves: vec![(12, 28, 0), (6, 21, 0), (1, 18, 0), (48, 56, 4)],
            p: vec![0.4, 0.3, 0.2, 0.1],
        }).collect();
        let refs: Vec<&Pos> = data.iter().collect();
        let (_, g, _) = s.loss_grads(&refs, LossTicks::Mean);
        let eps = 1e-2f32;
        let close = |name: &str, an: f32, num: f32| {
            let tol = 3e-2 * an.abs().max(num.abs()).max(1e-3);
            assert!((an - num).abs() <= tol, "{name}: analytic {an} vs numeric {num}");
        };
        let f = s.feat;
        for i in [12 * f, 12 * f + 3, 6 * f + 1, 48 * f + 7] {
            let an = s.from.g[i];
            let o = s.from.w[i];
            s.from.w[i] = o + eps; let lp = s.loss(&refs, LossTicks::Mean);
            s.from.w[i] = o - eps; let lm = s.loss(&refs, LossTicks::Mean);
            s.from.w[i] = o;
            close(&format!("from[{i}]"), an, (lp - lm) / (2.0 * eps));
        }
        // The per-square read: non-zero weights, gradients for `wf` and `wt`.
        s.enable_skip();
        for (i, w) in s.skip.as_mut().unwrap().0.w.iter_mut().enumerate() { *w = 0.1 * (i as f32 - 2.0); }
        for (i, w) in s.skip.as_mut().unwrap().1.w.iter_mut().enumerate() { *w = 0.07 * (3.0 - i as f32); }
        let (_, g, _) = s.loss_grads(&refs, LossTicks::Mean);
        for i in 0..hidden {
            for which in 0..2 {
                fn par(s: &mut Student, which: usize) -> &mut Param { let (a, b) = s.skip.as_mut().unwrap(); if which == 0 { a } else { b } }
                let (an, o) = (par(&mut s, which).g[i], par(&mut s, which).w[i]);
                par(&mut s, which).w[i] = o + eps; let lp = s.loss(&refs, LossTicks::Mean);
                par(&mut s, which).w[i] = o - eps; let lm = s.loss(&refs, LossTicks::Mean);
                par(&mut s, which).w[i] = o;
                close(&format!("skip[{which}][{i}]"), an, (lp - lm) / (2.0 * eps));
            }
        }
        let go = g.out_proj_w.to_vec().unwrap();
        for i in (0..go.len()).step_by(17) {
            let o = s.w.output_proj.weight.buffer().as_slice()[i];
            s.w.output_proj.weight.buffer_mut().as_mut_slice()[i] = o + eps; let lp = s.loss(&refs, LossTicks::Mean);
            s.w.output_proj.weight.buffer_mut().as_mut_slice()[i] = o - eps; let lm = s.loss(&refs, LossTicks::Mean);
            s.w.output_proj.weight.buffer_mut().as_mut_slice()[i] = o;
            close(&format!("out_proj_w[{i}]"), go[i], (lp - lm) / (2.0 * eps));
        }
    }

    /// The student can fit a fixed teacher on a handful of positions: the
    /// training loss falls (the head + multi-token CTM path learns).
    #[test]
    fn student_fits_a_tiny_teacher() {
        let size = CtmSize { d_model: 16, d_input: 8, d_obs: 8, d_feat: 8, memory_length: 4, synapse_depth: 2 };
        let hidden = 6;
        let mut s = Student::new(size, hidden, 2, 7);
        let mk = |seed: usize| Pos {
            states: (0..SQUARES * hidden).map(|i| (((i * 31 + seed * 17) % 23) as f32 - 11.0) * 0.05).collect(),
            moves: vec![(12, 28, 0), (6, 21, 0), (1, 18, 0)],
            p: { let mut p = vec![0.1, 0.1, 0.1]; p[seed % 3] = 0.8; p },
        };
        let data: Vec<Pos> = (0..6).map(mk).collect();
        let refs: Vec<&Pos> = data.iter().collect();
        let first = s.train_step(&refs, 3e-3, LossTicks::Last);
        let mut last = first;
        for _ in 0..300 { last = s.train_step(&refs, 3e-3, LossTicks::Last); }
        assert!(last < 0.8 * first, "loss did not fall: {first} -> {last}");
    }
}

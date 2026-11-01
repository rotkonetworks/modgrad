//! M3d (docs/design/carlsen-test.md §13): the CTM as the key encoder of the
//! Carlsen test. The board goes through the workspace's [`FlatEncoder`] (one
//! embedding per (square, piece code), summed: the D1 encoder of the other CTM
//! tasks) into a `CtmSize` core that runs `k` ticks; the tick-`k` feature goes
//! through `Linear(d_feat -> 64)` and `tanh`; the code is the sign. Trained
//! with exactly the contrastive loss, pairs and training split of
//! [`super::recall_encoder`] (shared code), and used as a [`BoardCoder`].
//!
//! The optimiser step (core tensors listed by `core_pairs`, AdamW, global-norm
//! clip) is a copy of `CtmModel::train_step`'s, because that one is private to
//! `ctm_core.rs` and task-loss only.

use super::chess_recall::{squares_of, BoardCoder};
use super::recall_encoder::{contrastive_loss, games_by_player, sample_pairs, TrainCfg, TrainGame, CODE_BITS};
use crate::ctm_core::{CtmSize, FlatEncoder};
use crate::nn::{self, AdamHyper, Param};
use crate::{Example, TaskSpec};
use modgrad_ctm::forward::{ctm_backward_typed_batched, ctm_forward_typed_batched, ctm_forward_typed_batched_with_cache};
use modgrad_ctm::synapse::UNetGradsTyped;
use modgrad_ctm::weights::{CtmGradientsTyped, CtmWeights, CtmWeightsTyped};
use modgrad_device::backend::tensor::{Cpu, Tensor};
use rand::SeedableRng;
use std::path::Path;

/// Squares and piece codes: token ids `0..13` at each of 64 positions.
const VOCAB: usize = 13;

/// (weight, grad) pairs of every core tensor the batched backward trains
/// (same list and order as `ctm_core`).
fn core_pairs<'a>(
    w: &'a mut CtmWeightsTyped<Cpu>,
    g: &'a CtmGradientsTyped<Cpu>,
    ug: &'a UNetGradsTyped<Cpu>,
) -> Vec<(&'a mut Tensor<Cpu>, &'a Tensor<Cpu>)> {
    let mut v: Vec<(&mut Tensor<Cpu>, &Tensor<Cpu>)> = Vec::new();
    let s = &mut w.synapse;
    v.push((&mut s.first_projection.linear.weight, &ug.first.d_w));
    v.push((&mut s.first_projection.linear.bias, &ug.first.d_b));
    v.push((&mut s.first_projection.ln_gamma, &ug.first.d_gamma));
    v.push((&mut s.first_projection.ln_beta, &ug.first.d_beta));
    for (blk, gb) in s.down_blocks.iter_mut().zip(&ug.downs).chain(s.up_blocks.iter_mut().zip(&ug.ups)) {
        v.push((&mut blk.linear.weight, &gb.d_w));
        v.push((&mut blk.linear.bias, &gb.d_b));
        v.push((&mut blk.ln_gamma, &gb.d_gamma));
        v.push((&mut blk.ln_beta, &gb.d_beta));
    }
    for (t, gt) in s.skip_ln_gamma.iter_mut().zip(&ug.skip_d_gamma) {
        v.push((t, gt));
    }
    for (t, gt) in s.skip_ln_beta.iter_mut().zip(&ug.skip_d_beta) {
        v.push((t, gt));
    }
    v.push((&mut w.nlm_stage1.weights, &g.nlm_s1_w));
    v.push((&mut w.nlm_stage1.biases, &g.nlm_s1_b));
    if let (Some(s2), Some(gw), Some(gb)) = (w.nlm_stage2.as_mut(), g.nlm_s2_w.as_ref(), g.nlm_s2_b.as_ref()) {
        v.push((&mut s2.weights, gw));
        v.push((&mut s2.biases, gb));
    }
    v.push((&mut w.kv_proj.weight, &g.kv_proj_w));
    v.push((&mut w.kv_proj.bias, &g.kv_proj_b));
    v.push((&mut w.kv_ln_gamma, &g.kv_ln_d_gamma));
    v.push((&mut w.kv_ln_beta, &g.kv_ln_d_beta));
    v.push((&mut w.q_proj.weight, &g.q_proj_w));
    v.push((&mut w.q_proj.bias, &g.q_proj_b));
    v.push((&mut w.mha_in_proj.weight, &g.mha_in_w));
    v.push((&mut w.mha_in_proj.bias, &g.mha_in_b));
    v.push((&mut w.mha_out_proj.weight, &g.mha_out_w));
    v.push((&mut w.mha_out_proj.bias, &g.mha_out_b));
    v.push((&mut w.output_proj.weight, &g.out_proj_w));
    v.push((&mut w.output_proj.bias, &g.out_proj_b));
    v
}

pub struct CtmKey {
    pub size: CtmSize,
    /// Ticks run; training reads the last.
    pub k: usize,
    /// The tick (1-based, <= k) whose feature the code is read from.
    pub read_tick: usize,
    pub seed: u64,
    enc: FlatEncoder,
    w: CtmWeightsTyped<Cpu>,
    hw: Param,
    hb: Param,
}

fn tokens(board: &[u64; 4]) -> Example {
    Example { tokens: squares_of(board).iter().map(|&c| u32::from(c)).collect(), target: 0, accept: Vec::new(), key: 0, tag: 0 }
}

impl CtmKey {
    pub fn new(size: CtmSize, k: usize, seed: u64) -> Self {
        let cw = CtmWeights::new_seeded(size.config(), size.d_obs, seed);
        let mut w = CtmWeightsTyped::<Cpu>::from_untyped(&cw).expect("typed weights");
        w.config.iterations = k;
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed ^ 0x4B_45_59);
        let spec = TaskSpec { name: "board".into(), vocab: VOCAB, seq_len: 64, n_classes: CODE_BITS };
        let enc = FlatEncoder::new(&spec, size.d_obs, &mut rng);
        let hw = Param::uniform(CODE_BITS * size.d_feat, size.d_feat, &mut rng);
        Self { size, k, read_tick: k, seed, enc, w, hw, hb: Param::zeros(CODE_BITS) }
    }

    /// Parameters: core, encoder and code head.
    pub fn n_params(&self) -> usize {
        self.w.n_params() + self.enc.n_params() + self.hw.len() + self.hb.len()
    }

    fn start_state(&self, batch: usize) -> (Vec<f32>, Vec<f32>) {
        let a = self.w.start_activated.to_vec().unwrap();
        let t = self.w.start_trace.to_vec().unwrap();
        (a.repeat(batch), t.repeat(batch))
    }

    /// Pre-`tanh` codes (`boards x CODE_BITS`) read at `tick` (1-based).
    fn pre_codes(&self, boards: &[[u64; 4]], tick: usize) -> Vec<f32> {
        let batch: Vec<Example> = boards.iter().map(tokens).collect();
        let obs = self.enc.forward(&batch);
        let (mut act, mut tr) = self.start_state(boards.len());
        let (preds, _) = ctm_forward_typed_batched(&self.w, &mut act, &mut tr, &obs, boards.len()).unwrap();
        nn::linear_fwd(&preds[tick - 1], &self.hw.w, &self.hb.w, boards.len(), self.size.d_feat, CODE_BITS)
    }

    /// One training step's loss and gradients (left in the params and returned).
    fn loss_grad(&mut self, boards: &[[u64; 4]], labels: &[super::recall_encoder::PairLabel], cfg: &TrainCfg)
        -> (f32, f32, CtmGradientsTyped<Cpu>, UNetGradsTyped<Cpu>) {
        let rows = boards.len();
        let df = self.size.d_feat;
        let batch: Vec<Example> = boards.iter().map(tokens).collect();
        let obs = self.enc.forward(&batch);
        let (mut act, mut tr) = self.start_state(rows);
        let (preds, cache) = ctm_forward_typed_batched_with_cache(&self.w, &mut act, &mut tr, &obs, rows).unwrap();
        let feat = &preds[self.k - 1];
        let u = nn::linear_fwd(feat, &self.hw.w, &self.hb.w, rows, df, CODE_BITS);
        let z: Vec<f32> = u.iter().map(|v| v.tanh()).collect();
        let (total, nce, dz) = contrastive_loss(&z, labels, cfg);
        let du: Vec<f32> = dz.iter().zip(&z).map(|(d, zv)| d * (1.0 - zv * zv)).collect();
        let d_feat = nn::linear_bwd(&du, feat, &self.hw.w, &mut self.hw.g, &mut self.hb.g, rows, df, CODE_BITS, true);
        let mut d_preds: Vec<Vec<f32>> = (0..self.k).map(|_| vec![0.0f32; rows * df]).collect();
        d_preds[self.k - 1] = d_feat;
        let mut g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let mut ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(rows * self.size.d_obs).unwrap();
        ctm_backward_typed_batched(&self.w, &cache, &d_preds, &mut g, &mut ug, &mut d_obs).unwrap();
        self.enc.backward(&batch, &d_obs.to_vec().unwrap());
        (total, nce, g, ug)
    }

    /// Save: one JSON line (size, ticks, seed) then every trained tensor as
    /// little-endian f32 (core tensors, encoder table and bias, head).
    pub fn save(&mut self, path: &Path) -> Result<(), String> {
        let head = serde_json::json!({
            "format": "recall-ctm-key-v1", "d_model": self.size.d_model, "d_input": self.size.d_input, "d_obs": self.size.d_obs,
            "d_feat": self.size.d_feat, "memory_length": self.size.memory_length, "synapse_depth": self.size.synapse_depth,
            "k": self.k, "seed": self.seed,
        });
        let mut out = format!("{head}\n").into_bytes();
        let g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        let mut put = |v: &[f32]| v.iter().for_each(|x| out.extend_from_slice(&x.to_le_bytes()));
        for (t, _) in core_pairs(&mut self.w, &g, &ug) {
            put(t.buffer().as_slice());
        }
        for p in [&self.enc.table, &self.enc.bias, &self.hw, &self.hb] {
            put(&p.w);
        }
        std::fs::write(path, out).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let nl = b.iter().position(|&c| c == b'\n').ok_or("no header line")?;
        let h: serde_json::Value = serde_json::from_slice(&b[..nl]).map_err(|e| e.to_string())?;
        if h["format"] != "recall-ctm-key-v1" {
            return Err(format!("{}: not a ctm-key file", path.display()));
        }
        let u = |k: &str| h[k].as_u64().map(|v| v as usize).ok_or(format!("header {k}"));
        let size = CtmSize {
            d_model: u("d_model")?, d_input: u("d_input")?, d_obs: u("d_obs")?, d_feat: u("d_feat")?,
            memory_length: u("memory_length")?, synapse_depth: u("synapse_depth")?,
        };
        let mut m = Self::new(size, u("k")?, h["seed"].as_u64().ok_or("header seed")?);
        let mut at = nl + 1;
        let mut fill = |dst: &mut [f32]| -> Result<(), String> {
            let n = 4 * dst.len();
            let src = b.get(at..at + n).ok_or("file too short")?;
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes(c.try_into().unwrap());
            }
            at += n;
            Ok(())
        };
        let g = CtmGradientsTyped::<Cpu>::zeros(&m.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&m.w.synapse).unwrap();
        for (t, _) in core_pairs(&mut m.w, &g, &ug) {
            fill(t.buffer_mut().as_mut_slice())?;
        }
        for p in [&mut m.enc.table, &mut m.enc.bias, &mut m.hw, &mut m.hb] {
            fill(&mut p.w)?;
        }
        if at != b.len() {
            return Err(format!("{}: {} trailing bytes", path.display(), b.len() - at));
        }
        Ok(m)
    }
}

impl BoardCoder for CtmKey {
    fn code(&self, board: &[u64; 4]) -> u64 {
        self.codes(std::slice::from_ref(board))[0]
    }
    fn codes(&self, boards: &[[u64; 4]]) -> Vec<u64> {
        let u = self.pre_codes(boards, self.read_tick);
        u.chunks(CODE_BITS).map(|r| r.iter().enumerate().fold(0u64, |c, (j, &x)| c | ((x > 0.0) as u64) << j)).collect()
    }
}

/// Train a [`CtmKey`] on `games` with `cfg` (the §11.2 recipe; `cfg.hidden` is
/// unused). `log(step, total, infonce, grad norm)` every 250 steps.
pub fn train(games: &[TrainGame], size: CtmSize, k: usize, cfg: &TrainCfg, mut log: impl FnMut(usize, f32, f32, f32)) -> CtmKey {
    assert!(games.len() >= 2 && k >= 1);
    let mut rng = rand::rngs::StdRng::seed_from_u64(cfg.seed ^ 0x454E_43);
    let mut net = CtmKey::new(size, k, cfg.seed);
    let by_player = games_by_player(games);
    let mut h = AdamHyper::new(cfg.lr);
    h.wd = cfg.wd;
    // Moments of the core tensors.
    let mut core_m: Vec<(Vec<f32>, Vec<f32>)> = {
        let g = CtmGradientsTyped::<Cpu>::zeros(&net.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&net.w.synapse).unwrap();
        core_pairs(&mut net.w, &g, &ug).iter().map(|(t, _)| (vec![0.0; t.len()], vec![0.0; t.len()])).collect()
    };
    for step in 0..cfg.steps {
        let (labels, picks) = sample_pairs(games, &by_player, cfg.batch, cfg.p_same_game, &mut rng);
        let boards: Vec<[u64; 4]> = picks.iter().map(|p| p.0).chain(picks.iter().map(|p| p.1)).collect();
        for p in [&mut net.enc.table, &mut net.enc.bias, &mut net.hw, &mut net.hb] {
            p.zero_grad();
        }
        let (total, nce, g, ug) = net.loss_grad(&boards, &labels, cfg);
        let mut sq = 0.0f64;
        for (_, gt) in core_pairs(&mut net.w, &g, &ug) {
            sq += gt.buffer().as_slice().iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        }
        for p in [&net.enc.table, &net.enc.bias, &net.hw, &net.hb] {
            sq += p.grad_sq();
        }
        let gn = sq.sqrt() as f32;
        let clip = if gn > cfg.clip { cfg.clip / gn } else { 1.0 };
        let t = (step as f32 + 1.0) / cfg.warmup.max(1) as f32;
        let cos = 0.5 * (1.0 + (std::f32::consts::PI * step as f32 / cfg.steps as f32).cos());
        h.lr = cfg.lr * t.min(1.0) * cos;
        h.t = step as u32 + 1;
        for p in [&mut net.enc.table, &mut net.enc.bias, &mut net.hw, &mut net.hb] {
            p.adamw(&h, clip);
        }
        for ((wt, gt), (m, v)) in core_pairs(&mut net.w, &g, &ug).into_iter().zip(core_m.iter_mut()) {
            nn::adamw_slice(wt.buffer_mut().as_mut_slice(), gt.buffer().as_slice(), m, v, &h, clip, false);
        }
        if step % 250 == 0 || step + 1 == cfg.steps {
            log(step, total, nce, gn);
        }
    }
    net
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn board(rng: &mut rand::rngs::StdRng) -> [u64; 4] {
        let mut w = [0u64; 4];
        for s in 0..64usize {
            if rng.random_bool(0.3) {
                w[s / 16] |= rng.random_range(1..=12u64) << (4 * (s % 16));
            }
        }
        w
    }

    #[test]
    fn codes_are_batch_invariant_and_round_trip() {
        let size = CtmSize { d_model: 16, d_input: 8, d_obs: 16, d_feat: 16, memory_length: 4, synapse_depth: 2 };
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let mut m = CtmKey::new(size, 3, 9);
        let bs: Vec<[u64; 4]> = (0..5).map(|_| board(&mut rng)).collect();
        let batched = m.codes(&bs);
        for (b, c) in bs.iter().zip(&batched) {
            assert_eq!(m.code(b), *c, "a board's code does not depend on the batch");
        }
        let p = std::env::temp_dir().join(format!("rckey_{}.bin", std::process::id()));
        m.save(&p).unwrap();
        let back = CtmKey::load(&p).unwrap();
        std::fs::remove_file(&p).ok();
        assert_eq!(back.codes(&bs), batched);
        assert_eq!(back.n_params(), m.n_params());
    }
}

//! The shared CTM core: ONE `modgrad-ctm` single-pool CTM (not the
//! 8-region RegionalBrain), trained with the batched typed path
//! (`ctm_forward_typed_batched_with_cache` + `ctm_backward_typed_batched`),
//! which is parity-tested against the per-sample typed backward, itself
//! finite-difference checked (modgrad-ctm `latent.rs`, `forward.rs` tests).
//!
//! Interface constraint inherited from that path: it is SINGLE-TOKEN (the
//! observation is one vector; attention over one token collapses to a
//! V-projection and the query path carries no gradient). So each task's
//! encoder maps its token sequence to ONE `d_obs` vector: a per-(position,
//! token) embedding summed over positions (= a linear map of the one-hot
//! flattened sequence). The core then thinks for K ticks over that fixed
//! input; its `output_proj` emits `d_feat` features at every tick and a
//! per-task linear head maps them to classes.
//!
//! Not trained by the batched backward (gradients are not produced there):
//! `start_activated`, `start_trace`, `decay_params_*`. They stay at their
//! (seeded) init and are counted as core parameters anyway.

use crate::model::Model;
use crate::nn::{self, AdamHyper, Head, Param};
use crate::{Example, TaskSpec};
use modgrad_ctm::config::{CtmConfig, ExitStrategy};
use modgrad_ctm::forward::{ctm_backward_typed_batched, ctm_forward_typed_batched, ctm_forward_typed_batched_with_cache};
use modgrad_ctm::synapse::UNetGradsTyped;
use modgrad_ctm::weights::{CtmGradientsTyped, CtmWeights, CtmWeightsTyped};
use modgrad_device::backend::tensor::{Cpu, Tensor};
use rand::SeedableRng;

/// Per-task encoder: obs = bias + Σ_p table[p, tok_p, :].
#[derive(Clone)]
pub struct FlatEncoder {
    pub table: Param, // [seq_len × vocab × d_obs]
    pub bias: Param,  // [d_obs]
    pub vocab: usize,
    pub seq_len: usize,
    pub d_obs: usize,
}

impl FlatEncoder {
    pub fn new(spec: &TaskSpec, d_obs: usize, rng: &mut impl rand::Rng) -> Self {
        let n = spec.seq_len * spec.vocab * d_obs;
        let bound = 1.0 / (spec.seq_len as f32).sqrt();
        let table = Param::new((0..n).map(|_| rng.random_range(-bound..bound)).collect(), true);
        Self { table, bias: Param::zeros(d_obs), vocab: spec.vocab, seq_len: spec.seq_len, d_obs }
    }
    pub fn forward(&self, batch: &[Example]) -> Vec<f32> {
        let d = self.d_obs;
        let mut obs = vec![0.0f32; batch.len() * d];
        for (b, ex) in batch.iter().enumerate() {
            let o = &mut obs[b * d..(b + 1) * d];
            o.copy_from_slice(&self.bias.w);
            for (p, &t) in ex.tokens.iter().enumerate() {
                let row = &self.table.w[(p * self.vocab + t as usize) * d..][..d];
                for j in 0..d { o[j] += row[j]; }
            }
        }
        obs
    }
    pub fn backward(&mut self, batch: &[Example], d_obs: &[f32]) {
        let d = self.d_obs;
        for (b, ex) in batch.iter().enumerate() {
            let g = &d_obs[b * d..(b + 1) * d];
            for j in 0..d { self.bias.g[j] += g[j]; }
            for (p, &t) in ex.tokens.iter().enumerate() {
                let row = &mut self.table.g[(p * self.vocab + t as usize) * d..][..d];
                for j in 0..d { row[j] += g[j]; }
            }
        }
    }
    pub fn n_params(&self) -> usize { self.table.len() + self.bias.len() }
}

#[derive(Clone, Copy, Debug)]
pub struct CtmSize { pub d_model: usize, pub d_input: usize, pub d_obs: usize, pub d_feat: usize, pub memory_length: usize, pub synapse_depth: usize }

impl CtmSize {
    pub fn preset(name: &str) -> Self {
        match name {
            "s" => Self { d_model: 128, d_input: 64, d_obs: 128, d_feat: 128, memory_length: 8, synapse_depth: 2 },
            "m" => Self { d_model: 256, d_input: 128, d_obs: 128, d_feat: 128, memory_length: 8, synapse_depth: 2 },
            "l" => Self { d_model: 512, d_input: 128, d_obs: 128, d_feat: 128, memory_length: 8, synapse_depth: 2 },
            _ => panic!("unknown CTM size {name}"),
        }
    }
    pub fn config(&self) -> CtmConfig {
        CtmConfig {
            iterations: 8,
            d_model: self.d_model,
            d_input: self.d_input,
            heads: 4,
            n_synch_out: self.d_model,
            n_synch_action: 32,
            synapse_depth: self.synapse_depth,
            memory_length: self.memory_length,
            deep_nlms: true,
            memory_hidden_dims: 4,
            out_dims: self.d_feat,
            n_random_pairing_self: 0,
            min_width: 16,
            exit_strategy: ExitStrategy::None,
            collect_trajectories: false,
            spatial: None,
            sync_norm: modgrad_ctm::SyncNorm::Linear,
            attn_sink: modgrad_ctm::AttnSink::LearnedKey,
        }
    }
}

struct TaskSlot { enc: FlatEncoder, head: Head }

pub struct CtmModel {
    pub size: CtmSize,
    /// Seed of the core's initialisation (the untrained buffers are rebuilt from it on load).
    pub seed: u64,
    pub w: CtmWeightsTyped<Cpu>,
    core_m: Vec<(Vec<f32>, Vec<f32>)>,
    tasks: Vec<TaskSlot>,
    hyper: AdamHyper,
    pub clip: f32,
}

/// (weight, grad) pairs of every core tensor the batched backward trains.
pub(crate) fn core_pairs<'a>(w: &'a mut CtmWeightsTyped<Cpu>, g: &'a CtmGradientsTyped<Cpu>, ug: &'a UNetGradsTyped<Cpu>)
    -> Vec<(&'a mut Tensor<Cpu>, &'a Tensor<Cpu>)> {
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
    for (t, gt) in s.skip_ln_gamma.iter_mut().zip(&ug.skip_d_gamma) { v.push((t, gt)); }
    for (t, gt) in s.skip_ln_beta.iter_mut().zip(&ug.skip_d_beta) { v.push((t, gt)); }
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

impl CtmModel {
    pub fn new(size: CtmSize, seed: u64) -> Self {
        let cw = CtmWeights::new_seeded(size.config(), size.d_obs, seed);
        let w = CtmWeightsTyped::<Cpu>::from_untyped(&cw).expect("typed weights");
        let mut m = Self { size, seed, w, core_m: Vec::new(), tasks: Vec::new(), hyper: AdamHyper::new(1e-3), clip: 1.0 };
        m.reset_optimizer();
        m
    }

    /// Turn the parameter-free state LayerNorm (`CtmWeightsTyped::state_ln`,
    /// T-sink in docs/design/grown-not-designed.md) on or off. Off by
    /// default; adds no parameters. Saved in the checkpoint header when on.
    pub fn set_state_ln(&mut self, on: bool) { self.w.state_ln = on; }

    fn tiled_state(&self, batch: usize) -> (Vec<f32>, Vec<f32>) {
        let a = self.w.start_activated.to_vec().unwrap();
        let t = self.w.start_trace.to_vec().unwrap();
        (a.repeat(batch), t.repeat(batch))
    }

    /// Forward `k_max` ticks and read the head at ticks `first..=k_max`
    /// (1-based): one flat `[batch × classes]` logits row per tick.
    fn tick_logits(&mut self, slot: usize, batch: &[Example], k_max: usize, first: usize) -> Vec<Vec<f32>> {
        assert!(first >= 1 && first <= k_max, "ticks are 1-based: {first}..={k_max}");
        let bsz = batch.len();
        let df = self.size.d_feat;
        self.w.config.iterations = k_max;
        let obs = self.tasks[slot].enc.forward(batch);
        let (mut act, mut tr) = self.tiled_state(bsz);
        let (preds, _) = ctm_forward_typed_batched(&self.w, &mut act, &mut tr, &obs, bsz).unwrap();
        let head = &self.tasks[slot].head;
        preds[first - 1..].iter().map(|feat| nn::linear_fwd(feat, &head.w.w, &head.b.w, bsz, df, head.dout)).collect()
    }

    /// Forward + loss + backward; leaves gradients in the returned buffers
    /// and the task adapters. Returns (loss, core grads).
    pub fn loss_and_grads(&mut self, slot: usize, batch: &[Example], k: usize)
        -> (f32, CtmGradientsTyped<Cpu>, UNetGradsTyped<Cpu>) {
        let bsz = batch.len();
        let df = self.size.d_feat;
        self.w.config.iterations = k;
        let obs = self.tasks[slot].enc.forward(batch);
        let (mut act, mut tr) = self.tiled_state(bsz);
        let (preds, cache) = ctm_forward_typed_batched_with_cache(&self.w, &mut act, &mut tr, &obs, bsz).unwrap();
        let feat = &preds[k - 1];
        let head = &mut self.tasks[slot].head;
        let logits = nn::linear_fwd(feat, &head.w.w, &head.b.w, bsz, df, head.dout);
        let targets: Vec<u32> = batch.iter().map(|e| e.target).collect();
        let (loss, dlog, _) = nn::softmax_ce(&logits, &targets, head.dout);
        let d_feat = nn::linear_bwd(&dlog, feat, &head.w.w, &mut head.w.g, &mut head.b.g, bsz, df, head.dout, true);
        let mut d_preds: Vec<Vec<f32>> = (0..k).map(|_| vec![0.0f32; bsz * df]).collect();
        d_preds[k - 1] = d_feat;
        let mut g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let mut ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        let mut d_obs = Tensor::<Cpu>::zeros(bsz * self.size.d_obs).unwrap();
        ctm_backward_typed_batched(&self.w, &cache, &d_preds, &mut g, &mut ug, &mut d_obs).unwrap();
        let d_obs_h = d_obs.to_vec().unwrap();
        self.tasks[slot].enc.backward(batch, &d_obs_h);
        (loss, g, ug)
    }
}

/// First line of a checkpoint file: everything but the weights.
const CKPT_FORMAT: &str = "ctm-model-v1";

impl CtmModel {
    /// The core input of a batch for task `slot` (`[batch x d_obs]`).
    pub fn encode(&self, slot: usize, batch: &[Example]) -> Vec<f32> { self.tasks[slot].enc.forward(batch) }

    /// Write a checkpoint: one JSON line (size, seed, task specs, `meta` from
    /// the caller) then every trained tensor as little-endian f32: the core
    /// tensors the batched backward trains, then each task's encoder table,
    /// bias, head weight, head bias. The untrained buffers (`start_*`, decay,
    /// sink key) are rebuilt from `seed` on load. Optimiser state is not saved.
    pub fn save(&mut self, path: &std::path::Path, meta: serde_json::Value) -> std::io::Result<()> {
        let s = self.size;
        let mut header = serde_json::json!({
            "format": CKPT_FORMAT, "seed": self.seed, "meta": meta,
            "size": { "d_model": s.d_model, "d_input": s.d_input, "d_obs": s.d_obs, "d_feat": s.d_feat,
                      "memory_length": s.memory_length, "synapse_depth": s.synapse_depth },
            "tasks": self.tasks.iter().map(|t| serde_json::json!({
                "vocab": t.enc.vocab, "seq_len": t.enc.seq_len, "n_classes": t.head.dout })).collect::<Vec<_>>(),
        });
        // Only written when on, so a flag-off checkpoint is byte-identical to the format before it.
        if self.w.state_ln { header["state_norm"] = serde_json::json!("ln"); }
        let mut out = format!("{header}\n").into_bytes();
        let g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        for (t, _) in core_pairs(&mut self.w, &g, &ug) {
            for x in t.buffer().as_slice() { out.extend_from_slice(&x.to_le_bytes()); }
        }
        for t in &self.tasks {
            for p in [&t.enc.table, &t.enc.bias, &t.head.w, &t.head.b] {
                for x in &p.w { out.extend_from_slice(&x.to_le_bytes()); }
            }
        }
        std::fs::write(path, out)
    }

    /// Read a checkpoint written by [`Self::save`]: the model and the caller's `meta`.
    pub fn load(path: &std::path::Path) -> std::io::Result<(Self, serde_json::Value)> {
        let bad = |m: String| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{}: {m}", path.display()));
        let bytes = std::fs::read(path)?;
        let nl = bytes.iter().position(|&b| b == b'\n').ok_or_else(|| bad("no header line".into()))?;
        let h: serde_json::Value = serde_json::from_slice(&bytes[..nl]).map_err(|e| bad(format!("header: {e}")))?;
        if h["format"] != CKPT_FORMAT { return Err(bad(format!("format {} is not {CKPT_FORMAT}", h["format"]))); }
        let num = |v: &serde_json::Value, k: &str| v[k].as_u64().ok_or_else(|| bad(format!("header field {k}")));
        let sz = &h["size"];
        let size = CtmSize {
            d_model: num(sz, "d_model")? as usize, d_input: num(sz, "d_input")? as usize, d_obs: num(sz, "d_obs")? as usize,
            d_feat: num(sz, "d_feat")? as usize, memory_length: num(sz, "memory_length")? as usize,
            synapse_depth: num(sz, "synapse_depth")? as usize,
        };
        let mut m = Self::new(size, num(&h, "seed")?);
        match h.get("state_norm").and_then(|v| v.as_str()) {
            None => {}
            Some("ln") => m.set_state_ln(true),
            Some(o) => return Err(bad(format!("unknown state_norm {o}"))),
        }
        for t in h["tasks"].as_array().ok_or_else(|| bad("tasks".into()))? {
            let spec = TaskSpec { name: String::new(), vocab: num(t, "vocab")? as usize, seq_len: num(t, "seq_len")? as usize, n_classes: num(t, "n_classes")? as usize };
            m.add_task(&spec, 0);
        }
        let mut vals = bytes[nl + 1..].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        let mut fill = |dst: &mut [f32]| -> std::io::Result<()> {
            for d in dst.iter_mut() { *d = vals.next().ok_or_else(|| bad("truncated weights".into()))?; }
            Ok(())
        };
        let g = CtmGradientsTyped::<Cpu>::zeros(&m.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&m.w.synapse).unwrap();
        for (t, _) in core_pairs(&mut m.w, &g, &ug) { fill(t.buffer_mut().as_mut_slice())?; }
        for t in &mut m.tasks {
            for p in [&mut t.enc.table, &mut t.enc.bias, &mut t.head.w, &mut t.head.b] { fill(&mut p.w)?; }
        }
        if vals.next().is_some() { return Err(bad("trailing bytes".into())); }
        Ok((m, h["meta"].clone()))
    }
}

impl Model for CtmModel {
    fn name(&self) -> String { format!("ctm-d{}", self.size.d_model) }

    fn add_task(&mut self, spec: &TaskSpec, seed: u64) -> usize {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let enc = FlatEncoder::new(spec, self.size.d_obs, &mut rng);
        let head = Head::new(self.size.d_feat, spec.n_classes, &mut rng);
        self.tasks.push(TaskSlot { enc, head });
        self.tasks.len() - 1
    }

    fn reset_task(&mut self, slot: usize, seed: u64) {
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let t = &mut self.tasks[slot];
        let spec = TaskSpec { name: String::new(), vocab: t.enc.vocab, seq_len: t.enc.seq_len, n_classes: t.head.dout };
        t.enc = FlatEncoder::new(&spec, self.size.d_obs, &mut rng);
        t.head = Head::new(self.size.d_feat, spec.n_classes, &mut rng);
    }

    fn reset_optimizer(&mut self) {
        let g = CtmGradientsTyped::<Cpu>::zeros(&self.w).unwrap();
        let ug = UNetGradsTyped::<Cpu>::zeros(&self.w.synapse).unwrap();
        self.core_m = core_pairs(&mut self.w, &g, &ug).iter()
            .map(|(t, _)| (vec![0.0; t.len()], vec![0.0; t.len()])).collect();
        for t in &mut self.tasks {
            for p in [&mut t.enc.table, &mut t.enc.bias, &mut t.head.w, &mut t.head.b] { p.reset_moments(); }
        }
        self.hyper.t = 0;
    }

    fn train_step(&mut self, slot: usize, batch: &[Example], k: usize, lr: f32) -> f32 {
        {
            let t = &mut self.tasks[slot];
            for p in [&mut t.enc.table, &mut t.enc.bias, &mut t.head.w, &mut t.head.b] { p.zero_grad(); }
        }
        let (loss, g, ug) = self.loss_and_grads(slot, batch, k);
        // Global-norm clip over core + this task's adapters.
        let mut sq = 0.0f64;
        let pairs = core_pairs(&mut self.w, &g, &ug);
        for (_, gt) in &pairs { sq += gt.buffer().as_slice().iter().map(|&x| (x as f64).powi(2)).sum::<f64>(); }
        drop(pairs);
        let t = &mut self.tasks[slot];
        for p in [&t.enc.table, &t.enc.bias, &t.head.w, &t.head.b] { sq += p.grad_sq(); }
        let norm = sq.sqrt() as f32;
        let scale = if norm > self.clip { self.clip / norm } else { 1.0 };
        self.hyper.t += 1;
        self.hyper.lr = lr;
        let h = self.hyper;
        for p in [&mut t.enc.table, &mut t.enc.bias, &mut t.head.w, &mut t.head.b] { p.adamw(&h, scale); }
        let pairs = core_pairs(&mut self.w, &g, &ug);
        for ((wt, gt), (m, v)) in pairs.into_iter().zip(self.core_m.iter_mut()) {
            let decay = false;
            nn::adamw_slice(wt.buffer_mut().as_mut_slice(), gt.buffer().as_slice(), m, v, &h, scale, decay);
        }
        loss
    }

    fn predict_all_ticks(&mut self, slot: usize, batch: &[Example], k_max: usize) -> Vec<Vec<u32>> {
        let head_dout = self.tasks[slot].head.dout;
        self.tick_logits(slot, batch, k_max, 1).iter()
            .map(|logits| logits.chunks(head_dout).map(nn::argmax).collect())
            .collect()
    }

    fn logits_at(&mut self, slot: usize, batch: &[Example], k: usize) -> Vec<Vec<f32>> {
        let dout = self.tasks[slot].head.dout;
        let mut rows = self.tick_logits(slot, batch, k, k);
        rows.pop().expect("k >= 1").chunks(dout).map(<[f32]>::to_vec).collect()
    }

    fn core_params(&self) -> usize { self.w.n_params() }
    fn task_params(&self, slot: usize) -> usize { self.tasks[slot].enc.n_params() + self.tasks[slot].head.n_params() }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn loss_only(m: &mut CtmModel, batch: &[Example], k: usize) -> f64 {
        let bsz = batch.len();
        m.w.config.iterations = k;
        let obs = m.tasks[0].enc.forward(batch);
        let (mut a, mut t) = m.tiled_state(bsz);
        let (preds, _) = ctm_forward_typed_batched(&m.w, &mut a, &mut t, &obs, bsz).unwrap();
        let h = &m.tasks[0].head;
        let logits = nn::linear_fwd(&preds[k - 1], &h.w.w, &h.b.w, bsz, m.size.d_feat, h.dout);
        let tg: Vec<u32> = batch.iter().map(|e| e.target).collect();
        nn::softmax_ce(&logits, &tg, h.dout).0 as f64
    }

    /// End-to-end FD check of the multi-task wiring: per-task encoder ->
    /// batched CTM core (random K readout) -> per-task head. Probes encoder,
    /// head and several core tensors (in f32, so a loose tolerance).
    #[test]
    fn ctm_model_backward_matches_finite_differences() { backward_matches_fd(false); }

    /// The same check with the state LayerNorm on (T-sink's arm).
    #[test]
    fn ctm_model_backward_matches_finite_differences_state_ln() { backward_matches_fd(true); }

    fn backward_matches_fd(state_ln: bool) {
        let size = CtmSize { d_model: 8, d_input: 8, d_obs: 6, d_feat: 5, memory_length: 3, synapse_depth: 2 };
        let mut m = CtmModel::new(size, 11);
        m.set_state_ln(state_ln);
        m.add_task(&TaskSpec { name: "t".into(), vocab: 4, seq_len: 3, n_classes: 3 }, 5);
        let batch = vec![
            Example { tokens: vec![0, 1, 2], target: 1, accept: vec![1], key: 0, tag: 0 },
            Example { tokens: vec![3, 3, 1], target: 2, accept: vec![2], key: 1, tag: 0 },
            Example { tokens: vec![2, 0, 0], target: 0, accept: vec![0], key: 2, tag: 0 },
        ];
        let k = 4;
        { let t = &mut m.tasks[0]; for p in [&mut t.enc.table, &mut t.enc.bias, &mut t.head.w, &mut t.head.b] { p.zero_grad(); } }
        let (_, g, ug) = m.loss_and_grads(0, &batch, k);
        let eps = 1e-2f32;
        let mut checked = 0;
        let mut bad = Vec::new();
        // Adapters.
        for which in 0..2 {
            for idx in [0usize, 7, 13, 14] {
                let (orig, an) = { let p = if which == 0 { &m.tasks[0].enc.table } else { &m.tasks[0].head.w }; (p.w[idx], p.g[idx] as f64) };
                let set = |m: &mut CtmModel, v: f32| { let p = if which == 0 { &mut m.tasks[0].enc.table } else { &mut m.tasks[0].head.w }; p.w[idx] = v; };
                set(&mut m, orig + eps); let lp = loss_only(&mut m, &batch, k);
                set(&mut m, orig - eps); let lm = loss_only(&mut m, &batch, k);
                set(&mut m, orig);
                let num = (lp - lm) / (2.0 * eps as f64);
                checked += 1;
                if (num - an).abs() > 2e-3 + 5e-2 * num.abs() { bad.push(format!("adapter{which}[{idx}] an {an:.5} fd {num:.5}")); }
            }
        }
        // Core tensors (every trained one, two probes each).
        let n_pairs = core_pairs(&mut m.w, &g, &ug).len();
        for pi in 0..n_pairs {
            for probe in 0..2usize {
                let (len, an) = {
                    let pairs = core_pairs(&mut m.w, &g, &ug);
                    let (wt, gt) = &pairs[pi];
                    let idx = (probe * 5 + pi) % wt.len();
                    (wt.len(), gt.buffer().as_slice()[idx] as f64)
                };
                let idx = (probe * 5 + pi) % len;
                let orig = { let mut p = core_pairs(&mut m.w, &g, &ug); p[pi].0.buffer_mut().as_mut_slice()[idx] };
                let mut set = |m: &mut CtmModel, v: f32| { let mut p = core_pairs(&mut m.w, &g, &ug); p[pi].0.buffer_mut().as_mut_slice()[idx] = v; };
                set(&mut m, orig + eps); let lp = loss_only(&mut m, &batch, k);
                set(&mut m, orig - eps); let lm = loss_only(&mut m, &batch, k);
                set(&mut m, orig);
                let num = (lp - lm) / (2.0 * eps as f64);
                checked += 1;
                if (num - an).abs() > 2e-3 + 5e-2 * num.abs() { bad.push(format!("core{pi}[{idx}] an {an:.5} fd {num:.5}")); }
            }
        }
        assert!(bad.is_empty(), "{checked} probes, mismatches:\n{}", bad.join("\n"));
    }

    /// A checkpoint reloads to a model with identical logits (core, encoder, head).
    #[test]
    fn checkpoint_round_trips() {
        let size = CtmSize { d_model: 8, d_input: 8, d_obs: 6, d_feat: 5, memory_length: 3, synapse_depth: 2 };
        let mut m = CtmModel::new(size, 11);
        m.add_task(&TaskSpec { name: "t".into(), vocab: 4, seq_len: 3, n_classes: 3 }, 5);
        let batch = vec![
            Example { tokens: vec![0, 1, 2], target: 1, accept: vec![1], key: 0, tag: 0 },
            Example { tokens: vec![3, 3, 1], target: 2, accept: vec![2], key: 1, tag: 0 },
        ];
        let plain = m.logits_at(0, &batch, 4);
        m.set_state_ln(true);
        assert_ne!(plain, m.logits_at(0, &batch, 4), "state_ln changes the forward");
        for _ in 0..3 { m.train_step(0, &batch, 4, 1e-2); }
        let path = std::env::temp_dir().join(format!("ctm_ckpt_test_{}.ckpt", std::process::id()));
        m.save(&path, serde_json::json!({ "step": 3 })).unwrap();
        let (mut r, meta) = CtmModel::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(meta["step"], 3);
        assert_eq!(m.logits_at(0, &batch, 4), r.logits_at(0, &batch, 4));
        assert_eq!(m.predict_all_ticks(0, &batch, 4), r.predict_all_ticks(0, &batch, 4));
    }
}

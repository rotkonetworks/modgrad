//! Latent distillation (ctm-lm.md §11): the frozen model with an episode in
//! context is the teacher; the same model plus a memory read over a learned
//! bank, without the episode, is the student. On the rows of a cue the
//! student matches the teacher's standardised hidden state at one layer
//! (JEPA-shaped: predict the representation) and its next-token
//! distribution (KL). Generated text is only ever an input here.
//!
//! Model-level code (`&GptModel` and token ids) so it runs on any Llama-family
//! model, including the tiny test model.

use modgrad_transformer::model::GptModel;
use modgrad_transformer::seq::{BlockSaved, Segment};

use crate::adapter::{AdapterGrads, MemoryAdapter};
use crate::keys::LayerStats;

/// What the student is scored on.
#[derive(Debug, Clone)]
pub struct DistillConfig {
    /// Statistics of the layer whose output is matched (`latent.layer`, must
    /// be above the read's layer). Matching is per-dimension standardised.
    pub latent: LayerStats,
    pub w_latent: f32,
    pub w_kl: f32,
}

/// The teacher's view of one cue.
#[derive(Debug, Clone)]
pub struct Target {
    pub cue_len: usize,
    /// Standardised hidden states at `latent.layer`, `[cue_len × d]`.
    pub z: Vec<f32>,
    /// Next-token log-probabilities, `[cue_len × vocab]`.
    pub logp: Vec<f32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LossParts { pub latent: f32, pub kl: f32 }

impl LossParts {
    pub fn total(&self) -> f32 { self.latent + self.kl }
}

fn log_softmax_rows(logits: &[f32], vocab: usize) -> Vec<f32> {
    let mut out = logits.to_vec();
    for row in out.chunks_mut(vocab) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = m + row.iter().map(|x| (x - m).exp()).sum::<f32>().ln();
        row.iter_mut().for_each(|x| *x -= lse);
    }
    out
}

fn standardise(stats: &LayerStats, rows: &[f32]) -> Vec<f32> {
    let d = stats.mu.len();
    let mut z = rows.to_vec();
    for r in z.chunks_mut(d) {
        for ((x, m), s) in r.iter_mut().zip(&stats.mu).zip(&stats.inv_sd) { *x = (*x - m) * s; }
    }
    z
}

/// The teacher: `context` then `cue`, the frozen model alone.
pub fn teacher(model: &GptModel, context: &[u32], cue: &[u32], latent: &LayerStats) -> Target {
    assert!(!cue.is_empty(), "empty cue");
    let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
    let toks: Vec<u32> = context.iter().chain(cue).copied().collect();
    let segs = [Segment { start: 0, len: toks.len() }];
    let at = context.len();
    let mut h = model.embed_seq(&toks);
    let mut z = Vec::new();
    for (li, blk) in model.blocks.iter().enumerate() {
        blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None);
        if li == latent.layer { z = standardise(latent, &h[at * d..]); }
    }
    let rows: Vec<usize> = (at..toks.len()).collect();
    let (logits, _) = model.logits_rows(&h, &rows);
    Target { cue_len: cue.len(), z, logp: log_softmax_rows(&logits, vocab) }
}

/// The teacher with a memory prefix instead of a text context (§13 dreams):
/// the frozen model reading `prefix` (per-layer K/V, e.g. a moment through
/// the K/V read) before `cue`. Same target shape as [`teacher`].
pub fn teacher_prefix(model: &GptModel, prefix: &[(usize, Vec<f32>, Vec<f32>)], cue: &[u32], latent: &LayerStats) -> Target {
    use modgrad_transformer::seq::MemPrefix;
    assert!(!cue.is_empty(), "empty cue");
    let vocab = model.config.vocab_size.get();
    let segs = [Segment { start: 0, len: cue.len() }];
    let mut h = model.embed_seq(cue);
    let mut z = Vec::new();
    for (li, blk) in model.blocks.iter().enumerate() {
        match prefix.iter().find(|p| p.0 == li).filter(|p| !p.1.is_empty()) {
            Some((_, k, v)) => {
                let kvd = blk.attn.head_dims().1 * blk.attn.head_dims().2;
                blk.forward_seq_prefix(&mut h, &segs, &model.rope, &model.lambdas, MemPrefix { keys: k, values: v, n: k.len() / kvd, bias: 0.0 }, None);
            }
            None => blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None),
        }
        if li == latent.layer { z = standardise(latent, &h); }
    }
    let rows: Vec<usize> = (0..cue.len()).collect();
    let (logits, _) = model.logits_rows(&h, &rows);
    Target { cue_len: cue.len(), z, logp: log_softmax_rows(&logits, vocab) }
}

/// The student's frozen part: `filler` then `cue` through blocks
/// `0..=layer` (the read comes after block `layer`). It doesn't depend on
/// the bank, so it can be computed once and reused across steps.
#[derive(Debug, Clone)]
pub struct StudentInput { pub layer: usize, pub h: Vec<f32>, pub start: usize, pub len: usize }

pub fn student_input(model: &GptModel, layer: usize, filler: &[u32], cue: &[u32]) -> StudentInput {
    assert!(!cue.is_empty(), "empty cue");
    let toks: Vec<u32> = filler.iter().chain(cue).copied().collect();
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = model.embed_seq(&toks);
    for blk in &model.blocks[..=layer] { blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None); }
    StudentInput { layer, h, start: filler.len(), len: toks.len() }
}

/// Student forward pass from `inp`, the read over `bank` added after block
/// `ad.layer`. Returns the loss and what backward needs.
struct Pass { parts: LossParts, h: Vec<f32>, saved: Vec<BlockSaved>, dlogits: Vec<f32>, dz: Vec<f32>, rows: Vec<usize>,
              pm: crate::adapter::PreparedMemory, rc: crate::adapter::ReadCache, segs: [Segment; 1] }

fn student_pass(model: &GptModel, ad: &MemoryAdapter, bank: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> Pass {
    let d = model.config.model_dim.get();
    let nb = model.blocks.len();
    let at_lat = cfg.latent.layer;
    assert!(ad.layer < at_lat && at_lat < nb, "latent layer {at_lat} must be above the read (after block {}) and exist", ad.layer);
    assert_eq!(inp.layer, ad.layer, "input computed for a different read layer");
    assert_eq!(inp.len - inp.start, target.cue_len, "cue doesn't match its target");
    assert_eq!(ad.d, d);
    let segs = [Segment { start: 0, len: inp.len }];
    let start = inp.start;
    let mut h = inp.h.clone();
    let pm = ad.prepare_rows(bank);
    let (delta, rc) = ad.forward(&h, &pm);
    for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); nb];
    let mut zs = Vec::new();
    for li in ad.layer + 1..nb {
        model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
        if li == at_lat { zs = standardise(&cfg.latent, &h[start * d..]); }
    }
    let (parts, dlogits, dz, rows) = loss_head(model, &h, &zs, start, inp.len, target, cfg);
    Pass { parts, h, saved, dlogits, dz, rows, pm, rc, segs }
}

/// §11's loss on the cue rows `start..len` of a student pass: standardised
/// latent MSE against `target.z` (`zs` = the student's standardised rows at
/// the latent layer) plus KL to the teacher's next-token distribution.
/// Returns the parts and the gradients w.r.t. the cue logits and the latent
/// rows, and the cue row indices.
pub(crate) fn loss_head(model: &GptModel, h: &[f32], zs: &[f32], start: usize, len: usize, target: &Target, cfg: &DistillConfig)
    -> (LossParts, Vec<f32>, Vec<f32>, Vec<usize>)
{
    let (d, vocab) = (model.config.model_dim.get(), model.config.vocab_size.get());
    let n_el = (target.cue_len * d) as f32;
    let mut latent = 0.0f32;
    let mut dz = vec![0.0f32; target.cue_len * d];
    for (i, (s, t)) in zs.iter().zip(&target.z).enumerate() {
        let e = s - t;
        latent += e * e;
        // d/dh of (z_s − z_t)²: z_s = (h − μ)·inv_sd.
        dz[i] = cfg.w_latent * 2.0 * e * cfg.latent.inv_sd[i % d] / n_el;
    }
    latent *= cfg.w_latent / n_el;
    let rows: Vec<usize> = (start..len).collect();
    let (logits, _) = model.logits_rows(h, &rows);
    let logq = log_softmax_rows(&logits, vocab);
    let mut kl = 0.0f32;
    let mut dlogits = vec![0.0f32; logits.len()];
    let nr = rows.len() as f32;
    for ((lp, lq), dl) in target.logp.chunks(vocab).zip(logq.chunks(vocab)).zip(dlogits.chunks_mut(vocab)) {
        for v in 0..vocab {
            let p = lp[v].exp();
            kl += p * (lp[v] - lq[v]);
            dl[v] = cfg.w_kl * (lq[v].exp() - p) / nr;
        }
    }
    kl *= cfg.w_kl / nr;
    (LossParts { latent, kl }, dlogits, dz, rows)
}

pub(crate) fn standardise_rows(stats: &LayerStats, rows: &[f32]) -> Vec<f32> { standardise(stats, rows) }

/// The student's loss on one cue (no gradients).
pub fn student_loss(model: &GptModel, ad: &MemoryAdapter, bank: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> LossParts {
    student_pass(model, ad, bank, inp, target, cfg).parts
}

/// The student's loss on one cue, the read's parameter gradients and the
/// gradient w.r.t. `bank` (`[n × d]`, rows in the read's normalised space).
pub fn student_grads(model: &GptModel, ad: &MemoryAdapter, bank: &[f32], inp: &StudentInput, target: &Target, cfg: &DistillConfig) -> (LossParts, AdapterGrads, Vec<f32>) {
    student_grads_jld(model, ad, bank, inp, target, cfg, None)
}

/// Like [`student_grads`], optionally projecting the standardised latent error
/// onto a [`modgrad_transformer::lens::JldBasis`] so sleep distillation focuses
/// capacity on output-sensitive directions.
pub fn student_grads_jld(
    model: &GptModel,
    ad: &MemoryAdapter,
    bank: &[f32],
    inp: &StudentInput,
    target: &Target,
    cfg: &DistillConfig,
    jld: Option<&modgrad_transformer::lens::JldBasis>,
) -> (LossParts, AdapterGrads, Vec<f32>) {
    let mut p = student_pass(model, ad, bank, inp, target, cfg);
    let d = model.config.model_dim.get();
    let start = inp.start;
    if let Some(basis) = jld {
        let mut h = inp.h.clone();
        let pm = ad.prepare_rows(bank);
        let (delta, _) = ad.forward(&h, &pm);
        for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
        let mut zs = Vec::new();
        for li in ad.layer + 1..model.blocks.len() {
            model.blocks[li].forward_seq(&mut h, &p.segs, &model.rope, &model.lambdas, None);
            if li == cfg.latent.layer { zs = standardise(&cfg.latent, &h[start * d..]); }
        }
        let k = basis.k;
        let denom = (target.cue_len * k) as f32;
        let scale = cfg.w_latent / denom;
        let mut latent = 0.0f32;
        let mut dz = vec![0.0f32; target.cue_len * d];
        for r in 0..target.cue_len {
            let sr = &zs[r * d..(r + 1) * d];
            let tr = &target.z[r * d..(r + 1) * d];
            let err: Vec<f32> = sr.iter().zip(tr).map(|(a, b)| a - b).collect();
            let proj = basis.project(&err);
            latent += proj.iter().map(|&v| v * v).sum::<f32>();
            let dzr = &mut dz[r * d..(r + 1) * d];
            for (m, &pm_val) in proj.iter().enumerate() {
                let brow = &basis.basis[m * d..(m + 1) * d];
                for j in 0..d {
                    dzr[j] += pm_val * brow[j];
                }
            }
            for j in 0..d {
                dzr[j] *= 2.0 * scale * cfg.latent.inv_sd[j];
            }
        }
        p.parts.latent = latent * scale;
        p.dz = dz;
    }
    let mut dh = vec![0.0f32; p.h.len()];
    model.backward_logits_rows(&p.h, &p.rows, &p.dlogits, &mut dh);
    for li in (ad.layer + 1..model.blocks.len()).rev() {
        if li == cfg.latent.layer {
            for (g, dzi) in dh[start * d..].iter_mut().zip(&p.dz) { *g += dzi; }
        }
        model.blocks[li].backward_seq_input(&mut dh, &p.saved[li], &p.segs, &model.rope, &model.lambdas);
    }
    let (g, dbank) = ad.backward_rows(&p.pm, &p.rc, &dh);
    (p.parts, g, dbank)
}

// ─── The student's own recall attempts (dreams) ─────────────

/// Logits of the last row of `toks` under the student (frozen model, read
/// over `bank` after block `ad.layer`). Full recompute: the same forward as
/// training, so what is sampled is exactly the policy being trained.
fn student_last_logits(model: &GptModel, ad: &MemoryAdapter, pm: &crate::adapter::PreparedMemory, toks: &[u32]) -> Vec<f32> {
    let segs = [Segment { start: 0, len: toks.len() }];
    let mut h = model.embed_seq(toks);
    for blk in &model.blocks[..=ad.layer] { blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None); }
    let (delta, _) = ad.forward(&h, pm);
    for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
    for blk in &model.blocks[ad.layer + 1..] { blk.forward_seq(&mut h, &segs, &model.rope, &model.lambdas, None); }
    model.logits_rows(&h, &[toks.len() - 1]).0
}

/// Sample up to `max_new` tokens after `filler ++ cue` from the student at
/// temperature `temp` (`temp == 0` is greedy). Stops before any token in
/// `stop`. Returns the sampled token ids.
pub fn student_sample(model: &GptModel, ad: &MemoryAdapter, bank: &[f32], filler: &[u32], cue: &[u32], max_new: usize,
                      stop: &[u32], temp: f32, rng: &mut modgrad_compute::neuron::SimpleRng) -> Vec<u32> {
    assert!(!cue.is_empty(), "empty cue");
    let pm = ad.prepare_rows(bank);
    let mut toks: Vec<u32> = filler.iter().chain(cue).copied().collect();
    let mut out = Vec::new();
    for _ in 0..max_new {
        let logits = student_last_logits(model, ad, &pm, &toks);
        let next = if temp <= 0.0 {
            (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap()
        } else {
            let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f64> = logits.iter().map(|&l| (((l - m) / temp) as f64).exp()).collect();
            let mut r = rng.next_f32() as f64 * p.iter().sum::<f64>();
            let mut k = p.len() - 1;
            for (i, &pi) in p.iter().enumerate() { if r < pi { k = i; break; } r -= pi; }
            k
        } as u32;
        if stop.contains(&next) { break; }
        out.push(next);
        toks.push(next);
    }
    out
}

/// Weighted next-token NLL of a completion under the student, and its
/// gradients into the read and the bank. `inp` is [`student_input`] of
/// `filler` and `cue ++ completion`; `completion` is the ids of its last
/// tokens. Every completion token carries `weight` (a MaxRL /
/// REINFORCE weight from `modgrad_training::rl_weights`), and the loss is
/// `−weight · Σ log π(token) / denom` (`denom` = the batch's loss-bearing
/// token count, the unified normalisation of arXiv 2610.40564 Eq. 2).
/// A zero weight returns zero gradients without a backward pass.
pub fn student_nll_grads(model: &GptModel, ad: &MemoryAdapter, bank: &[f32], inp: &StudentInput, completion: &[u32],
                         weight: f32, denom: f32) -> (f32, AdapterGrads, Vec<f32>) {
    let n = inp.len;
    let completion_len = completion.len();
    if weight == 0.0 {
        let z = |v: &[f32]| vec![0.0f32; v.len()];
        return (0.0, AdapterGrads { wq: z(&ad.wq), wk: z(&ad.wk), wv: z(&ad.wv), wo: z(&ad.wo), b: z(&ad.b) }, vec![0.0; bank.len()]);
    }
    assert!(completion_len >= 1 && completion_len < n - inp.start, "completion must follow a non-empty cue");
    assert_eq!(inp.layer, ad.layer, "input computed for a different read layer");
    assert!(denom > 0.0);
    let vocab = model.config.vocab_size.get();
    let segs = [Segment { start: 0, len: n }];
    let mut h = inp.h.clone();
    let pm = ad.prepare_rows(bank);
    let (delta, rc) = ad.forward(&h, &pm);
    for (x, dx) in h.iter_mut().zip(&delta) { *x += dx; }
    let nb = model.blocks.len();
    let mut saved: Vec<BlockSaved> = vec![BlockSaved::default(); nb];
    for li in ad.layer + 1..nb {
        model.blocks[li].forward_seq(&mut h, &segs, &model.rope, &model.lambdas, Some(&mut saved[li]));
    }
    // Row r predicts token r + 1: the completion tokens n−c..n are predicted by rows n−c−1..n−1.
    let rows: Vec<usize> = (n - completion_len - 1..n - 1).collect();
    let toks = completion;
    let (logits, _) = model.logits_rows(&h, &rows);
    let logq = log_softmax_rows(&logits, vocab);
    let mut loss = 0.0f32;
    let mut dlogits = vec![0.0f32; logits.len()];
    for ((lq, dl), &t) in logq.chunks(vocab).zip(dlogits.chunks_mut(vocab)).zip(toks) {
        loss -= weight * lq[t as usize] / denom;
        for v in 0..vocab { dl[v] = weight * (lq[v].exp() - (v == t as usize) as u8 as f32) / denom; }
    }
    let mut dh = vec![0.0f32; h.len()];
    model.backward_logits_rows(&h, &rows, &dlogits, &mut dh);
    for li in (ad.layer + 1..nb).rev() {
        model.blocks[li].backward_seq_input(&mut dh, &saved[li], &segs, &model.rope, &model.lambdas);
    }
    let (g, dbank) = ad.backward_rows(&pm, &rc, &dh);
    (loss, g, dbank)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter::InNorm;
    use modgrad_compute::neuron::SimpleRng;
    use modgrad_transformer::seq::tiny_llama_model;

    fn setup(w_latent: f32, w_kl: f32) -> (GptModel, MemoryAdapter, Vec<f32>, DistillConfig, Target) {
        let model = tiny_llama_model(9);
        let d = model.config.model_dim.get();
        let mut ad = MemoryAdapter::random(0, InNorm::Rms { gamma: vec![1.0; d], eps: 1e-6 }, 2, 4, 3);
        let mut rng = SimpleRng::new(17);
        ad.wo.iter_mut().for_each(|w| *w = rng.next_normal() * 0.3);
        let bank: Vec<f32> = (0..3 * d).map(|_| rng.next_normal()).collect();
        let latent = LayerStats { layer: 1, mu: (0..d).map(|_| rng.next_normal() * 0.1).collect(),
                                  inv_sd: (0..d).map(|_| 0.5 + rng.next_f32()).collect() };
        let cfg = DistillConfig { latent, w_latent, w_kl };
        let target = teacher(&model, &[3, 14, 15, 9, 2], &[6, 5, 35], &cfg.latent);
        (model, ad, bank, cfg, target)
    }

    fn check(w_latent: f32, w_kl: f32, filler: &[u32]) {
        let (model, ad, bank, cfg, target) = setup(w_latent, w_kl);
        let inp = student_input(&model, ad.layer, filler, &[6, 5, 35]);
        let (parts, g, dbank) = student_grads(&model, &ad, &bank, &inp, &target, &cfg);
        assert!(parts.total() > 0.0);
        let loss = |a: &MemoryAdapter, b: &[f32]| student_loss(&model, a, b, &inp, &target, &cfg).total() as f64;
        let eps = 3e-3f32;
        let close = |fd: f64, an: f32, what: &str| assert!((fd - an as f64).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4,
            "{what}: fd {fd} vs analytic {an} (w_latent {w_latent}, w_kl {w_kl}, filler {})", filler.len());
        for i in (0..bank.len()).step_by(5) {
            let (mut a, mut b) = (bank.clone(), bank.clone());
            a[i] += eps;
            b[i] -= eps;
            close((loss(&ad, &a) - loss(&ad, &b)) / (2.0 * eps as f64), dbank[i], &format!("bank[{i}]"));
        }
        // Read parameters: directional derivatives along random directions
        // (single small entries are below f32 finite-difference noise).
        let mut rng = SimpleRng::new(23);
        for (which, an) in [(0usize, &g.wq), (1, &g.wk), (2, &g.wv), (3, &g.wo), (4, &g.b)] {
            let dir: Vec<f32> = (0..an.len()).map(|_| rng.next_normal()).collect();
            let analytic: f32 = dir.iter().zip(an.iter()).map(|(a, b)| a * b).sum();
            let (mut a1, mut a2) = (ad.clone(), ad.clone());
            for i in 0..dir.len() { a1.params_mut()[which][i] += eps * dir[i]; a2.params_mut()[which][i] -= eps * dir[i]; }
            close((loss(&a1, &bank) - loss(&a2, &bank)) / (2.0 * eps as f64), analytic, &format!("param {which} (directional)"));
        }
    }

    /// Full chain: teacher target → latent + KL loss → blocks above the
    /// read → read → bank rows and read parameters, by finite differences.
    #[test]
    fn full_chain_matches_finite_differences() {
        check(1.0, 0.0, &[7, 8]);
        check(0.0, 1.0, &[7, 8]);
        check(1.0, 0.5, &[]);
        check(1.0, 0.5, &[7, 8, 21, 40]);
    }

    /// The prefix teacher over a context's true K/V equals the text teacher
    /// with that context (a cache).
    #[test]
    fn prefix_teacher_over_true_kv_is_the_text_teacher() {
        use crate::moments::{capture_tokens_kv, TurnKv};
        use modgrad_memory::episode::{EncoderId, Precision};
        let (model, _, _, cfg, _) = setup(1.0, 1.0);
        let (head, ctx, cue) = (vec![3u32], vec![14u32, 15, 9, 2], vec![6u32, 5, 35]);
        let enc = EncoderId { model: "tiny".into(), layer: 3, precision: Precision::F32, version: 1 };
        let kv = capture_tokens_kv(&model, enc, &head, &[ctx.clone()]);
        let a = teacher_prefix(&model, &TurnKv::prefix(&kv), &cue, &cfg.latent);
        let full: Vec<u32> = head.iter().chain(&ctx).copied().collect();
        let b = teacher(&model, &full, &cue, &cfg.latent);
        for (x, y) in a.z.iter().zip(&b.z).chain(a.logp.iter().zip(&b.logp)) { assert!((x - y).abs() < 1e-3, "{x} vs {y}"); }
    }

    /// With the episode as filler and an empty bank read, the student is the
    /// teacher: zero loss.
    #[test]
    fn student_with_the_episode_is_the_teacher() {
        let (model, mut ad, bank, cfg, target) = setup(1.0, 1.0);
        ad.wo.iter_mut().for_each(|w| *w = 0.0);
        let inp = student_input(&model, ad.layer, &[3, 14, 15, 9, 2], &[6, 5, 35]);
        let parts = student_loss(&model, &ad, &bank, &inp, &target, &cfg);
        assert!(parts.latent < 1e-8 && parts.kl.abs() < 1e-6, "{parts:?}");
    }

    /// Weighted completion NLL → blocks above the read → read → bank rows and
    /// read parameters, by finite differences (with filler, so the read
    /// sees rows outside the cue).
    #[test]
    fn student_nll_gradcheck() {
        let (model, ad, bank, _, _) = setup(1.0, 1.0);
        let (filler, cue, comp) = ([7u32, 8, 21], [6u32, 5, 35], [12u32, 3]);
        let full: Vec<u32> = cue.iter().chain(&comp).copied().collect();
        let inp = student_input(&model, ad.layer, &filler, &full);
        let (w, denom) = (2.5f32, 4.0f32);
        let (loss0, g, dbank) = student_nll_grads(&model, &ad, &bank, &inp, &comp, w, denom);
        assert!(loss0 > 0.0);
        let loss = |a: &MemoryAdapter, b: &[f32]| student_nll_grads(&model, a, b, &inp, &comp, w, denom).0 as f64;
        // 1e-2: the loss (≈ 12) comes back as f32, so smaller steps are
        // dominated by rounding (measured: 1e-2 agrees to 0.1%, 1e-3 scatters ±10%).
        let eps = 1e-2f32;
        let close = |fd: f64, an: f32, what: &str| assert!((fd - an as f64).abs() < 2e-2 * (fd.abs() + 1e-3) + 2e-4,
            "{what}: fd {fd} vs analytic {an}");
        for i in (0..bank.len()).step_by(5) {
            let (mut a, mut b) = (bank.clone(), bank.clone());
            a[i] += eps;
            b[i] -= eps;
            close((loss(&ad, &a) - loss(&ad, &b)) / (2.0 * eps as f64), dbank[i], &format!("bank[{i}]"));
        }
        let mut rng = SimpleRng::new(29);
        for (which, an) in [(0usize, &g.wq), (1, &g.wk), (2, &g.wv), (3, &g.wo), (4, &g.b)] {
            let dir: Vec<f32> = (0..an.len()).map(|_| rng.next_normal()).collect();
            let analytic: f32 = dir.iter().zip(an.iter()).map(|(a, b)| a * b).sum();
            let (mut a1, mut a2) = (ad.clone(), ad.clone());
            for i in 0..dir.len() { a1.params_mut()[which][i] += eps * dir[i]; a2.params_mut()[which][i] -= eps * dir[i]; }
            close((loss(&a1, &bank) - loss(&a2, &bank)) / (2.0 * eps as f64), analytic, &format!("param {which} (directional)"));
        }
    }

    /// The loss is linear in the weight; weight 0 gives exact zeros.
    #[test]
    fn student_nll_scales_with_weight_and_zero_is_free() {
        let (model, ad, bank, _, _) = setup(1.0, 1.0);
        let comp = [12u32, 3];
        let full: Vec<u32> = [6u32, 5, 35].iter().chain(&comp).copied().collect();
        let inp = student_input(&model, ad.layer, &[], &full);
        let (l1, _, d1) = student_nll_grads(&model, &ad, &bank, &inp, &comp, 1.0, 1.0);
        let (l3, _, d3) = student_nll_grads(&model, &ad, &bank, &inp, &comp, 3.0, 2.0);
        assert!((l3 - 1.5 * l1).abs() < 1e-5 * l1.abs().max(1.0), "{l3} vs 1.5 × {l1}");
        for (a, b) in d1.iter().zip(&d3) { assert!((b - 1.5 * a).abs() < 1e-5 + 1e-4 * a.abs()); }
        let (l0, g0, d0) = student_nll_grads(&model, &ad, &bank, &inp, &comp, 0.0, 1.0);
        assert_eq!(l0, 0.0);
        assert!(d0.iter().chain(&g0.wq).chain(&g0.wo).all(|&x| x == 0.0));
    }

    /// Greedy sampling follows the student's own argmax, and the NLL of a
    /// greedy completion is lower than that of a different completion.
    #[test]
    fn student_sample_greedy_is_argmax_and_seeded() {
        let (model, ad, bank, _, _) = setup(1.0, 1.0);
        let cue = [6u32, 5, 35];
        let mut rng = SimpleRng::new(1);
        let greedy = student_sample(&model, &ad, &bank, &[], &cue, 3, &[], 0.0, &mut rng);
        assert_eq!(greedy.len(), 3);
        let pm = ad.prepare_rows(&bank);
        let mut toks = cue.to_vec();
        for &t in &greedy {
            let l = student_last_logits(&model, &ad, &pm, &toks);
            let arg = (0..l.len()).max_by(|&a, &b| l[a].total_cmp(&l[b])).unwrap() as u32;
            assert_eq!(arg, t);
            toks.push(t);
        }
        let a = student_sample(&model, &ad, &bank, &[], &cue, 4, &[], 1.0, &mut SimpleRng::new(9));
        let b = student_sample(&model, &ad, &bank, &[], &cue, 4, &[], 1.0, &mut SimpleRng::new(9));
        assert_eq!(a, b, "same seed, same sample");
        let stop = [greedy[0]];
        assert!(student_sample(&model, &ad, &bank, &[], &cue, 3, &stop, 0.0, &mut rng).is_empty(), "stops before a stop token");
    }

    /// JLD-projected latent loss gradient matches central finite differences.
    #[test]
    fn jld_latent_loss_grad_matches_finite_diff() {
        use modgrad_transformer::lens::JldBasis;
        let (model, ad, bank, cfg, target) = setup(1.0, 0.5);
        let d = model.config.model_dim.get();
        let inp = student_input(&model, ad.layer, &[7, 8], &[6, 5, 35]);
        let k = 4.min(d);
        let mut basis_rows = vec![0.0f32; k * d];
        for i in 0..k {
            basis_rows[i * d + (i * 3) % d] = 1.0;
        }
        let jld = JldBasis {
            k,
            d,
            basis: basis_rows,
            eigenvalues: vec![1.0; k],
            trace: k as f32,
        };
        let (l0, _, dbank) = student_grads_jld(&model, &ad, &bank, &inp, &target, &cfg, Some(&jld));
        assert!(l0.total() > 0.0);
        let eps = 1e-2f32;
        for i in (0..bank.len()).step_by(4) {
            let (mut a, mut b) = (bank.clone(), bank.clone());
            a[i] += eps;
            b[i] -= eps;
            let la = student_grads_jld(&model, &ad, &a, &inp, &target, &cfg, Some(&jld)).0.total() as f64;
            let lb = student_grads_jld(&model, &ad, &b, &inp, &target, &cfg, Some(&jld)).0.total() as f64;
            let fd = (la - lb) / (2.0 * eps as f64);
            let an = dbank[i] as f64;
            assert!(
                (fd - an).abs() < 3e-2 * (fd.abs() + 1e-3) + 2e-4,
                "bank[{i}]: fd={fd} vs an={an}"
            );
        }
    }
}

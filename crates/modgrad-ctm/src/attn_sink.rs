//! Attention sink: one extra learned **key** per head whose **value is zero**.
//!
//! The CTM reads its input through attention whose query comes from the
//! action sync. With a single KV token (every flat region, every
//! one-observation-per-step sequence task) the softmax is over one element,
//! so its weight is exactly 1: the output does not depend on the query and
//! the whole query path (`q_proj`, action sync, its decay) gets **exactly
//! zero gradient**. A sink gives attention a second option, "attend to
//! nothing": the real token's weight becomes `σ(s_tok − s_sink)`, which is a
//! learned, query-dependent gate (CMM App. A.1; Xiao et al. 2023).
//!
//! The sink has no value parameter at all, so "value = 0" cannot be violated;
//! only its key (`[d_input]`, split across heads like K) is learned. It is
//! initialised to zero, so the sink logit starts at 0.
//!
//! These helpers are the one definition of the sink's softmax and its
//! backward; every attention implementation in the crate (host, typed,
//! batched single-token, train.rs cached) calls them.

use serde::{Deserialize, Serialize};
use wincode_derive::{SchemaRead, SchemaWrite};

/// Whether CTM input attention has a zero-value sink.
///
/// `Default` is [`AttnSink::Off`]: what a checkpoint without the field loads
/// as (the semantics it was trained with). New configs built in code select
/// [`AttnSink::LearnedKey`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize, SchemaRead, SchemaWrite)]
pub enum AttnSink {
    /// No sink (original CTM).
    #[default]
    Off,
    /// A learned key per head with a zero value.
    LearnedKey,
}

/// Sink logit for head `h`: `scale · ⟨q_h, k_sink_h⟩`.
#[inline]
pub(crate) fn sink_logit(sink_key: Option<&[f32]>, q_h: &[f32], h: usize, d_head: usize, scale: f32) -> Option<f32> {
    sink_key.map(|k| {
        let k_h = &k[h * d_head..(h + 1) * d_head];
        q_h.iter().zip(k_h).map(|(&a, &b)| a * b).sum::<f32>() * scale
    })
}

/// Softmax over `scores` plus one sink logit. Returns the weights of the
/// real tokens (they sum to `1 − w_sink`) and the sink's weight.
pub(crate) fn softmax_with_sink(scores: &[f32], sink: f32) -> (Vec<f32>, f32) {
    let max_s = scores.iter().fold(sink, |a, &b| a.max(b));
    let exp_s: Vec<f32> = scores.iter().map(|&s| (s - max_s).exp()).collect();
    let e_sink = (sink - max_s).exp();
    let sum = exp_s.iter().sum::<f32>() + e_sink;
    (exp_s.iter().map(|&e| e / sum).collect(), e_sink / sum)
}

/// Backward of the sink's share of one head's softmax.
///
/// With `dot_wd = Σ_t w_t · (dL/dw_t)` over the real tokens (the sink's
/// `dL/dw_sink` is 0 because its value is 0), the sink's score gradient is
/// `−w_sink · dot_wd`. It flows to the query (`+= g·k_sink_h`) and to the
/// sink key (`+= g·q_h`). The real tokens' score gradients keep the usual
/// `w_t (dL/dw_t − dot_wd)` form, so callers leave that code unchanged.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sink_backward(
    sink_key: &[f32], w_sink: f32, dot_wd: f32, scale: f32,
    q_h: &[f32], h: usize, d_head: usize,
    d_q_h: &mut [f32], d_sink_key: &mut [f32],
) {
    let g = -w_sink * dot_wd * scale;
    let k_h = &sink_key[h * d_head..(h + 1) * d_head];
    for j in 0..d_head {
        d_q_h[j] += g * k_h[j];
        d_sink_key[h * d_head + j] += g * q_h[j];
    }
}

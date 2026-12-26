//! Low-rank cross-pass gated loop controller for recurrent/looped transformers.

use crate::attn_res::rms_norm_vec;

#[inline]
fn matvec(w: &[f32], x: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        out[r] = row.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
    }
    out
}

/// Rank-`r` cross-pass loop controller:
/// `gate = down @ [rms_norm(cur); rms_norm(message)]`
/// `out  = (1 - tanh(forget @ gate)) * cur + tanh(gain @ gate) * message`
pub fn loop_control(
    cur: &[f32],
    message: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    rank: usize,
    eps: f32,
) -> Vec<f32> {
    let d = cur.len();
    let mut normed = Vec::with_capacity(2 * d);
    normed.extend_from_slice(&rms_norm_vec(cur, None, eps));
    normed.extend_from_slice(&rms_norm_vec(message, None, eps));
    let gate = matvec(down, &normed, rank, 2 * d);
    let g_proj = matvec(gain, &gate, d, rank);
    let f_proj = matvec(forget, &gate, d, rank);
    let mut out = vec![0.0f32; d];
    for i in 0..d {
        out[i] = (1.0 - f_proj[i].tanh()) * cur[i] + g_proj[i].tanh() * message[i];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_gates_pass_through_cur() {
        let cur = vec![1.0, -2.0, 3.0, 4.0];
        let msg = vec![9.0, 9.0, 9.0, 9.0];
        let down = vec![0.0; 2 * 8];
        let gain = vec![0.0; 4 * 2];
        let forget = vec![0.0; 4 * 2];
        let out = loop_control(&cur, &msg, &down, &gain, &forget, 2, 1e-6);
        assert_eq!(out, cur);
    }
}

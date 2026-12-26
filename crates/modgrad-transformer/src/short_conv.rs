//! Single-token causal depthwise short convolution with residual scaling.

/// Apply a single-token causal depthwise short convolution with residual scaling:
/// - `static_w`: `[k_conv, channels]` laid out lag `0..k_conv` (newest lag = `k_conv - 1`).
/// - `dyn_taps`: optional `[n_heads, k_conv]` per-head dynamic taps (`lag = 0` = newest input).
/// - `history`: ring of previous `k_conv - 1` vectors (oldest first), updated in place.
pub fn causal_short_conv_step(
    cur: &[f32],
    static_w: &[f32],
    dyn_taps: Option<&[f32]>,
    history: &mut Vec<Vec<f32>>,
    k_conv: usize,
) -> Vec<f32> {
    let ch = cur.len();
    let need_past = k_conv.saturating_sub(1);
    while history.len() < need_past {
        history.insert(0, vec![0.0f32; ch]);
    }
    let mut out = vec![0.0f32; ch];
    for tap in 0..k_conv {
        let src = if tap == need_past { cur } else { history[tap].as_slice() };
        let w_row = &static_w[tap * ch..(tap + 1) * ch];
        for c in 0..ch {
            out[c] += src[c] * w_row[c];
        }
    }
    if let Some(dt) = dyn_taps {
        let n_heads = (dt.len() / k_conv).max(1);
        let head_ch = ch / n_heads;
        for lag in 0..k_conv {
            let src = if lag == 0 { cur } else { history[need_past - lag].as_slice() };
            for h in 0..n_heads {
                let w = dt[h * k_conv + lag];
                for j in 0..head_ch {
                    let c = h * head_ch + j;
                    out[c] += src[c] * w;
                }
            }
        }
    }
    let scale = 1.0 / (((if dyn_taps.is_some() { 2 } else { 1 }) * k_conv + 1) as f32).sqrt();
    let res: Vec<f32> = cur.iter().zip(out.iter()).map(|(a, b)| (a + b) * scale).collect();
    if need_past > 0 {
        history.remove(0);
        history.push(cur.to_vec());
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_conv_matches_manual_and_shifts_history() {
        let ch = 4usize;
        let k = 3usize;
        let sw = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.0, 1.0, 1.0];
        let mut hist = Vec::new();
        let y0 = causal_short_conv_step(&[1.0, 2.0, 3.0, 4.0], &sw, None, &mut hist, k);
        let scale = 1.0 / ((k + 1) as f32).sqrt();
        for c in 0..ch {
            let want = ((c + 1) as f32 * 2.0) * scale;
            assert!((y0[c] - want).abs() < 1e-5);
        }
        assert_eq!(hist.len(), k - 1);
        assert_eq!(hist[k - 2], vec![1.0, 2.0, 3.0, 4.0]);
    }
}

//! Parity of `modgrad_transformer::dense_xattn` against Queen HCE-4's
//! `DenseXAttnInfer` (`models/vllm/flamingo.py`), all 16 bridge blocks
//! (queen-q0 step 2).
//!
//! The fixture is produced by `crates/modgrad-mouth/tests/fixtures/dense_xattn_parity.py`
//! (the release's block run unmodified from a copy in an isolated scratch dir,
//! f32 CPU) and lives outside git. Paths:
//! * `QUEEN_XATTN`        bridge weights, default
//!   `~/rotko/queen-work/hf/queen_hce-4/xattn.safetensors`;
//! * `QUEEN_Q0_FIXTURE_DIR`  default `<workspace>/data/queen_q0`.
//!
//! Skips (passes with a message) when either is absent. `#[ignore]`d because it
//! needs `--release`:
//! `cargo test --release -p modgrad-transformer --test dense_xattn_parity -- --ignored --nocapture`.
//!
//! Metric, defined before measuring: per block, over all 8 positions × 12 rows,
//! `rel(a, ref) = max|a - ref| / max|ref|` for
//! * `out`          the block output (residual included),
//! * `attn_branch`  `W_O · attention` before the gate,
//! * `ffn_branch`   `fc2(relu(fc1(LN(y)))²)` before the gate,
//! * `delta`        `out - y` (informational: limited by f32 rounding of `out`).
//!
//! Pass: `out`, `attn_branch`, `ffn_branch` each `<= 1e-4` on every block.

use std::path::PathBuf;

use modgrad_transformer::dense_xattn::{DenseXAttnConfig, DenseXAttnStack};
use safetensors::SafeTensors;

const N_BLOCKS: usize = 16;
const N_SQ: usize = 64;
const ENC: usize = 1024;
const DEC: usize = 2048;
const TOL: f64 = 1e-4;

fn xattn_path() -> PathBuf {
    std::env::var_os("QUEEN_XATTN").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("rotko/queen-work/hf/queen_hce-4/xattn.safetensors")
    })
}

fn fixture_path() -> PathBuf {
    std::env::var_os("QUEEN_Q0_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/queen_q0"))
        .join("dense_xattn_fixture.safetensors")
}

fn f32s(st: &SafeTensors, name: &str, shape: &[usize]) -> Vec<f32> {
    let t = st.tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(t.dtype(), safetensors::Dtype::F32, "{name} dtype");
    assert_eq!(t.shape(), shape, "{name} shape");
    t.data().chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

fn rel(a: &[f32], r: &[f32]) -> (f64, f64) {
    let (mut d, mut m) = (0.0f64, 0.0f64);
    for (x, y) in a.iter().zip(r) {
        d = d.max((*x as f64 - *y as f64).abs());
        m = m.max((*y as f64).abs());
    }
    (d / m.max(1e-30), d)
}

/// Queen's bridge shape: 2048-wide decoder, 1024-wide encoder, 16 heads × 128,
/// full MHA (16 kv heads), FFN 4096, LayerNorm eps 1e-5.
fn cfg() -> DenseXAttnConfig {
    let c = DenseXAttnConfig::new(DEC, ENC, 16, 16);
    assert_eq!((c.head_dim, c.ffn_hidden, c.ln_eps), (128, 4096, 1e-5));
    c
}

#[test]
fn loader_rejects_wrong_block_count() {
    let p = xattn_path();
    if !p.exists() {
        eprintln!("SKIP: {} not found", p.display());
        return;
    }
    let e = DenseXAttnStack::load_safetensors(&p, cfg(), 15).err().expect("15 blocks must be rejected");
    assert!(e.contains("224 tensors"), "{e}");
}

#[test]
#[ignore = "needs --release; see module docs"]
fn queen_bridge_blocks_match_reference() {
    let (wp, fp) = (xattn_path(), fixture_path());
    if !wp.exists() || !fp.exists() {
        eprintln!("SKIP: need {} and {} (run tests/fixtures/dense_xattn_parity.py in modgrad-mouth)", wp.display(), fp.display());
        return;
    }
    let t0 = std::time::Instant::now();
    let stack = DenseXAttnStack::load_safetensors(&wp, cfg(), N_BLOCKS).expect("load bridge");
    let file = std::fs::File::open(&fp).unwrap();
    let mmap = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    let st = SafeTensors::deserialize(&mmap).unwrap();

    let r = st.tensor("positions").unwrap().shape()[0];
    let rows_total = st.tensor("y").unwrap().shape()[0];
    assert_eq!(rows_total % r, 0);
    let t = rows_total / r;
    let y = f32s(&st, "y", &[rows_total, DEC]);
    let states = f32s(&st, "states", &[r, N_BLOCKS, N_SQ, ENC]);
    let aa = f32s(&st, "alpha_attn", &[N_BLOCKS]);
    let af = f32s(&st, "alpha_ffn", &[N_BLOCKS]);
    let out_ref = f32s(&st, "out", &[N_BLOCKS, rows_total, DEC]);
    let attn_ref = f32s(&st, "attn_branch", &[N_BLOCKS, rows_total, DEC]);
    let ffn_ref = f32s(&st, "ffn_branch", &[N_BLOCKS, rows_total, DEC]);
    eprintln!("loaded in {:.1}s; {r} positions x {t} rows", t0.elapsed().as_secs_f64());

    let blk = rows_total * DEC;
    let mut worst = 0.0f64;
    eprintln!("block  tanh(aa)  tanh(af)   rel_out   rel_attn   rel_ffn   rel_delta  max|d_out|");
    for (i, b) in stack.blocks.iter().enumerate() {
        assert_eq!(b.alpha_attn, aa[i]);
        assert_eq!(b.alpha_ffn, af[i]);
        let mut out = y.clone();
        let mut attn = vec![0.0f32; blk];
        let mut ffn = vec![0.0f32; blk];
        for p in 0..r {
            let s0 = (p * N_BLOCKS + i) * N_SQ * ENC;
            let kv = b.encode_kv(&states[s0..s0 + N_SQ * ENC], N_SQ);
            let rr = p * t * DEC..(p + 1) * t * DEC;
            let br = b.forward_with_branches(&mut out[rr.clone()], t, &kv);
            attn[rr.clone()].copy_from_slice(&br.attn);
            ffn[rr].copy_from_slice(&br.ffn);
        }
        let o = &out_ref[i * blk..(i + 1) * blk];
        let (ro, ao) = rel(&out, o);
        let (ra, _) = rel(&attn, &attn_ref[i * blk..(i + 1) * blk]);
        let (rf, _) = rel(&ffn, &ffn_ref[i * blk..(i + 1) * blk]);
        let d_rust: Vec<f32> = out.iter().zip(&y).map(|(a, b)| a - b).collect();
        let d_ref: Vec<f32> = o.iter().zip(&y).map(|(a, b)| a - b).collect();
        let (rd, _) = rel(&d_rust, &d_ref);
        eprintln!(
            "{i:5}  {:+.4}   {:+.4}   {ro:.2e}  {ra:.2e}  {rf:.2e}  {rd:.2e}   {ao:.2e}",
            b.alpha_attn.tanh(),
            b.alpha_ffn.tanh()
        );
        worst = worst.max(ro).max(ra).max(rf);
        assert!(ro <= TOL && ra <= TOL && rf <= TOL, "block {i}: out {ro:.2e} attn {ra:.2e} ffn {rf:.2e} > {TOL:e}");
    }
    eprintln!("worst rel (out/attn/ffn) {worst:.2e} <= {TOL:e}; {:.1}s total", t0.elapsed().as_secs_f64());
}

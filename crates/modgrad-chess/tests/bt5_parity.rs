//! Parity of `modgrad_chess::bt5` and `encode::lc0_planes*` against the Queen
//! HCE-4 reference (queen-q0 step 1).
//!
//! The fixture is produced by `tests/fixtures/bt5_parity.py` (reference code run
//! from copies in an isolated scratch dir) and is ~0.9 GB, so it lives outside
//! git. Paths:
//! * `BT5_LC0_DIR`      release `lc0/` folder (config.json + model.safetensors),
//!   default `~/rotko/queen-work/hf/queen_hce-4/lc0`;
//! * `BT5_FIXTURE_DIR`  default `<workspace>/data/queen_q0`.
//!
//! Tests skip (pass with a message) when the files are absent. The forward tests
//! are `#[ignore]`d because they need `--release`:
//! `cargo test --release -p modgrad-chess --test bt5_parity -- --ignored --nocapture`.
//!
//! Error metric, defined before measuring: for each position and each state
//! (embedding output, layers 1..15), `rel = max|rust - ref| / max|ref|` over the
//! `[64, 1024]` block; the pass rule is `max over positions of rel <= 1e-3`.
//! Elementwise `|a - b| / |b|` is not used because LayerNorm outputs have
//! entries near zero. Max absolute error is reported alongside.

use std::path::PathBuf;
use std::time::Instant;

use modgrad_chess::bt5::Bt5Encoder;
use modgrad_chess::encode::{LC0_PLANES_LEN, lc0_planes_fen, lc0_planes_plies};
use safetensors::SafeTensors;

fn lc0_dir() -> PathBuf {
    std::env::var_os("BT5_LC0_DIR").map(PathBuf::from).unwrap_or_else(|| {
        PathBuf::from(std::env::var("HOME").unwrap_or_default()).join("rotko/queen-work/hf/queen_hce-4/lc0")
    })
}

fn fixture_dir() -> PathBuf {
    std::env::var_os("BT5_FIXTURE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../data/queen_q0"))
}

#[derive(serde::Deserialize)]
struct Pos {
    tag: String,
    fen: String,
    history: Vec<String>,
    root_fen: String,
    plies: Vec<String>,
}

struct Fixture {
    positions: Vec<Pos>,
    mmap: memmap2::Mmap,
}

impl Fixture {
    fn load() -> Option<Self> {
        let d = fixture_dir();
        let (j, s) = (d.join("bt5_positions.json"), d.join("bt5_fixture.safetensors"));
        if !j.exists() || !s.exists() {
            eprintln!("SKIP: fixture not found in {} (run tests/fixtures/bt5_parity.py)", d.display());
            return None;
        }
        let positions = serde_json::from_str(&std::fs::read_to_string(j).unwrap()).unwrap();
        let f = std::fs::File::open(s).unwrap();
        let mmap = unsafe { memmap2::Mmap::map(&f) }.unwrap();
        Some(Self { positions, mmap })
    }

    fn tensor(&self, name: &str) -> (Vec<usize>, Vec<f32>) {
        let st = SafeTensors::deserialize(&self.mmap).unwrap();
        let t = st.tensor(name).unwrap();
        let v = t.data().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        (t.shape().to_vec(), v)
    }
}

fn load_encoder() -> Option<Bt5Encoder> {
    let d = lc0_dir();
    if !d.join("model.safetensors").exists() {
        eprintln!("SKIP: weights not found in {}", d.display());
        return None;
    }
    Some(Bt5Encoder::load_dir(&d).expect("load BT5"))
}

/// Our 112-plane builder vs `lc0_planes.encode_fen_batch` (FEN + prior FENs, the
/// form Queen's runner uses) and `hf_model._encode_classical_112_planes`
/// (root FEN + UCI plies): exact equality.
#[test]
fn lc0_planes_match_reference() {
    let Some(fx) = Fixture::load() else { return };
    let (shape, planes) = fx.tensor("planes");
    let (_, planes_plies) = fx.tensor("planes_plies");
    assert_eq!(shape, vec![fx.positions.len(), 112, 64]);
    let (mut reps, mut synth_ep, mut black) = (0, 0, 0);
    for (i, p) in fx.positions.iter().enumerate() {
        let hist: Vec<&str> = p.history.iter().map(|s| s.as_str()).collect();
        let ours = lc0_planes_fen(&p.fen, &hist).unwrap();
        let reference = &planes[i * LC0_PLANES_LEN..(i + 1) * LC0_PLANES_LEN];
        for (j, (a, b)) in ours.iter().zip(reference).enumerate() {
            assert_eq!(a, b, "pos {i} ({}) plane {} sq {}: ours {a} ref {b}\n fen {}", p.tag, j / 64, j % 64, p.fen);
        }
        let plies: Vec<&str> = p.plies.iter().map(|s| s.as_str()).collect();
        let ours_p = lc0_planes_plies(&p.root_fen, &plies).unwrap();
        assert_eq!(&ours_p[..], &planes_plies[i * LC0_PLANES_LEN..(i + 1) * LC0_PLANES_LEN], "plies form, pos {i}");
        if (0..8).any(|s| ours[(s * 13 + 12) * 64] == 1.0) {
            reps += 1;
        }
        // A synthetic slot with en-passant un-push: history shorter than 7 and
        // the oldest FEN carries an ep square.
        let oldest = p.history.first().unwrap_or(&p.fen);
        if p.history.len() < 7 && oldest.split(' ').nth(3) != Some("-") {
            synth_ep += 1;
        }
        if ours[108 * 64] == 1.0 {
            black += 1;
        }
    }
    eprintln!(
        "planes: {} positions exact; {} with a repetition plane, {} with ep synthesis, {} black to move",
        fx.positions.len(), reps, synth_ep, black
    );
}

/// Every hidden state (embedding + 15 layers) vs the reference forward.
#[test]
#[ignore = "needs --release and the 1 GB weights + 0.9 GB fixture"]
fn bt5_states_match_reference() {
    let Some(fx) = Fixture::load() else { return };
    let Some(enc) = load_encoder() else { return };
    let (_, planes) = fx.tensor("planes");
    let (shape, want) = fx.tensor("states");
    let n = fx.positions.len();
    let ns = enc.cfg.num_states();
    assert_eq!(shape, vec![n, ns, 64, enc.cfg.hidden]);
    let per = 64 * enc.cfg.hidden;
    let mut max_rel = vec![0.0f64; ns];
    let mut max_abs = vec![0.0f64; ns];
    let mut worst_pos = vec![0usize; ns];
    let bs = 25;
    let t0 = Instant::now();
    for start in (0..n).step_by(bs) {
        let b = bs.min(n - start);
        let got = enc.forward_states(&planes[start * LC0_PLANES_LEN..(start + b) * LC0_PLANES_LEN], b);
        for i in 0..b {
            for s in 0..ns {
                let off = ((start + i) * ns + s) * per;
                let goff = (i * ns + s) * per;
                let (g, w) = (&got[goff..goff + per], &want[off..off + per]);
                let mut da = 0.0f64;
                let mut wm = 0.0f64;
                for (a, r) in g.iter().zip(w) {
                    da = da.max((*a as f64 - *r as f64).abs());
                    wm = wm.max((*r as f64).abs());
                }
                let rel = da / wm;
                if rel > max_rel[s] {
                    max_rel[s] = rel;
                    worst_pos[s] = start + i;
                }
                max_abs[s] = max_abs[s].max(da);
            }
        }
    }
    eprintln!("forward of {n} positions: {:.1}s", t0.elapsed().as_secs_f64());
    eprintln!("state      max_rel(inf-norm)   max_abs     worst_pos");
    for s in 0..ns {
        let name = if s == 0 { "embedding".to_string() } else { format!("layer {s:2}") };
        eprintln!("{name:10} {:>12.3e}   {:>12.3e}   {} ({})", max_rel[s], max_abs[s], worst_pos[s], fx.positions[worst_pos[s]].tag);
    }
    for s in 0..ns {
        assert!(max_rel[s] <= 1e-3, "state {s}: max rel {:.3e} > 1e-3", max_rel[s]);
    }
}

/// CPU throughput of a full forward (all 15 layers), single and batched.
/// Thread count from `RAYON_NUM_THREADS`.
#[test]
#[ignore = "benchmark; needs --release and the weights"]
fn bt5_speed() {
    let Some(enc) = load_encoder() else { return };
    let pos = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
    ];
    let one = lc0_planes_fen(pos[1], &[]).unwrap();
    let _ = enc.forward_last(&one, 1); // warm-up
    let reps = 5;
    let t = Instant::now();
    for _ in 0..reps {
        std::hint::black_box(enc.forward_last(&one, 1));
    }
    let single = reps as f64 / t.elapsed().as_secs_f64();
    eprintln!("threads={} single: {:.2} positions/s", rayon::current_num_threads(), single);
    for &b in &[8usize, 32] {
        let planes: Vec<f32> = (0..b).flat_map(|i| lc0_planes_fen(pos[i % 2], &[]).unwrap()).collect();
        let t = Instant::now();
        std::hint::black_box(enc.forward_last(&planes, b));
        eprintln!("threads={} batch {b}: {:.2} positions/s", rayon::current_num_threads(), b as f64 / t.elapsed().as_secs_f64());
    }
}

//! In-browser maze solver: a trained [`ConvCtm`] (the CTM block run at every
//! pixel, shared weights, a per-pixel on-path / off-path readout), as trained
//! by `modgrad-ctm/examples/maze_spatial.rs`.
//!
//! One call = one forward on one maze for a given tick budget. Per tick it
//! returns every pixel's p(on-path), the route walked on that tick's mask
//! (from the start, reading only the model's probabilities, never the walls),
//! whether that route solves the maze under the maze rules, the mean binary
//! entropy, and the most-certain tick (lowest mean entropy, first on ties) —
//! where `maze_spatial` reads its prediction. The forward is causal in ticks,
//! so a budget `T` gives exactly the first `T` ticks of any longer run.
//!
//! The image is `modgrad_ctm::maze::Maze::image(false)`; `walk` and `entropy`
//! are ports of the example's. As with the attention model, the sync pairs
//! come from the init RNG, so the model is rebuilt with the experiment's seed
//! derivation (`SimpleRng::new(0x5BA7 ^ seed · 0x9E3779B97F4A7C15)`, example
//! `build()`) before the tensors are loaded; the parity test catches a
//! mismatch.

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{ConvCtm, ConvCtmConfig, CtmCoreConfig, ParamStore};
use modgrad_ctm::maze::{verify, Maze, DX, DY, WAIT};
use serde::{Deserialize, Serialize};

use crate::attn_maze::{read_bin, write_bin};

/// The experiment's init-RNG seed derivation (`maze_spatial.rs` `build`).
pub fn init_rng_seed(seed: u64) -> u64 {
    0x5BA7 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Fields of the experiment's `Cfg` the model needs.
#[derive(Deserialize)]
struct CkptCfg {
    name: String,
    backbone: Vec<usize>,
    z_conv: usize,
    d: usize,
    m_s: usize,
    nlm_hidden: usize,
    n_sync: usize,
    ticks_min: usize,
    ticks_max: usize,
}

#[derive(Deserialize)]
struct Ckpt {
    cfg: CkptCfg,
    seed: u64,
    params: Vec<(String, Vec<f32>)>,
}

#[derive(Serialize, Deserialize)]
struct BinHeader {
    cfg: ConvCtmConfig,
    /// Experiment config name (e.g. `pS1_spatial_11`), for provenance.
    name: String,
    /// Training seed; the init RNG is [`init_rng_seed`] of it.
    seed: u64,
    /// Tick range used in training (`[ticks_min, ticks_max]`).
    train_ticks: (usize, usize),
    tensors: Vec<(String, usize)>,
}

const MAGIC: &[u8; 4] = b"MGC1";

pub struct ConvMaze {
    pub model: ConvCtm,
    pub store: ParamStore,
    pub name: String,
    pub train_ticks: (usize, usize),
}

fn ckpt_cfg(c: &CkptCfg) -> ConvCtmConfig {
    let last = *c.backbone.last().expect("backbone");
    ConvCtmConfig { c_tick: 0,
        c_in: 3, backbone: c.backbone.clone(), z_conv: c.z_conv,
        core: CtmCoreConfig { d_in: last + c.z_conv, d: c.d, m_s: c.m_s, nlm_hidden: c.nlm_hidden, n_sync: c.n_sync, out_dims: 2, syn_depth: 1 },
    }
}

impl ConvMaze {
    fn build(cfg: ConvCtmConfig, name: String, seed: u64, train_ticks: (usize, usize), named: &[(String, Vec<f32>)]) -> Result<Self, String> {
        if cfg.c_in != 3 || cfg.core.out_dims != 2 {
            return Err(format!("conv maze: expected c_in 3 / out_dims 2, got {} / {}", cfg.c_in, cfg.core.out_dims));
        }
        let mut rng = SimpleRng::new(init_rng_seed(seed));
        let mut store = ParamStore::new();
        let model = ConvCtm::build(cfg, &mut store, &mut rng);
        store.load_named(named)?;
        Ok(ConvMaze { model, store, name, train_ticks })
    }

    pub fn from_ckpt_json(json: &str) -> Result<Self, String> {
        let ck: Ckpt = serde_json::from_str(json).map_err(|e| format!("conv ckpt json: {e}"))?;
        Self::build(ckpt_cfg(&ck.cfg), ck.cfg.name.clone(), ck.seed, (ck.cfg.ticks_min, ck.cfg.ticks_max), &ck.params)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let (hj, named) = read_bin(MAGIC, b)?;
        let h: BinHeader = serde_json::from_slice(hj).map_err(|e| format!("conv weights header: {e}"))?;
        Self::build(h.cfg, h.name, h.seed, h.train_ticks, &named)
    }
}

/// Checkpoint JSON → the binary container (magic `MGC1`), bit-identical weights.
pub fn pack_conv_ckpt(json: &str) -> Result<Vec<u8>, String> {
    let ck: Ckpt = serde_json::from_str(json).map_err(|e| format!("conv ckpt json: {e}"))?;
    let h = BinHeader {
        cfg: ckpt_cfg(&ck.cfg), name: ck.cfg.name.clone(), seed: ck.seed,
        train_ticks: (ck.cfg.ticks_min, ck.cfg.ticks_max),
        tensors: ck.params.iter().map(|(n, v)| (n.clone(), v.len())).collect(),
    };
    let hj = serde_json::to_vec(&h).map_err(|e| e.to_string())?;
    Ok(write_bin(MAGIC, &hj, &ck.params))
}

/// `maze_spatial::walk`: from the start, repeatedly move to the unvisited
/// neighbouring cell whose gap and cell pixels have the highest
/// min-probability > 0.5; stop when none (or at the goal). Reads only `p`.
pub fn walk(m: &Maze, p: &[f32]) -> Vec<u8> {
    let (s, k) = (m.side(), m.k);
    let mut c = m.start;
    let mut seen = vec![false; k * k];
    seen[c.0 * k + c.1] = true;
    let mut r = Vec::new();
    while c != m.goal && r.len() < k * k {
        let mut best: Option<(f32, usize, (usize, usize))> = None;
        for mv in 0..4 {
            let (ny, nx) = (c.0 as i64 + DY[mv], c.1 as i64 + DX[mv]);
            if ny < 0 || nx < 0 || ny >= k as i64 || nx >= k as i64 || seen[ny as usize * k + nx as usize] { continue; }
            let gp = p[((2 * c.0 + 1) as i64 + DY[mv]) as usize * s + ((2 * c.1 + 1) as i64 + DX[mv]) as usize];
            let cp = p[(2 * ny as usize + 1) * s + 2 * nx as usize + 1];
            let q = gp.min(cp);
            if q > 0.5 && best.map_or(true, |b| q > b.0) { best = Some((q, mv, (ny as usize, nx as usize))); }
        }
        match best { None => break, Some((_, mv, n)) => { r.push(mv as u8); seen[n.0 * k + n.1] = true; c = n; } }
    }
    r.push(WAIT);
    r
}

/// `maze_spatial::entropy`: mean binary entropy over pixels.
pub fn entropy(p: &[f32]) -> f32 {
    p.iter().map(|&q| { let q = q.clamp(1e-7, 1.0 - 1e-7); -(q * q.ln() + (1.0 - q) * (1.0 - q).ln()) }).sum::<f32>() / p.len() as f32
}

#[derive(Serialize, Debug, Clone)]
pub struct ConvMazeOut {
    pub side: usize,
    pub ticks: usize,
    /// Flat `[tick][pixel]` p(on-path), pixel = `y·side + x`.
    pub p_path: Vec<f32>,
    /// Flat `[tick][pixel]` mean post-activation over the pixel's neurons.
    pub activity: Vec<f32>,
    /// `[tick]` mean binary entropy of the mask.
    pub entropy: Vec<f32>,
    /// `[tick]` route walked on that tick's mask (moves, WAIT-terminated).
    pub routes: Vec<Vec<u8>>,
    /// `[tick]` whether that route reaches the goal with no wall hit.
    pub solved: Vec<bool>,
    /// Lowest mean entropy (first on ties): the prediction for this budget.
    pub most_certain_tick: usize,
}

impl ConvMaze {
    /// One forward of `ticks` ticks on a `side × side` pixel maze
    /// (`open[y·side+x] != 0` = open), start/goal in CELL coordinates.
    pub fn forward(&self, side: usize, open: &[u8], start: (usize, usize), goal: (usize, usize), ticks: usize) -> Result<ConvMazeOut, String> {
        if side < 3 || side % 2 == 0 { return Err(format!("conv maze: side {side} must be odd (2k+1)")); }
        if open.len() != side * side { return Err(format!("conv maze: open has {} pixels, expected {}", open.len(), side * side)); }
        if ticks == 0 || ticks > 1024 { return Err(format!("conv maze: ticks {ticks} out of range 1..=1024")); }
        let k = side / 2;
        if start.0 >= k || start.1 >= k || goal.0 >= k || goal.1 >= k { return Err("conv maze: start/goal outside the board".into()); }
        let m = Maze { k, open: open.iter().map(|&b| b != 0).collect(), start, goal };
        let n = side * side;
        let mut e = Eager;
        let p = self.store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&m.image(false), n, 3));
        let mut tr: Vec<Tensor> = Vec::with_capacity(ticks);
        let ys = self.model.forward(&mut e, &p, &x, 1, side, side, ticks, Some(&mut tr));
        let mut p_path = Vec::with_capacity(ticks * n);
        let (mut ent, mut routes, mut solved) = (Vec::with_capacity(ticks), Vec::with_capacity(ticks), Vec::with_capacity(ticks));
        let mut best = 0usize;
        for (t, y) in ys.iter().enumerate() {
            let pr: Vec<f32> = (0..n).map(|i| 1.0 / (1.0 + (y.data[2 * i] - y.data[2 * i + 1]).exp())).collect();
            let h = entropy(&pr);
            // min_by over 0..T keeps the FIRST minimum: replace only on strict <.
            if t > 0 && h < ent[best] { best = t; }
            ent.push(h);
            let r = walk(&m, &pr);
            solved.push(verify(&m, &r).is_some());
            routes.push(r);
            p_path.extend_from_slice(&pr);
        }
        let activity: Vec<f32> = tr.iter().flat_map(|a| a.data.iter().copied()).collect();
        Ok(ConvMazeOut { side, ticks, p_path, activity, entropy: ent, routes, solved, most_certain_tick: best })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CKPT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/maze_spatial_pilots/pS1_spatial_11_s0.ckpt.json");
    /// Produced by `maze_spatial trace CKPT OUT SET N TICKS` (the experiment's
    /// own forward + walk), trimmed to a few mazes.
    const FIXTURES: &[&str] = &[
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/maze_spatial_trace_11s.json"),
        concat!(env!("CARGO_MANIFEST_DIR"), "/testdata/maze_spatial_trace_17s.json"),
    ];

    fn maze_of(rec: &serde_json::Value) -> (usize, Vec<u8>, (usize, usize), (usize, usize)) {
        let side = rec["side"].as_u64().unwrap() as usize;
        let open: Vec<u8> = rec["open"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap() as u8).collect();
        let c = |k: &str| (rec[k][0].as_u64().unwrap() as usize, rec[k][1].as_u64().unwrap() as usize);
        (side, open, c("start"), c("goal"))
    }

    /// The export reproduces `maze_spatial trace` exactly: every tick's
    /// p(on-path) map and activity map (≤ 1e-6), the most-certain tick, the
    /// walked route and its verdict. Then the binary weights must agree bit
    /// for bit, and a shorter budget must be a prefix of a longer one.
    #[test]
    fn reproduces_maze_spatial_trace() {
        if !std::path::Path::new(CKPT).exists() {
            eprintln!("SKIP: {CKPT} absent (gitignored; produced by `maze_spatial run`)");
            return;
        }
        let json = std::fs::read_to_string(CKPT).unwrap();
        let m = ConvMaze::from_ckpt_json(&json).unwrap();
        let mb = ConvMaze::from_bytes(&pack_conv_ckpt(&json).unwrap()).unwrap();
        assert_eq!(m.store.data, mb.store.data);
        let mut n_recs = 0;
        let mut worst = 0.0f32;
        for f in FIXTURES {
            let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(f).unwrap()).unwrap();
            for rec in fx.as_array().unwrap() {
                let (side, open, s, g) = maze_of(rec);
                let pp = rec["p_path"].as_array().unwrap();
                let ticks = pp.len();
                let o = m.forward(side, &open, s, g, ticks).unwrap();
                assert_eq!(o.most_certain_tick, rec["most_certain_tick"].as_u64().unwrap() as usize);
                let want: Vec<u8> = rec["route"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
                assert_eq!(o.routes[o.most_certain_tick], want);
                assert_eq!(o.solved[o.most_certain_tick], rec["solved"].as_bool().unwrap());
                let n = side * side;
                for (t, row) in pp.iter().enumerate() {
                    for (i, v) in row.as_array().unwrap().iter().enumerate() {
                        worst = worst.max((o.p_path[t * n + i] - v.as_f64().unwrap() as f32).abs());
                    }
                }
                for (t, row) in rec["activity"].as_array().unwrap().iter().enumerate() {
                    for (i, v) in row.as_array().unwrap().iter().enumerate() {
                        worst = worst.max((o.activity[t * n + i] - v.as_f64().unwrap() as f32).abs());
                    }
                }
                let ob = mb.forward(side, &open, s, g, ticks).unwrap();
                assert_eq!(o.p_path, ob.p_path);
                let half = mb.forward(side, &open, s, g, ticks / 2).unwrap();
                assert_eq!(&o.p_path[..half.p_path.len()], &half.p_path[..]);
                n_recs += 1;
            }
        }
        assert!(n_recs >= 4, "fixtures too small");
        assert!(worst <= 1e-6, "differs from maze_spatial trace by {worst}");
    }

    /// Same check on the S2 checkpoint of training seed 1 against the
    /// trace the experiment exported from it (4 × 17s, 68 ticks).
    #[test]
    fn reproduces_maze_spatial_trace_s2() {
        let runs = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/maze_spatial_s2");
        let (ck, fx) = (format!("{runs}/S2_spatial_11_s1.ckpt.json"), format!("{runs}/S2_s1_trace_17s.json"));
        if !std::path::Path::new(&ck).exists() || !std::path::Path::new(&fx).exists() {
            eprintln!("SKIP: S2 checkpoint or trace absent");
            return;
        }
        let json = std::fs::read_to_string(&ck).unwrap();
        let m = ConvMaze::from_bytes(&pack_conv_ckpt(&json).unwrap()).unwrap();
        let fx: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&fx).unwrap()).unwrap();
        let mut worst = 0.0f32;
        let recs = fx.as_array().unwrap();
        assert!(recs.len() >= 4);
        for rec in recs {
            let (side, open, s, g) = maze_of(rec);
            let pp = rec["p_path"].as_array().unwrap();
            let o = m.forward(side, &open, s, g, pp.len()).unwrap();
            assert_eq!(o.most_certain_tick, rec["most_certain_tick"].as_u64().unwrap() as usize);
            let want: Vec<u8> = rec["route"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
            assert_eq!(o.routes[o.most_certain_tick], want);
            assert_eq!(o.solved[o.most_certain_tick], rec["solved"].as_bool().unwrap());
            let n = side * side;
            for (key, got) in [("p_path", &o.p_path), ("activity", &o.activity)] {
                for (t, row) in rec[key].as_array().unwrap().iter().enumerate() {
                    for (i, v) in row.as_array().unwrap().iter().enumerate() {
                        worst = worst.max((got[t * n + i] - v.as_f64().unwrap() as f32).abs());
                    }
                }
            }
        }
        assert!(worst <= 1e-6, "differs from maze_spatial trace by {worst}");
    }

    #[test]
    fn walk_follows_only_the_mask() {
        // 5×5 pixels = 2×2 cells, all open; mask marks right then down.
        let open = vec![true; 25];
        let m = Maze { k: 2, open, start: (0, 0), goal: (1, 1) };
        let mut p = vec![0.0f32; 25];
        for i in [6, 7, 8, 13, 18] { p[i] = 0.9; }
        assert_eq!(walk(&m, &p), vec![3, 1, WAIT]);
        assert_eq!(walk(&m, &vec![0.1; 25]), vec![WAIT]);
    }
}

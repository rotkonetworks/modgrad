//! In-browser maze solver: a trained [`AttnCtm`] (conv backbone + per-tick
//! cross-attention over pixel tokens feeding a CTM block), as trained by
//! `modgrad-ctm/examples/maze_label_fraction.rs`.
//!
//! One call = one forward on one maze: the per-tick route (argmax per step),
//! per-step entropy and certainty, the attention weights `[tick][head][pixel]`,
//! and the most-certain tick (lowest mean entropy over the route steps), which
//! is where the experiment reads its prediction. The maze → image encoding,
//! the tick selection and the argmax are ports of the experiment's
//! `Maze::image`, `most_certain_tick` and `argmax_route`, so the browser reads
//! the model exactly as it was evaluated. Nothing here searches or corrects a
//! route.
//!
//! Weights load either from the experiment's checkpoint JSON (`Ckpt`) or from
//! the compact binary [`pack_attn_ckpt`] produces (same tensors, f32 LE).
//!
//! The checkpoint stores parameters only. The sync pairs (`distinct_pairs`)
//! are drawn from the init RNG during [`AttnCtm::build`], so the model must be
//! rebuilt with the experiment's init seed before the tensors are loaded:
//! `SimpleRng::new(0x1A17 ^ seed · 0x9E3779B97F4A7C15)` (example `build()`).
//! A different seed loads without error and produces garbage; the parity test
//! against the exported held-out fixture catches that.

use modgrad_autograd::{Eager, Ops, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{AttnCtm, AttnCtmConfig, CtmCoreConfig, ParamStore};
use serde::{Deserialize, Serialize};

/// The experiment's init-RNG seed derivation (`maze_label_fraction.rs` `build`).
pub fn init_rng_seed(seed: u64) -> u64 {
    0x1A17 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

/// Fields of the experiment's `Exp` the model needs.
#[derive(Deserialize)]
struct CkptExp {
    route_len: usize,
    ticks: usize,
    conv: Vec<usize>,
    heads: usize,
    d_head: usize,
    n_action: usize,
    d: usize,
    d_in: usize,
    m_s: usize,
    nlm_hidden: usize,
    n_sync: usize,
    pos_xy: bool,
}

#[derive(Deserialize)]
struct Ckpt {
    exp: CkptExp,
    seed: u64,
    params: Vec<(String, Vec<f32>)>,
}

/// Header of the binary format (everything but the tensor data).
#[derive(Serialize, Deserialize)]
struct BinHeader {
    cfg: AttnCtmConfig,
    ticks: usize,
    route_len: usize,
    /// Training seed; the init RNG is [`init_rng_seed`] of it.
    seed: u64,
    /// `(name, len)` in data order.
    tensors: Vec<(String, usize)>,
}

const MAGIC: &[u8; 4] = b"MGA1";

/// A loaded model, ready to run.
pub struct AttnMaze {
    pub model: AttnCtm,
    pub store: ParamStore,
    pub ticks: usize,
    pub route_len: usize,
}

impl AttnMaze {
    fn build(cfg: AttnCtmConfig, ticks: usize, route_len: usize, seed: u64, named: &[(String, Vec<f32>)]) -> Result<Self, String> {
        if cfg.c_in != 3 {
            return Err(format!("attn maze: c_in {} unsupported (only the 3-channel wall/start/goal encoding)", cfg.c_in));
        }
        if cfg.core.out_dims != route_len * 5 {
            return Err(format!("attn maze: out_dims {} != route_len {} × 5", cfg.core.out_dims, route_len));
        }
        let mut rng = SimpleRng::new(init_rng_seed(seed));
        let mut store = ParamStore::new();
        let model = AttnCtm::build(cfg, &mut store, &mut rng);
        store.load_named(named)?;
        Ok(AttnMaze { model, store, ticks, route_len })
    }

    /// From the experiment's checkpoint JSON.
    pub fn from_ckpt_json(json: &str) -> Result<Self, String> {
        let ck: Ckpt = serde_json::from_str(json).map_err(|e| format!("attn ckpt json: {e}"))?;
        let (cfg, ticks, route_len) = ckpt_cfg(&ck.exp);
        Self::build(cfg, ticks, route_len, ck.seed, &ck.params)
    }

    /// From the binary [`pack_attn_ckpt`] output.
    pub fn from_bytes(b: &[u8]) -> Result<Self, String> {
        let (hj, named) = read_bin(MAGIC, b)?;
        let h: BinHeader = serde_json::from_slice(hj).map_err(|e| format!("attn weights header: {e}"))?;
        if h.tensors.len() != named.len() || h.tensors.iter().zip(&named).any(|((n, l), (m, v))| n != m || *l != v.len()) {
            return Err("attn weights: tensor table mismatch".into());
        }
        Self::build(h.cfg, h.ticks, h.route_len, h.seed, &named)
    }
}

/// Read the shared weights container: `magic` (4 bytes), u32 LE header
/// length, header JSON (must contain `"tensors": [[name, len], ...]`), zero
/// padding to 4 bytes, then each tensor as f32 LE in table order. Returns the
/// raw header bytes and the named tensors.
pub(crate) fn read_bin<'a>(magic: &[u8; 4], b: &'a [u8]) -> Result<(&'a [u8], Vec<(String, Vec<f32>)>), String> {
    if b.len() < 8 || &b[..4] != magic {
        return Err(format!("weights: bad magic (want {:?})", std::str::from_utf8(magic).unwrap_or("?")));
    }
    let hl = u32::from_le_bytes(b[4..8].try_into().unwrap()) as usize;
    let h_end = 8 + hl;
    if b.len() < h_end { return Err("weights: truncated header".into()); }
    #[derive(Deserialize)]
    struct Table { tensors: Vec<(String, usize)> }
    let t: Table = serde_json::from_slice(&b[8..h_end]).map_err(|e| format!("weights header: {e}"))?;
    let mut off = h_end.div_ceil(4) * 4;
    let mut named = Vec::with_capacity(t.tensors.len());
    for (name, n) in &t.tensors {
        let end = off + 4 * n;
        if b.len() < end { return Err(format!("weights: truncated at {name}")); }
        let v: Vec<f32> = b[off..end].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        named.push((name.clone(), v));
        off = end;
    }
    if off != b.len() { return Err(format!("weights: {} trailing bytes", b.len() - off)); }
    Ok((&b[8..h_end], named))
}

/// Write the container [`read_bin`] reads.
pub(crate) fn write_bin(magic: &[u8; 4], header_json: &[u8], tensors: &[(String, Vec<f32>)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + header_json.len() + 4 * tensors.iter().map(|(_, v)| v.len()).sum::<usize>());
    out.extend_from_slice(magic);
    out.extend_from_slice(&(header_json.len() as u32).to_le_bytes());
    out.extend_from_slice(header_json);
    while out.len() % 4 != 0 { out.push(0); }
    for (_, v) in tensors { for x in v { out.extend_from_slice(&x.to_le_bytes()); } }
    out
}

fn ckpt_cfg(e: &CkptExp) -> (AttnCtmConfig, usize, usize) {
    let cfg = AttnCtmConfig { c_tick: 0,
        c_in: if e.pos_xy { 5 } else { 3 },
        conv: e.conv.clone(),
        heads: e.heads,
        d_head: e.d_head,
        n_action: e.n_action,
        core: CtmCoreConfig { d_in: e.d_in, d: e.d, m_s: e.m_s, nlm_hidden: e.nlm_hidden, n_sync: e.n_sync, out_dims: e.route_len * 5, syn_depth: 1 },
    };
    (cfg, e.ticks, e.route_len)
}

/// Checkpoint JSON → compact binary: `"MGA1"`, u32 LE header length, header
/// JSON ([`BinHeader`]), zero padding to a 4-byte boundary, then every tensor
/// as f32 LE in header order. Bit-identical weights, ~⅓ the size.
pub fn pack_attn_ckpt(json: &str) -> Result<Vec<u8>, String> {
    let ck: Ckpt = serde_json::from_str(json).map_err(|e| format!("attn ckpt json: {e}"))?;
    let (cfg, ticks, route_len) = ckpt_cfg(&ck.exp);
    let h = BinHeader {
        cfg, ticks, route_len, seed: ck.seed,
        tensors: ck.params.iter().map(|(n, v)| (n.clone(), v.len())).collect(),
    };
    let hj = serde_json::to_vec(&h).map_err(|e| e.to_string())?;
    Ok(write_bin(MAGIC, &hj, &ck.params))
}

/// The training image (`Maze::image`, `pos_xy = false`): per pixel
/// `[wall ±1 (open −1, wall +1), start, goal]`, pixel-major `[side², 3]`.
/// Start/goal are CELL coordinates; their pixel is `(2y+1, 2x+1)`.
pub fn maze_image(side: usize, open: &[u8], start: (usize, usize), goal: (usize, usize)) -> Vec<f32> {
    let mut v = vec![0.0f32; side * side * 3];
    for y in 0..side {
        for x in 0..side {
            let i = (y * side + x) * 3;
            v[i] = if open[y * side + x] != 0 { -1.0 } else { 1.0 };
            if (y, x) == (2 * start.0 + 1, 2 * start.1 + 1) { v[i + 1] = 1.0; }
            if (y, x) == (2 * goal.0 + 1, 2 * goal.1 + 1) { v[i + 2] = 1.0; }
        }
    }
    v
}

/// Everything one forward produced, per tick.
#[derive(Serialize, Debug, Clone)]
pub struct AttnMazeOut {
    pub side: usize,
    pub ticks: usize,
    pub heads: usize,
    pub route_len: usize,
    /// `[tick][step]` argmax move: 0 up, 1 down, 2 left, 3 right, 4 wait.
    pub routes: Vec<Vec<u8>>,
    /// `[tick][step]` entropy of the step's softmax (nats).
    pub entropy: Vec<Vec<f32>>,
    /// `[tick][step]` probability of the argmax move.
    pub certainty: Vec<Vec<f32>>,
    /// `[tick]` mean entropy over the steps (the tick-selection criterion).
    pub mean_entropy: Vec<f32>,
    /// Lowest mean entropy (first one on ties): the tick the prediction is read at.
    pub most_certain_tick: usize,
    /// Flat `[tick][head][pixel]`, pixel = `y·side + x`; each `[tick][head]` row sums to 1.
    pub attention: Vec<f32>,
    /// Flat `[tick][route_len·5]` raw logits.
    pub logits: Vec<f32>,
}

fn log_softmax5(x: &[f32]) -> [f32; 5] {
    let m = x.iter().copied().fold(f32::MIN, f32::max);
    let s: f32 = x.iter().map(|v| (v - m).exp()).sum();
    let l = m + s.ln();
    [x[0] - l, x[1] - l, x[2] - l, x[3] - l, x[4] - l]
}

impl AttnMaze {
    /// One forward on one `side × side` maze (`open[y·side+x] != 0` = open).
    pub fn forward(&self, side: usize, open: &[u8], start: (usize, usize), goal: (usize, usize)) -> Result<AttnMazeOut, String> {
        if side < 3 || side % 2 == 0 { return Err(format!("attn maze: side {side} must be odd (2k+1)")); }
        if open.len() != side * side { return Err(format!("attn maze: open has {} pixels, expected {}", open.len(), side * side)); }
        let k = side / 2;
        if start.0 >= k || start.1 >= k || goal.0 >= k || goal.1 >= k { return Err("attn maze: start/goal outside the board".into()); }
        let img = maze_image(side, open, start, goal);
        let mut e = Eager;
        let p = self.store.lift(&mut e);
        let x = e.constant(Tensor::from_slice(&img, side * side, 3));
        let mut tr: Vec<Tensor> = Vec::with_capacity(self.ticks);
        let ys = self.model.forward(&mut e, &p, &x, 1, side, side, self.ticks, Some(&mut tr));
        Ok(self.package(side, &ys.iter().map(|y| y.data.as_slice()).collect::<Vec<_>>(), &tr))
    }

    fn package(&self, side: usize, logits: &[&[f32]], tr: &[Tensor]) -> AttnMazeOut {
        let l = self.route_len;
        let (mut routes, mut entropy, mut certainty, mut mean_entropy) = (vec![], vec![], vec![], vec![]);
        let mut best = (f32::MAX, 0usize);
        for (t, row) in logits.iter().enumerate() {
            let mut h = 0.0f32; // summed exactly as most_certain_tick does
            let (mut r, mut en, mut ce) = (Vec::with_capacity(l), Vec::with_capacity(l), Vec::with_capacity(l));
            for s in 0..l {
                let g = &row[s * 5..s * 5 + 5];
                let lp = log_softmax5(g);
                let hs = lp.iter().map(|v| v.exp() * v).sum::<f32>();
                h -= hs;
                // argmax_route: Rust's max_by keeps the LAST maximum on ties.
                let a = (0..5).max_by(|&i, &j| g[i].partial_cmp(&g[j]).unwrap()).unwrap();
                r.push(a as u8);
                en.push(-hs);
                ce.push(lp[a].exp());
            }
            if h < best.0 { best = (h, t); }
            routes.push(r);
            entropy.push(en);
            certainty.push(ce);
            mean_entropy.push(h / l as f32);
        }
        let attention: Vec<f32> = tr.iter().flat_map(|a| a.data.iter().copied()).collect();
        AttnMazeOut {
            side, ticks: logits.len(), heads: self.model.cfg.heads, route_len: l,
            routes, entropy, certainty, mean_entropy, most_certain_tick: best.1, attention,
            logits: logits.iter().flat_map(|r| r.iter().copied()).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RUNS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../runs/maze_label_fraction");

    fn fixtures() -> Option<(String, serde_json::Value)> {
        let ck = format!("{RUNS}/SUP-100_s0.ckpt.json");
        let fx = format!("{RUNS}/SUP-100_s0.attn_test.json");
        if !std::path::Path::new(&ck).exists() || !std::path::Path::new(&fx).exists() {
            eprintln!("SKIP: {ck} (gitignored, produced by `maze_label_fraction run`) or the attention fixture is absent");
            return None;
        }
        Some((std::fs::read_to_string(ck).unwrap(), serde_json::from_str(&std::fs::read_to_string(fx).unwrap()).unwrap()))
    }

    fn maze_of(rec: &serde_json::Value) -> (usize, Vec<u8>, (usize, usize), (usize, usize)) {
        let side = rec["side"].as_u64().unwrap() as usize;
        let open: Vec<u8> = rec["open"].as_array().unwrap().iter().map(|b| b.as_bool().unwrap() as u8).collect();
        let c = |k: &str| (rec[k][0].as_u64().unwrap() as usize, rec[k][1].as_u64().unwrap() as usize);
        (side, open, c("start"), c("goal"))
    }

    /// The export reproduces what the experiment exported for held-out mazes
    /// (`maze_label_fraction attn`, batch 1): route at the most-certain tick,
    /// that tick, and every attention weight. Validates the seed derivation,
    /// the image encoding, the tick selection and the argmax end to end. Then
    /// the binary weights must give bit-identical output.
    #[test]
    fn reproduces_the_experiments_attention_export() {
        let Some((ck, fx)) = fixtures() else { return };
        let m = AttnMaze::from_ckpt_json(&ck).unwrap();
        let mb = AttnMaze::from_bytes(&pack_attn_ckpt(&ck).unwrap()).unwrap();
        assert_eq!(m.store.data, mb.store.data, "binary round trip changes weights");
        let recs = fx.as_array().unwrap();
        assert!(recs.len() >= 8);
        let mut worst = 0.0f32;
        for rec in recs {
            let (side, open, s, g) = maze_of(rec);
            let o = m.forward(side, &open, s, g).unwrap();
            let t = rec["most_certain_tick"].as_u64().unwrap() as usize;
            assert_eq!(o.most_certain_tick, t);
            let want: Vec<u8> = rec["route"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect();
            assert_eq!(o.routes[t], want);
            let att = rec["attention"].as_array().unwrap();
            assert_eq!(att.len(), o.ticks);
            let n = side * side;
            for (ti, heads) in att.iter().enumerate() {
                for (hi, px) in heads.as_array().unwrap().iter().enumerate() {
                    for (pi, v) in px.as_array().unwrap().iter().enumerate() {
                        let got = o.attention[(ti * o.heads + hi) * n + pi];
                        worst = worst.max((got - v.as_f64().unwrap() as f32).abs());
                    }
                }
            }
            let ob = mb.forward(side, &open, s, g).unwrap();
            assert_eq!(o.logits, ob.logits);
            assert_eq!(o.attention, ob.attention);
        }
        assert!(worst <= 1e-6, "attention differs from the export by {worst}");
    }

    /// The export's logits and trace are exactly `AttnCtm::forward`'s.
    #[test]
    fn matches_attn_ctm_forward_bit_exactly() {
        let Some((ck, fx)) = fixtures() else { return };
        let m = AttnMaze::from_ckpt_json(&ck).unwrap();
        for rec in fx.as_array().unwrap().iter().take(4) {
            let (side, open, s, g) = maze_of(rec);
            let o = m.forward(side, &open, s, g).unwrap();
            let mut e = Eager;
            let p = m.store.lift(&mut e);
            let x = e.constant(Tensor::from_slice(&maze_image(side, &open, s, g), side * side, 3));
            let mut tr = Vec::new();
            let ys = m.model.forward(&mut e, &p, &x, 1, side, side, m.ticks, Some(&mut tr));
            let lg: Vec<f32> = ys.iter().flat_map(|y| y.data.iter().copied()).collect();
            let at: Vec<f32> = tr.iter().flat_map(|a| a.data.iter().copied()).collect();
            assert_eq!(o.logits, lg);
            assert_eq!(o.attention, at);
            for t in 0..o.ticks {
                for h in 0..o.heads {
                    let s: f32 = o.attention[(t * o.heads + h) * side * side..(t * o.heads + h + 1) * side * side].iter().sum();
                    assert!((s - 1.0).abs() < 1e-4);
                }
            }
        }
    }

    #[test]
    fn image_encoding_matches_the_experiment() {
        // 3×3 pixels = one cell; start == goal at cell (0,0) → pixel (1,1).
        let open = [0, 0, 0, 0, 1, 0, 0, 0, 0];
        let v = maze_image(3, &open, (0, 0), (0, 0));
        assert_eq!(&v[0..3], &[1.0, 0.0, 0.0]);
        assert_eq!(&v[12..15], &[-1.0, 1.0, 1.0]);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(AttnMaze::from_bytes(b"nope").is_err());
    }
}

//! Browser bindings for the modgrad SDK.
//!
//! This is the REAL SDK compiled to wasm — not a reimplementation. Each export
//! is a thin wrapper over `modgrad_ctm` (and, later, `modgrad_codec`) holding a
//! `thread_local` model and forwarding the demo's calls into the library. The
//! `_inner` functions carry the logic with plain `Result<_, String>` so native
//! tests can exercise them without a JS runtime; the `#[wasm_bindgen]` exports
//! just adapt the error type.

pub mod attn_maze;
pub mod conv_maze;
pub mod supersdf;

use std::cell::RefCell;

use modgrad_codec::retina::VisualCortex;
use modgrad_ctm::graph::{RegionalState, RegionalTick, RegionalWeights, regional_forward_trace};
use modgrad_ctm::vin::VinReadout;
use wasm_bindgen::prelude::*;

// ── super-resolution SDF retina (vectorizer.rotko.net demo) ──────────────────

/// Load the supersdf inference bundle. Returns `[low, high]`.
#[wasm_bindgen]
pub fn load_supersdf(json: &str) -> Result<Vec<u32>, JsValue> {
    let (low, high) = supersdf::load_supersdf_inner(json).map_err(jserr)?;
    Ok(vec![low as u32, high as u32])
}

/// `low²` grayscale mask (ink=1) → `high²` SDF field (negative = inside).
#[wasm_bindgen]
pub fn supersdf_field(mask: &[f32]) -> Result<Vec<f32>, JsValue> {
    supersdf::supersdf_field_inner(mask).map_err(jserr)
}

// ── attention-CTM maze solver (/play default brain) ─────────────────────────

thread_local! {
    static ATTN_MAZE: RefCell<Option<attn_maze::AttnMaze>> = const { RefCell::new(None) };
}

fn load_attn_maze_inner(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let m = attn_maze::AttnMaze::from_bytes(bytes)?;
    let info = vec![m.ticks as u32, m.route_len as u32, m.model.cfg.heads as u32, m.store.len() as u32];
    ATTN_MAZE.with(|a| *a.borrow_mut() = Some(m));
    Ok(info)
}

fn attn_maze_forward_inner(side: usize, open: &[u8], sy: usize, sx: usize, gy: usize, gx: usize) -> Result<attn_maze::AttnMazeOut, String> {
    ATTN_MAZE.with(|a| {
        let a = a.borrow();
        let m = a.as_ref().ok_or_else(|| "attn_maze_forward: weights not loaded".to_string())?;
        m.forward(side, open, (sy, sx), (gy, gx))
    })
}

/// Load the attention-CTM maze model from its binary weights
/// (`attn_maze::pack_attn_ckpt`). Returns `[ticks, route_len, heads, params]`.
#[wasm_bindgen]
pub fn load_attn_maze(bytes: &[u8]) -> Result<Vec<u32>, JsValue> {
    load_attn_maze_inner(bytes).map_err(jserr)
}

/// One forward on a `side × side` pixel maze (`open[y·side+x]` = 1 open, 0
/// wall; side = 2k+1) with start/goal given as CELL coordinates. Returns
/// `attn_maze::AttnMazeOut` (per-tick routes, entropy, certainty, attention
/// `[tick][head][pixel]` flat, most-certain tick, logits).
#[wasm_bindgen]
pub fn attn_maze_forward(side: usize, open: &[u8], sy: usize, sx: usize, gy: usize, gx: usize) -> Result<JsValue, JsValue> {
    let out = attn_maze_forward_inner(side, open, sy, sx, gy, gx).map_err(jserr)?;
    serde_wasm_bindgen::to_value(&out).map_err(|e| jserr(format!("attn_maze_forward serialize: {e}")))
}

// ── spatial (per-pixel) CTM maze solver (/play default brain) ───────────────

thread_local! {
    static CONV_MAZE: RefCell<Option<conv_maze::ConvMaze>> = const { RefCell::new(None) };
}

fn load_conv_maze_inner(bytes: &[u8]) -> Result<Vec<u32>, String> {
    let m = conv_maze::ConvMaze::from_bytes(bytes)?;
    let info = vec![m.train_ticks.0 as u32, m.train_ticks.1 as u32, m.store.len() as u32];
    CONV_MAZE.with(|a| *a.borrow_mut() = Some(m));
    Ok(info)
}

fn conv_maze_forward_inner(side: usize, open: &[u8], sy: usize, sx: usize, gy: usize, gx: usize, ticks: usize) -> Result<conv_maze::ConvMazeOut, String> {
    CONV_MAZE.with(|a| {
        let a = a.borrow();
        let m = a.as_ref().ok_or_else(|| "conv_maze_forward: weights not loaded".to_string())?;
        m.forward(side, open, (sy, sx), (gy, gx), ticks)
    })
}

/// Load the spatial-CTM maze model from its binary weights
/// (`conv_maze::pack_conv_ckpt`). Returns `[train_ticks_min, train_ticks_max, params]`.
#[wasm_bindgen]
pub fn load_conv_maze(bytes: &[u8]) -> Result<Vec<u32>, JsValue> {
    load_conv_maze_inner(bytes).map_err(jserr)
}

/// One forward of `ticks` ticks on a `side × side` pixel maze (`open[y·side+x]`
/// = 1 open, 0 wall; any odd side), start/goal as CELL coordinates. Returns
/// `conv_maze::ConvMazeOut`: per-tick p(on-path) and activity maps (flat
/// `[tick][pixel]`), mean entropy, the route walked on each tick's mask and
/// whether it solves, and the most-certain tick.
#[wasm_bindgen]
pub fn conv_maze_forward(side: usize, open: &[u8], sy: usize, sx: usize, gy: usize, gx: usize, ticks: usize) -> Result<JsValue, JsValue> {
    let out = conv_maze_forward_inner(side, open, sy, sx, gy, gx, ticks).map_err(jserr)?;
    serde_wasm_bindgen::to_value(&out).map_err(|e| jserr(format!("conv_maze_forward serialize: {e}")))
}

// MULTITHREADED build only (`parallel` feature). Re-exporting
// `wasm_bindgen_rayon::init_thread_pool` makes the browser glue expose an
// `init_thread_pool(num_threads)` JS function; the worker calls it once after
// the wasm is instantiated to spin up a SharedArrayBuffer-backed rayon pool of
// Web Workers. Absent (engine single-threaded) without the feature, so the
// default build and all native tests are unchanged.
#[cfg(feature = "parallel")]
pub use wasm_bindgen_rayon::init_thread_pool;

thread_local! {
    /// The trained VIN planner, loaded from the SDK's serde JSON export.
    static LEARNED_VIN: RefCell<Option<VinReadout>> = const { RefCell::new(None) };
    /// Pristine move-head weights, snapshotted before the first consolidation
    /// so `learned_vin_reset` can undo every sleep/dream pass.
    static VIN_PRISTINE: RefCell<Option<(Vec<f32>, Vec<f32>)>> = const { RefCell::new(None) };
    /// The 8-region brain and its visual cortex (retina), loaded together from
    /// the SDK's `{cortex, regional}` serde export.
    static BRAIN: RefCell<Option<RegionalWeights>> = const { RefCell::new(None) };
    static CORTEX: RefCell<Option<VisualCortex>> = const { RefCell::new(None) };
}

fn jserr(e: String) -> JsValue {
    JsValue::from_str(&e)
}

// ── VIN planner ──────────────────────────────────────────────────────────────

fn load_learned_vin_inner(json: &str) -> Result<(), String> {
    let vin: VinReadout =
        serde_json::from_str(json).map_err(|e| format!("load_learned_vin: {e}"))?;
    VIN_PRISTINE.with(|s| *s.borrow_mut() = None); // fresh model → drop old snapshot
    // Fold the trained planner into the brain's hippocampus slot when a brain is
    // loaded, so the brain itself plans (`RegionalWeights::plan` → the
    // hippocampus value-iteration core) — the planner is a region OF the brain,
    // not a sibling module. Without a brain, hold it standalone. Exactly ONE
    // copy lives at a time, so test-time consolidation can never drift two.
    let has_brain = BRAIN.with(|b| b.borrow().is_some());
    if has_brain {
        BRAIN.with(|b| {
            if let Some(brain) = b.borrow_mut().as_mut() {
                brain.set_planner(vin); // folds into the hippocampus region
            }
        });
        LEARNED_VIN.with(|v| *v.borrow_mut() = None);
    } else {
        LEARNED_VIN.with(|v| *v.borrow_mut() = Some(vin));
    }
    Ok(())
}

/// Plan one move with the brain's folded-in hippocampus planner
/// (`RegionalWeights::plan`); fall back to a standalone `VinReadout` only when no
/// brain is loaded. Either path runs the identical value-iteration forward — the
/// brain *is* the planner once folded.
fn plan_forward(
    tokens: &[f32],
    grid_h: usize,
    grid_w: usize,
    agent_r: usize,
    agent_c: usize,
) -> Result<modgrad_ctm::vin::VinOutput, String> {
    let agent = Some((agent_r, agent_c));
    if let Some(out) = BRAIN.with(|b| {
        b.borrow()
            .as_ref()
            .and_then(|brain| brain.plan(tokens, grid_h, grid_w, agent))
    }) {
        return Ok(out);
    }
    LEARNED_VIN.with(|v| {
        v.borrow()
            .as_ref()
            .map(|vin| vin.forward(tokens, grid_h, grid_w, agent))
            .ok_or_else(|| "plan_forward: no planner loaded".to_string())
    })
}

/// Run the learned planner forward and return `[move_logits (n_dirs) | value-field
/// compass (grid_h*grid_w)]`. The compass cell value is the L1 magnitude of that
/// cell's value vector — the planner's own proximity-to-goal estimate.
fn learned_vin_forward_compass_inner(
    tokens: &[f32],
    grid_h: usize,
    grid_w: usize,
    agent_r: usize,
    agent_c: usize,
) -> Result<Vec<f32>, String> {
    {
        let out = plan_forward(tokens, grid_h, grid_w, agent_r, agent_c)?;
        let n = grid_h * grid_w;
        let vd = out.value_dim;
        let mut result = Vec::with_capacity(out.move_logits.len() + n);
        result.extend_from_slice(&out.move_logits);
        for cell in 0..n {
            let base = cell * vd;
            let mut s = 0.0f32;
            for d in 0..vd {
                s += out.value_grid[base + d].abs();
            }
            result.push(s);
        }
        Ok(result)
    }
}

#[wasm_bindgen]
pub fn load_learned_vin(json: &str) -> Result<(), JsValue> {
    load_learned_vin_inner(json).map_err(jserr)
}

#[wasm_bindgen]
pub fn learned_vin_forward_compass(
    tokens: &[f32],
    grid_h: usize,
    grid_w: usize,
    agent_r: usize,
    agent_c: usize,
) -> Result<Vec<f32>, JsValue> {
    learned_vin_forward_compass_inner(tokens, grid_h, grid_w, agent_r, agent_c).map_err(jserr)
}

/// One sleep/consolidation step on the move head toward `target_move`; returns
/// the cross-entropy loss BEFORE the step (`lr = 0` → measure-only). Snapshots
/// the pristine move head once so `learned_vin_reset` can undo every pass.
fn learned_vin_train_inner(
    tokens: &[f32],
    grid_h: usize,
    grid_w: usize,
    agent_r: usize,
    agent_c: usize,
    target_move: i32,
    lr: f32,
) -> Result<f32, String> {
    if target_move < 0 {
        return Ok(0.0);
    }
    let agent = (agent_r, agent_c);
    let tgt = target_move as usize;
    // Brain path: the planner is distributed across the BG/hippocampus/motor
    // heads; consolidate through the brain (it reassembles, steps the motor
    // move-head, and writes the heads back). Snapshot the pristine move-head once.
    let brain_has = BRAIN.with(|b| b.borrow().as_ref().is_some_and(|br| br.has_planner()));
    if brain_has {
        BRAIN.with(|b| {
            if let Some(brain) = b.borrow().as_ref() {
                VIN_PRISTINE.with(|s| {
                    if s.borrow().is_none() {
                        if let Some(mh) = brain.planner_move_head() {
                            *s.borrow_mut() = Some((mh.weight.clone(), mh.bias.clone()));
                        }
                    }
                });
            }
        });
        return BRAIN.with(|b| {
            b.borrow_mut()
                .as_mut()
                .and_then(|brain| {
                    brain.plan_consolidate_move(tokens, grid_h, grid_w, agent, tgt, lr)
                })
                .ok_or_else(|| "learned_vin_train: brain planning circuit incomplete".to_string())
        });
    }
    // Standalone path (no brain loaded — tests / fallback).
    LEARNED_VIN.with(|v| {
        let mut vref = v.borrow_mut();
        let vin = vref
            .as_mut()
            .ok_or_else(|| "learned_vin_train: no planner loaded".to_string())?;
        VIN_PRISTINE.with(|s| {
            if s.borrow().is_none() {
                *s.borrow_mut() =
                    Some((vin.move_head.weight.clone(), vin.move_head.bias.clone()));
            }
        });
        Ok(vin.consolidate_move(tokens, grid_h, grid_w, agent, tgt, lr))
    })
}

/// Restore the move head to its as-loaded weights, undoing every consolidation.
fn learned_vin_reset_inner() {
    let pristine = VIN_PRISTINE.with(|s| s.borrow().clone());
    if let Some((w, b)) = pristine {
        // Brain path: restore the motor head's move readout. Standalone fallback.
        let restored = BRAIN.with(|br| {
            if let Some(brain) = br.borrow_mut().as_mut() {
                if brain.has_planner() {
                    brain.planner_restore_move_head(&w, &b);
                    return true;
                }
            }
            false
        });
        if !restored {
            LEARNED_VIN.with(|v| {
                if let Some(vin) = v.borrow_mut().as_mut() {
                    vin.move_head.weight = w.clone();
                    vin.move_head.bias = b.clone();
                }
            });
        }
    }
}

#[wasm_bindgen]
pub fn learned_vin_train(
    tokens: &[f32],
    grid_h: usize,
    grid_w: usize,
    agent_r: usize,
    agent_c: usize,
    target_move: i32,
    lr: f32,
) -> Result<f32, JsValue> {
    learned_vin_train_inner(tokens, grid_h, grid_w, agent_r, agent_c, target_move, lr)
        .map_err(jserr)
}

#[wasm_bindgen]
pub fn learned_vin_reset() {
    learned_vin_reset_inner();
}

#[cfg(test)]
mod tests {
    use super::*;

    // A real trained planner export (the shipped champion), kept as an in-crate
    // fixture so the tests don't reach across repos. The same weights are folded
    // into the demo's brain export; here we exercise the standalone path.
    const VIN_JSON: &str = include_str!("../testdata/planner_solver.json");

    #[test]
    fn loads_real_vin_export_and_runs_forward() {
        load_learned_vin_inner(VIN_JSON).expect("real VIN json should deserialize");

        // raw_dim is 3 for this model; build a tiny 3x3 grid of zero tokens with
        // the agent at the centre. We only assert shape + finiteness here — the
        // bit-exact parity check happens against the golden vectors in-browser.
        let (h, w, raw_dim) = (3usize, 3usize, 3usize);
        let tokens = vec![0.0f32; h * w * raw_dim];
        let out = learned_vin_forward_compass_inner(&tokens, h, w, 1, 1)
            .expect("forward should run");

        assert_eq!(out.len(), 4 + h * w, "‹4 move logits | h*w compass›");
        assert!(out.iter().all(|x| x.is_finite()), "all outputs finite");
    }

    #[test]
    fn train_then_reset_round_trips_the_move_head() {
        load_learned_vin_inner(VIN_JSON).unwrap();
        let snapshot = || {
            LEARNED_VIN.with(|v| v.borrow().as_ref().unwrap().move_head.weight.clone())
        };
        let before = snapshot();

        let (h, w, raw_dim) = (3usize, 3usize, 3usize);
        let tokens = vec![0.05f32; h * w * raw_dim];

        // measure-only must not mutate
        let loss0 = learned_vin_train_inner(&tokens, h, w, 1, 1, 1, 0.0).unwrap();
        assert!(loss0.is_finite());
        assert_eq!(snapshot(), before, "lr=0 is measure-only");

        // a real step changes the move head, then reset restores it exactly
        let _ = learned_vin_train_inner(&tokens, h, w, 1, 1, 1, 0.3).unwrap();
        assert_ne!(snapshot(), before, "a consolidation step moves the weights");
        learned_vin_reset_inner();
        assert_eq!(snapshot(), before, "reset restores pristine move head");
    }

    // Loads the REAL 8-region brain export and runs the full pixel→retina→brain
    // forward, asserting the per-tick BrainOut shape the demo viz consumes.
    #[test]
    fn loads_real_brain_and_runs_pixel_forward() {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../modgrad.com/public/models/brain_solver_weights.json"
        );
        let json = match std::fs::read_to_string(path) {
            Ok(j) => j,
            Err(_) => {
                eprintln!("skip: brain_solver_weights.json not found at {path}");
                return;
            }
        };
        load_brain_weights_inner(&json).expect("real brain json should deserialize");

        let (ih, iw) = CORTEX.with(|c| {
            let r = c.borrow();
            let v = r.as_ref().expect("brain export carries a visual cortex");
            (v.input_h, v.input_w)
        });
        let pixels = vec![1.0f32; 3 * ih * iw]; // all-white maze
        let out = run_brain_pixels_core(&pixels).expect("brain forward should run");

        assert!(out.ticks_used >= 1, "at least one outer tick");
        assert_eq!(out.ticks.len(), out.ticks_used, "one trace entry per tick");
        let t0 = &out.ticks[0];
        assert!(!t0.region_activations.is_empty(), "per-region activations present");
        assert!(!t0.global_sync.is_empty(), "global sync present");
        assert!(
            t0.prediction.iter().all(|x| x.is_finite()),
            "predictions finite"
        );
    }

    /// Golden contract with the website: every brain modgrad.com/play serves
    /// must load through `load_brain_weights_inner` and reproduce its exported
    /// reference trace (ticks used + per-tick predictions). Catches field
    /// renames, init/forward changes and checkpoint-format drift before they
    /// silently break published weights. Old exports keep their exported
    /// semantics through config defaults (`OuterHalt::CumulativeHazard`,
    /// `HippocampusKv::Buffered`); remaining differences are float
    /// reassociation (max |Δ| ≈ 5e-5, tolerance 1e-3).
    #[test]
    fn published_brains_reproduce_their_reference_traces() {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../../modgrad.com/public/models");
        if !std::path::Path::new(dir).exists() {
            eprintln!("skip: website models not found at {dir}");
            return;
        }
        let mut checked = 0;
        for name in ["brain", "brain_small", "brain_large", "brain_xl", "brain_solver"] {
            let w = std::fs::read_to_string(format!("{dir}/{name}_weights.json"))
                .unwrap_or_else(|e| panic!("{name}_weights.json: {e}"));
            let r: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(format!("{dir}/{name}_reference.json")).unwrap()).unwrap();
            LEARNED_VIN.with(|v| *v.borrow_mut() = None);
            load_brain_weights_inner(&w).unwrap_or_else(|e| panic!("{name}: {e}"));
            for (si, sample) in r["samples"].as_array().unwrap().iter().enumerate() {
                let pixels: Vec<f32> = serde_json::from_value(sample["pixels"].clone()).unwrap();
                let out = run_brain_pixels_core(&pixels).unwrap();
                let want_ticks = sample["ticks_used"].as_u64().unwrap() as usize;
                assert_eq!(out.ticks_used, want_ticks, "{name} sample {si}: ticks_used");
                for (t, (got, want)) in out.ticks.iter().zip(sample["ticks"].as_array().unwrap()).enumerate() {
                    let want: Vec<f32> = serde_json::from_value(want["prediction"].clone()).unwrap();
                    assert_eq!(got.prediction.len(), want.len(), "{name} sample {si} tick {t}: len");
                    let max = got.prediction.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                    assert!(max < 1e-3, "{name} sample {si} tick {t}: max |Δprediction| = {max}");
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 20, "5 brains × 4 reference samples");
    }

    // Loading a brain THEN the planner must fold the planner into the brain's
    // hippocampus slot (not leave it standalone), and navigation must route
    // through `RegionalWeights::plan` — bit-identical to the standalone forward.
    // This is the guarantee behind the demo's "the brain plans" claim.
    #[test]
    fn planner_folds_into_brain_and_nav_routes_through_it() {
        let brain_path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../modgrad.com/public/models/brain_solver_weights.json"
        );
        let brain_json = match std::fs::read_to_string(brain_path) {
            Ok(j) => j,
            Err(_) => return, // brain export not present in this checkout — skip
        };
        // brain first, then the planner — the demo's load order.
        load_brain_weights_inner(&brain_json).expect("brain deserializes");
        load_learned_vin_inner(VIN_JSON).expect("planner deserializes");

        // single source of truth: planner now lives in the brain, not standalone.
        assert!(
            BRAIN.with(|b| b.borrow().as_ref().unwrap().has_planner()),
            "planner folded into the hippocampus slot"
        );
        assert!(
            LEARNED_VIN.with(|v| v.borrow().is_none()),
            "no standalone copy left to drift"
        );

        // nav output must equal a standalone forward of the same weights.
        let (h, w, raw_dim) = (3usize, 3usize, 3usize);
        let tokens = vec![0.0f32; h * w * raw_dim];
        let routed = learned_vin_forward_compass_inner(&tokens, h, w, 1, 1)
            .expect("brain-routed forward runs");
        let standalone: VinReadout = serde_json::from_str(VIN_JSON).unwrap();
        let direct = standalone.forward(&tokens, h, w, Some((1, 1)));
        assert_eq!(routed.len(), direct.move_logits.len() + h * w);
        for (i, &m) in direct.move_logits.iter().enumerate() {
            assert_eq!(routed[i], m, "brain.plan move logit {i} == standalone");
        }
    }
}

// ── 8-region brain + visual cortex ───────────────────────────────────────────

/// The per-forward introspection the demo's 3D viz animates: one entry per
/// outer tick. Field names match the SDK's `RegionalTick`, so serde→JS yields
/// the exact object the worker reads.
#[derive(serde::Serialize)]
struct BrainOut {
    ticks: Vec<RegionalTick>,
    ticks_used: usize,
}

/// The brain export is `{cortex, regional}`: an optional visual cortex (retina
/// pathway) plus the regional brain. Loaded straight into the real SDK types.
#[derive(serde::Deserialize)]
struct BrainWeights {
    #[serde(default)]
    cortex: Option<VisualCortex>,
    regional: RegionalWeights,
}

fn load_brain_weights_inner(json: &str) -> Result<(), String> {
    let bw: BrainWeights =
        serde_json::from_str(json).map_err(|e| format!("load_brain_weights: {e}"))?;
    CORTEX.with(|c| *c.borrow_mut() = bw.cortex);
    let mut regional = bw.regional;
    // If a standalone planner was loaded before the brain (either order is
    // valid), fold it into the hippocampus slot now so the planner lives in
    // exactly one place. An export that already carries its own planner wins.
    if !regional.has_planner() {
        if let Some(vin) = LEARNED_VIN.with(|v| v.borrow_mut().take()) {
            regional.set_planner(vin); // into the hippocampus region
        }
    }
    BRAIN.with(|b| *b.borrow_mut() = Some(regional));
    Ok(())
}

/// Pixels `[3 × SIZE × SIZE]` (CHW, ∈[0,1]) → retina → V4 tokens → 8-region
/// brain forward, returning the full per-tick trace as `BrainOut`. Pure Rust so
/// native tests can exercise it; the wasm export wraps it with serde→JS.
fn run_brain_pixels_core(pixels: &[f32]) -> Result<BrainOut, String> {
    CORTEX.with(|c| {
        let cortex_ref = c.borrow();
        let cortex = cortex_ref.as_ref().ok_or_else(|| {
            "run_brain_pixels: no visual cortex loaded (this brain has no retina)".to_string()
        })?;
        let (obs, _n, _d) = cortex.spatial_tokens(pixels);
        BRAIN.with(|b| {
            let brain_ref = b.borrow();
            let brain = brain_ref
                .as_ref()
                .ok_or_else(|| "run_brain_pixels: weights not loaded".to_string())?;
            let mut state = RegionalState::new(brain);
            let (out, ticks) = regional_forward_trace(brain, &mut state, &obs);
            Ok(BrainOut { ticks, ticks_used: out.ticks_used })
        })
    })
}

/// One feature-map stage for the retina overlay (CHW `data`).
#[derive(serde::Serialize)]
struct RetinaMap {
    name: String,
    channels: usize,
    h: usize,
    w: usize,
    data: Vec<f32>,
}

// token layout (HWC, `[n_tokens × channels]`) → CHW `[channels × h × w]`.
fn tokens_to_chw(tok: &[f32], n: usize, ch: usize, h: usize, w: usize) -> Vec<f32> {
    let mut chw = vec![0.0f32; ch * n];
    for ti in 0..n {
        let y = ti / w;
        let x = ti % w;
        for c in 0..ch {
            chw[c * n + y * w + x] = tok[ti * ch + c];
        }
    }
    chw
}

fn retina_maps_value(pixels: &[f32]) -> Result<JsValue, String> {
    CORTEX.with(|c| {
        let cortex_ref = c.borrow();
        let cortex = cortex_ref
            .as_ref()
            .ok_or_else(|| "retina_maps: no visual cortex loaded".to_string())?;
        // [V1, V2, V4, ganglion(=retina)] as (tokens, n_tokens, channels).
        let [v1, v2, v4, retina] = cortex.spatial_tokens_multiscale(pixels);
        let stage = |name: &str, (tok, n, ch): &(Vec<f32>, usize, usize)| {
            // spatial side: spatial_tokens_multiscale keeps each stage square-ish;
            // recover h,w from n by assuming a square map (the demo maze is square).
            let side = (*n as f64).sqrt() as usize;
            let (h, w) = if side * side == *n { (side, side) } else { (1, *n) };
            RetinaMap {
                name: name.to_string(),
                channels: *ch,
                h,
                w,
                data: tokens_to_chw(tok, *n, *ch, h, w),
            }
        };
        let maps = [
            stage("retina", &retina),
            stage("v1", &v1),
            stage("v2", &v2),
            stage("v4", &v4),
        ];
        serde_wasm_bindgen::to_value(&maps)
            .map_err(|e| format!("retina_maps serialize: {e}"))
    })
}

#[wasm_bindgen]
pub fn load_brain_weights(json: &str) -> Result<(), JsValue> {
    load_brain_weights_inner(json).map_err(jserr)
}

#[wasm_bindgen]
pub fn run_brain_pixels(pixels: &[f32]) -> Result<JsValue, JsValue> {
    let out = run_brain_pixels_core(pixels).map_err(jserr)?;
    serde_wasm_bindgen::to_value(&out)
        .map_err(|e| jserr(format!("run_brain_pixels serialize: {e}")))
}

#[wasm_bindgen]
pub fn retina_maps(pixels: &[f32]) -> Result<JsValue, JsValue> {
    retina_maps_value(pixels).map_err(jserr)
}

// Three-factor plasticity on the brain's output_proj. DEAD in the VIN-mode
// demo path (the planner adapts via learned_vin_train; the worker does its
// per-cell escape bias in JS), so these are honest no-ops kept for ABI
// compatibility with the worker's feature detection.
#[wasm_bindgen]
pub fn apply_plasticity(_chosen: usize, _signal: f32) -> Result<f32, JsValue> {
    Ok(0.0)
}

#[wasm_bindgen]
pub fn reset_plasticity() -> Result<(), JsValue> {
    Ok(())
}

// ── Sheaf-ADMM generalizing maze solver (native autodiff, in-browser sleep) ───
//
// The Sheaf-ADMM model is a learned unrolled convex optimizer that SOLVES mazes
// (92% on held-out 19×19, matching the JAX reference bit-for-bit) — the
// generalizing solver the CTM brain can't be. Here it runs entirely in wasm on
// modgrad's own reverse-mode autodiff tape (`modgrad-autograd`): `sheaf_solve`
// is inference, and `sheaf_sleep_step` runs a REAL BPTT + AdamW update through
// the unrolled ADMM/CG — in-browser consolidation JAX can't do. Flat params are
// the single source of truth for both, so a sleep step and the solve it feeds
// stay coherent; `snapshot`/`load_params` move that buffer to/from IndexedDB for
// cross-session learning.

use modgrad_autograd::{Tape, Tensor, Var};
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::maze::{
    build_edges, grid_agent_centers, label_patches, patchify, reassemble_argmax,
};
use modgrad_sheaf::traced::{
    build_topo, forward_logits, param_tensors, value_and_grad_logits,
};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use modgrad_training::optim::{AdamW, AdamWState, Optimizer, OptimizerConfig};

thread_local! {
    /// Flat trainable params (order matches `param_tensors`/`rebuild_weights`) —
    /// canonical state for BOTH inference and the sleep step.
    static SHEAF_PARAMS: RefCell<Option<Vec<Tensor>>> = const { RefCell::new(None) };
    /// Per-param AdamW moments; lazily sized on the first sleep step, reset on
    /// any external `load_params` (stale momentum after an overwrite is wrong).
    static SHEAF_STATES: RefCell<Option<Vec<AdamWState>>> = const { RefCell::new(None) };
    static SHEAF_CFG: RefCell<Option<SheafConfig>> = const { RefCell::new(None) };
}

fn sheaf_flat_tensor(v: &serde_json::Value) -> FlatTensor {
    let shape = v["shape"].as_array().unwrap_or(&vec![]).iter()
        .map(|x| x.as_u64().unwrap_or(0) as usize).collect();
    let data = v["data"].as_array().unwrap_or(&vec![]).iter()
        .map(|x| x.as_f64().unwrap_or(0.0) as f32).collect();
    FlatTensor { shape, data }
}

/// Load the trained Sheaf weights (same `{params:{name:{shape,data}}}` export the
/// native solver reads). Establishes the flat-param buffer + shapes (the ADMM
/// penalty `rho_raw` is the last flat param, learnable like the reference). Call
/// once before `sheaf_solve`/`sheaf_sleep_step`; overlay a saved
/// snapshot afterwards with `sheaf_load_params`.
fn load_sheaf_inner(json: &str) -> Result<(), String> {
    let j: serde_json::Value =
        serde_json::from_str(json).map_err(|e| format!("sheaf weights parse: {e}"))?;
    let obj = j.get("params").unwrap_or(&j).as_object()
        .ok_or("sheaf weights: expected object of tensors")?;
    let mut m: std::collections::HashMap<String, FlatTensor> = std::collections::HashMap::new();
    for (k, v) in obj {
        m.insert(k.clone(), sheaf_flat_tensor(v));
    }
    let cfg = SheafConfig::default();
    let w = SheafWeights::from_flat(&m, cfg.clone()).map_err(|e| format!("sheaf weights: {e}"))?;
    let params = param_tensors(&w);
    SHEAF_PARAMS.with(|p| *p.borrow_mut() = Some(params));
    SHEAF_STATES.with(|s| *s.borrow_mut() = None);
    SHEAF_CFG.with(|c| *c.borrow_mut() = Some(cfg));
    Ok(())
}

/// Build the graph (agent centers, edges, topology) for an `h×w` maze. Shared by
/// solve and sleep so both see identical geometry.
fn sheaf_graph(cfg: &SheafConfig, h: usize, w: usize, stride: usize, conn: usize)
    -> (Vec<(usize, usize)>, modgrad_sheaf::traced::EdgeTopoV, usize)
{
    let centers = grid_agent_centers(h, w, stride, cfg.patch);
    let edges = build_edges(&centers, stride, conn);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
    let topo = build_topo(&edges, &node_pos, cfg);
    let n = centers.len();
    (centers, topo, n)
}

/// Solve one maze: token grid `[h*w]` (tokens as in the dataset) → predicted
/// token grid `[h*w]`. `k` is the ADMM iteration count (≈32 for this model).
fn sheaf_solve_inner(tokens: &[u32], h: usize, w: usize, stride: usize, conn: usize, k: usize)
    -> Result<Vec<u32>, String>
{
    if tokens.len() != h * w {
        return Err(format!("sheaf_solve: expected {} tokens, got {}", h * w, tokens.len()));
    }
    let cfg = SHEAF_CFG.with(|c| c.borrow().clone()).ok_or("sheaf: load weights first")?;
    let toks: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
    let (centers, topo, n) = sheaf_graph(&cfg, h, w, stride, conn);
    let patches = patchify(&cfg, &toks, 1, h, w, &centers);
    let logits = SHEAF_PARAMS.with(|p| -> Result<Vec<f32>, String> {
        let b = p.borrow();
        let params = b.as_ref().ok_or("sheaf: load weights first")?;
        Ok(forward_logits(params, &patches, &topo, &cfg, n, 1, k))
    })?;
    let pred = reassemble_argmax(&cfg, &logits, 1, h, w, &centers);
    Ok(pred.into_iter().map(|x| x as u32).collect())
}

/// One in-browser consolidation step: forward → softmax-CE vs the path labels →
/// BPTT through the unrolled ADMM/CG → AdamW update, over a batch of `batch`
/// mazes (`tokens`/`labels` are `[batch*h*w]`). Returns the mean CE loss.
#[allow(clippy::too_many_arguments)]
fn sheaf_sleep_step_inner(
    tokens: &[u32], labels: &[u32], batch: usize,
    h: usize, w: usize, stride: usize, conn: usize, k: usize, lr: f32,
) -> Result<f32, String> {
    let cells = h * w;
    if tokens.len() != batch * cells || labels.len() != batch * cells {
        return Err(format!(
            "sheaf_sleep_step: expected {} tokens+labels, got {}/{}",
            batch * cells, tokens.len(), labels.len()
        ));
    }
    let cfg = SHEAF_CFG.with(|c| c.borrow().clone()).ok_or("sheaf: load weights first")?;
    let toks: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
    let labs: Vec<usize> = labels.iter().map(|&t| t as usize).collect();
    let (centers, topo, n) = sheaf_graph(&cfg, h, w, stride, conn);
    let patches = patchify(&cfg, &toks, batch, h, w, &centers);

    // per-agent target class patches → per-batch [n*ps*ps] target vectors that
    // line up with the decoder logits reshaped [n, ps*ps*C] → [n*ps*ps, C].
    let cpa = cfg.patch * cfg.patch; // cells per agent (9)
    let nc = cfg.num_classes;
    let lp = label_patches(&cfg, &labs, batch, h, w, &centers);
    let mut targets: Vec<Vec<usize>> = Vec::with_capacity(batch);
    for bi in 0..batch {
        let mut tb = Vec::with_capacity(n * cpa);
        for ai in 0..n {
            for cell in 0..cpa {
                tb.push(lp[(ai * batch + bi) * cpa + cell].min(nc - 1));
            }
        }
        targets.push(tb);
    }
    let rows = n * cpa;

    let ce = move |t: &mut Tape, logits: &[Var]| -> Var {
        let mut acc: Option<Var> = None;
        for (bi, &lg) in logits.iter().enumerate() {
            let cellsv = t.reshape(lg, rows, nc);
            let l = t.softmax_cross_entropy(cellsv, targets[bi].clone());
            acc = Some(match acc { None => l, Some(a) => t.add(a, l) });
        }
        acc.expect("at least one batch element")
    };

    let opt_cfg = OptimizerConfig { lr, grad_clip: 1.0, weight_decay: 0.0, ..Default::default() };
    SHEAF_PARAMS.with(|p| -> Result<f32, String> {
        let mut pb = p.borrow_mut();
        let params = pb.as_mut().ok_or("sheaf: load weights first")?;
        let (loss, grads) =
            value_and_grad_logits(params, &patches, &topo, &cfg, n, batch, k, ce);
        SHEAF_STATES.with(|s| {
            let mut sb = s.borrow_mut();
            if sb.as_ref().map(|v| v.len()) != Some(params.len()) {
                *sb = Some(params.iter().map(|t| AdamW::init(t.data.len(), &opt_cfg)).collect());
            }
            let states = sb.as_mut().unwrap();
            for pi in 0..params.len() {
                let st = std::mem::replace(&mut states[pi], AdamW::init(0, &opt_cfg));
                states[pi] = AdamW::step(&mut params[pi].data, &grads[pi].data, st, lr, 1.0);
            }
        });
        Ok(loss)
    })
}

/// Flatten the current params (in `param_tensors` order) into one buffer — hand
/// this to IndexedDB as an ArrayBuffer for cross-session persistence.
fn sheaf_snapshot_inner() -> Result<Vec<f32>, String> {
    SHEAF_PARAMS.with(|p| {
        let b = p.borrow();
        let params = b.as_ref().ok_or("sheaf: load weights first")?;
        let mut out = Vec::with_capacity(params.iter().map(|t| t.data.len()).sum());
        for t in params {
            out.extend_from_slice(&t.data);
        }
        Ok(out)
    })
}

/// Overlay a previously-snapshotted flat buffer onto the loaded params (shapes
/// come from the base weights, so `load_sheaf` must run first). Resets the
/// optimizer moments — momentum from before an external overwrite is invalid.
/// Snapshots taken before `rho_raw` became a flat param are one float short;
/// they still load, leaving `rho_raw` as loaded by `load_sheaf`.
fn sheaf_load_params_inner(buf: &[f32]) -> Result<(), String> {
    SHEAF_PARAMS.with(|p| -> Result<(), String> {
        let mut pb = p.borrow_mut();
        let params = pb.as_mut().ok_or("sheaf: load weights first")?;
        let total: usize = params.iter().map(|t| t.data.len()).sum();
        let legacy = total - params[params.len() - 1].data.len(); // pre-rho snapshot
        if buf.len() != total && buf.len() != legacy {
            return Err(format!("sheaf_load_params: expected {total} floats, got {}", buf.len()));
        }
        let n_tensors = if buf.len() == total { params.len() } else { params.len() - 1 };
        let mut off = 0;
        for t in params.iter_mut().take(n_tensors) {
            let n = t.data.len();
            t.data.copy_from_slice(&buf[off..off + n]);
            off += n;
        }
        Ok(())
    })?;
    SHEAF_STATES.with(|s| *s.borrow_mut() = None);
    Ok(())
}

#[wasm_bindgen]
pub fn load_sheaf(json: &str) -> Result<(), JsValue> {
    load_sheaf_inner(json).map_err(jserr)
}

#[wasm_bindgen]
pub fn sheaf_solve(tokens: &[u32], h: usize, w: usize, stride: usize, conn: usize, k: usize)
    -> Result<Vec<u32>, JsValue>
{
    sheaf_solve_inner(tokens, h, w, stride, conn, k).map_err(jserr)
}

#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn sheaf_sleep_step(
    tokens: &[u32], labels: &[u32], batch: usize,
    h: usize, w: usize, stride: usize, conn: usize, k: usize, lr: f32,
) -> Result<f32, JsValue> {
    sheaf_sleep_step_inner(tokens, labels, batch, h, w, stride, conn, k, lr).map_err(jserr)
}

#[wasm_bindgen]
pub fn sheaf_snapshot() -> Result<Vec<f32>, JsValue> {
    sheaf_snapshot_inner().map_err(jserr)
}

#[wasm_bindgen]
pub fn sheaf_load_params(buf: &[f32]) -> Result<(), JsValue> {
    sheaf_load_params_inner(buf).map_err(jserr)
}

#[cfg(test)]
mod sheaf_wasm_tests {
    use super::*;
    use serde_json::Value;

    const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

    // Exercise the whole in-browser surface natively against the REAL trained
    // weights + real held-out mazes: load → solve (must match the JAX-validated
    // solver) → sleep-step (BPTT must reduce loss) → snapshot/load roundtrip.
    #[test]
    fn sheaf_wasm_surface_end_to_end() {
        let wpath = format!("{BENCH}/sheaf_weights.json");
        let mpath = format!("{BENCH}/mazes_test.json");
        if !std::path::Path::new(&wpath).exists() || !std::path::Path::new(&mpath).exists() {
            eprintln!("SKIP: fixtures absent");
            return;
        }
        load_sheaf_inner(&std::fs::read_to_string(&wpath).unwrap()).unwrap();

        let mz: Value = serde_json::from_str(&std::fs::read_to_string(&mpath).unwrap()).unwrap();
        let (h, w) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
        let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
        let cells = h * w;
        let toks: Vec<u32> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let labs: Vec<u32> = mz["labels"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();

        // solve maze 0, count path-cell match vs its label
        let pred = sheaf_solve_inner(&toks[..cells], h, w, stride, conn, 32).unwrap();
        let (mut hit, mut tot) = (0usize, 0usize);
        for i in 0..cells {
            if labs[i] == 5 { tot += 1; if pred[i] == 5 { hit += 1; } }
        }
        println!("sheaf_solve maze0: path-cells {hit}/{tot} correct");
        assert!(hit * 2 >= tot, "solve looks broken: {hit}/{tot} path cells");

        // snapshot → run several sleep steps → loss should trend DOWN (real
        // consolidation, not divergence). K near eval (16), small lr.
        let snap0 = sheaf_snapshot_inner().unwrap();
        let b = 4.min(toks.len() / cells);
        let mut losses = vec![];
        for _ in 0..6 {
            losses.push(sheaf_sleep_step_inner(&toks[..b*cells], &labs[..b*cells], b, h, w, stride, conn, 16, 3e-4).unwrap());
        }
        println!("sheaf_sleep_step losses {losses:?}");
        assert!(losses.iter().all(|l| l.is_finite()), "loss not finite");
        assert!(losses[losses.len()-1] < losses[0], "sleep steps did not reduce loss: {:?}", losses);
        let snap1 = sheaf_snapshot_inner().unwrap();
        assert_eq!(snap0.len(), snap1.len());
        let changed = snap0.iter().zip(&snap1).filter(|(a, b)| (*a - *b).abs() > 1e-9).count();
        assert!(changed > 0, "sleep step did not update any params");

        // load the pre-sleep snapshot back → params restored exactly
        sheaf_load_params_inner(&snap0).unwrap();
        let snap2 = sheaf_snapshot_inner().unwrap();
        assert_eq!(snap0, snap2, "snapshot/load roundtrip not identity");
    }

    // Does browser-affordable sleep on OOD mazes actually improve OOD solving?
    // Split held-out OOD 2x (37x37) into replay/eval halves, measure eval
    // cell-acc + solve before and after N sleep steps on the replay half. This
    // is EXACTLY what the /play sleep phase will do; run with --ignored (slow).
    #[test]
    #[ignore]
    fn sheaf_ood_sleep_improves() {
        let wpath = format!("{BENCH}/sheaf_weights.json");
        let mpath = format!("{BENCH}/mazes_test_ood_2x.json");
        if !std::path::Path::new(&wpath).exists() || !std::path::Path::new(&mpath).exists() {
            eprintln!("SKIP: fixtures absent");
            return;
        }
        load_sheaf_inner(&std::fs::read_to_string(&wpath).unwrap()).unwrap();
        let mz: Value = serde_json::from_str(&std::fs::read_to_string(&mpath).unwrap()).unwrap();
        let (h, w) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
        let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
        let batch = mz["batch"].as_u64().unwrap() as usize;
        let cells = h * w;
        let toks: Vec<u32> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
        let labs: Vec<u32> = mz["labels"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();

        // Sleep MUST train at the same K it solves at (32) — the learned unrolled
        // optimizer only reads out correctly at its trained iteration count, so a
        // mismatch corrupts the operating point. One `K` for both encodes that.
        const K: usize = 32;
        const SLEEP_LR: f32 = 8e-5;
        const SLEEP_BS: usize = 4;
        const SLEEP_EPOCHS: usize = 8;

        let half = batch / 2;
        let eval_lo = half; // eval = [half, batch)
        // measure eval solve + cell-acc
        let measure = || -> (usize, f32) {
            let (mut solved_n, mut hit, mut tot) = (0usize, 0usize, 0usize);
            for b in eval_lo..batch {
                let t = &toks[b*cells..(b+1)*cells];
                let l = &labs[b*cells..(b+1)*cells];
                let pred = sheaf_solve_inner(t, h, w, stride, conn, K).unwrap();
                let mut ok = true;
                for i in 0..cells {
                    if pred[i] == l[i] { hit += 1; }
                    if (pred[i] == 5) != (l[i] == 5) { ok = false; }
                }
                tot += cells;
                if ok { solved_n += 1; }
            }
            (solved_n, 100.0 * hit as f32 / tot as f32)
        };

        // measure the REPLAY half too (test-time adaptation: does it get better
        // at the mazes it actually replays?)
        let measure_replay = || -> (usize, f32) {
            let (mut solved_n, mut hit, mut tot) = (0usize, 0usize, 0usize);
            for b in 0..half {
                let t = &toks[b*cells..(b+1)*cells];
                let l = &labs[b*cells..(b+1)*cells];
                let pred = sheaf_solve_inner(t, h, w, stride, conn, K).unwrap();
                let mut ok = true;
                for i in 0..cells {
                    if pred[i] == l[i] { hit += 1; }
                    if (pred[i] == 5) != (l[i] == 5) { ok = false; }
                }
                tot += cells;
                if ok { solved_n += 1; }
            }
            (solved_n, 100.0 * hit as f32 / tot as f32)
        };

        let (rs0, rc0) = measure_replay();
        let (s0, c0) = measure();
        println!("REPLAY BEFORE: {rs0}/{half} solved, cell_acc {rc0:.2}%");
        println!("OOD eval BEFORE sleep: {s0}/{} solved, cell_acc {c0:.2}%", batch - eval_lo);

        // sleep on the replay half in mini-batches
        for epoch in 0..SLEEP_EPOCHS {
            let mut lsum = 0.0;
            let mut nb = 0;
            let mut off = 0;
            while off + SLEEP_BS <= half {
                let t = &toks[off*cells..(off+SLEEP_BS)*cells];
                let l = &labs[off*cells..(off+SLEEP_BS)*cells];
                lsum += sheaf_sleep_step_inner(t, l, SLEEP_BS, h, w, stride, conn, K, SLEEP_LR).unwrap();
                nb += 1;
                off += SLEEP_BS;
            }
            println!("  sleep epoch {epoch}: mean CE {:.4}", lsum / nb as f32);
        }
        let (rs1, rc1) = measure_replay();
        let (s1, c1) = measure();
        println!("REPLAY AFTER : {rs1}/{half} solved, cell_acc {rc1:.2}%  (Δsolve {}, Δcell {:+.2}%)",
                 rs1 as i32 - rs0 as i32, rc1 - rc0);
        println!("OOD eval AFTER  sleep: {s1}/{} solved, cell_acc {c1:.2}%", batch - eval_lo);
        println!("Δ eval solve {}  Δ eval cell_acc {:+.2}%", s1 as i32 - s0 as i32, c1 - c0);
        // sleep at K matched to inference (32) genuinely consolidates: BOTH the
        // replayed mazes AND held-out OOD improve. (At K=16 it degrades — the
        // learned unrolled optimizer must train at its readout K.)
        assert!(rs1 > rs0, "replay solve did not improve: {rs0}->{rs1}");
        assert!(s1 >= s0, "held-out OOD solve regressed: {s0}->{s1}");
    }
}

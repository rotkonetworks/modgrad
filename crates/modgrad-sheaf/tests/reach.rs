//! REACH-PROOF (Phase 1 — the disease, on the REAL learned operator).
//!
//! The Sheaf's consensus is the z-update: CG(`cg_iters`, default 5) on the SPD
//! system M = γL + ρI, where L is the trained sheaf Laplacian. That's the ONLY
//! step that moves information between agents. Question: does it actually reach
//! across the graph? We inject a unit impulse at one corner agent, solve M z = e
//! with CG-k, and read how much lands at the OPPOSITE corner — the graph
//! diameter. We compare the model's k=5 against converged (k=200), on the
//! in-dist grid vs the OOD-4x grid.
//!
//! If CG-5 leaves the far corner ≈ 0 on the big grid while converged CG reaches
//! it, that's the coordination horizon ON THE REAL OPERATOR — deterministic, no
//! training, no noisy solve-rate. It's the thing multigrid (pooling) fixes, and
//! measuring it is the honest first half of "is the new architecture better."
//!
//! SKIPs if the checkpoint isn't exported.

use std::collections::HashMap;

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::forward::{encode, forward};
use modgrad_sheaf::geometry::{build_edge_topo, Geometry, LoraFactors};
use modgrad_sheaf::maze::{build_edges, grid_agent_centers, patchify};
use modgrad_sheaf::weights::{FlatTensor, SheafWeights};
use serde_json::Value;

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn tensor(v: &Value) -> FlatTensor {
    FlatTensor {
        shape: v["shape"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect(),
        data: v["data"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect(),
    }
}

fn load_weights() -> Option<(SheafWeights, SheafConfig)> {
    let weights = std::env::var("MG_WEIGHTS").unwrap_or_else(|_| format!("{BENCH}/sheaf_weights.json"));
    if !std::path::Path::new(&weights).exists() {
        eprintln!("SKIP: {weights} not present (export the checkpoint first)");
        return None;
    }
    let j: Value = serde_json::from_str(&std::fs::read_to_string(&weights).unwrap()).unwrap();
    let mut m: HashMap<String, FlatTensor> = HashMap::new();
    for (k, v) in j.get("params").unwrap_or(&j).as_object().unwrap() {
        m.insert(k.clone(), tensor(v));
    }
    let cfg = SheafConfig::default();
    Some((SheafWeights::from_flat(&m, cfg.clone()).expect("load sheaf weights"), cfg))
}

#[allow(clippy::type_complexity)]
fn load_split(cfg: &SheafConfig, split: &str) -> Option<(usize, Vec<(usize, usize)>, Vec<(f32, f32)>, Vec<f32>, usize)> {
    let path = format!("{BENCH}/mazes_{split}.json");
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let mz: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
    let (h, w_) = (mz["h"].as_u64().unwrap() as usize, mz["w"].as_u64().unwrap() as usize);
    let (stride, conn) = (mz["stride"].as_u64().unwrap() as usize, mz["connectivity"].as_u64().unwrap() as usize);
    let batch = mz["batch"].as_u64().unwrap() as usize;
    let tokens: Vec<usize> = mz["tokens"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
    let centers = grid_agent_centers(h, w_, stride, cfg.patch);
    let edges = build_edges(&centers, stride, conn);
    let node_pos: Vec<(f32, f32)> = centers.iter().map(|&(r, c)| (r as f32, c as f32)).collect();
    let patches = patchify(cfg, &tokens, batch, h, w_, &centers);
    Some((centers.len(), edges, node_pos, patches, batch))
}

fn softplus(x: f32) -> f32 { (1.0 + x.exp()).ln() }
fn inv_softplus(y: f32) -> f32 { (y.exp() - 1.0).ln() }
fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }
fn bnorm(z: &[f32], agent: usize, dv: usize) -> f32 {
    dot(&z[agent * dv..(agent + 1) * dv], &z[agent * dv..(agent + 1) * dv]).sqrt()
}

/// CG on M z = b from z = 0, `iters` iterations.
fn cg(matvec: impl Fn(&[f32]) -> Vec<f32>, b: &[f32], iters: usize) -> Vec<f32> {
    let n = b.len();
    let mut x = vec![0.0f32; n];
    let mut r = b.to_vec();
    let mut p = r.clone();
    let mut rtr = dot(&r, &r);
    for _ in 0..iters {
        let ap = matvec(&p);
        let alpha = rtr / (dot(&p, &ap) + 1e-12);
        for i in 0..n {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
        }
        let rtr_new = dot(&r, &r);
        let beta = rtr_new / (rtr + 1e-12);
        for i in 0..n {
            p[i] = r[i] + beta * p[i];
        }
        rtr = rtr_new;
    }
    x
}

#[test]
fn reach_deficit_on_real_operator() {
    let Some((w, cfg)) = load_weights() else { return };
    let dv = cfg.d_v;
    let rho = softplus(w.rho_raw + inv_softplus(cfg.rho_init));
    let ks = [5usize, 20, 50, 200];

    println!("\nz-update reach = ‖z(far corner)‖ / ‖z(source corner)‖  (M = γL+ρI, CG-k, real ckpt)");
    println!("model uses cg_iters = {}", cfg.cg_iters);
    println!("{:<14} {:>7} {:>8}   {}", "split", "agents", "diam", "reach @ k = [5, 20, 50, 200]");
    println!("{}", "-".repeat(74));

    for split in ["test", "test_ood_4x"] {
        let Some((n_agents, edges, node_pos, patches, batch)) = load_split(&cfg, split) else {
            println!("{split:<14}  (not present)");
            continue;
        };
        let topo = build_edge_topo(&edges, &node_pos, cfg.num_directions);
        let enc = encode(&w, &patches, n_agents, batch, 0);
        let lora = LoraFactors { a: &enc.a, b: &enc.b };
        let geom = Geometry { cfg: &cfg, rm: &w.rm, topo: &topo, lora: &lora };
        let matvec = |v: &[f32]| -> Vec<f32> {
            let lv = geom.laplacian_apply(v, n_agents);
            (0..v.len()).map(|i| cfg.gamma * lv[i] + rho * v[i]).collect()
        };

        // Opposite corners = the graph diameter.
        let src = (0..n_agents).min_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let dst = (0..n_agents).max_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let diam = (node_pos[dst].0 - node_pos[src].0).abs() + (node_pos[dst].1 - node_pos[src].1).abs();

        let mut b = vec![0.0f32; n_agents * dv];
        b[src * dv] = 1.0; // unit impulse, channel 0

        let reaches: Vec<f32> = ks.iter().map(|&k| {
            let z = cg(&matvec, &b, k);
            let s = bnorm(&z, src, dv);
            if s > 0.0 { bnorm(&z, dst, dv) / s } else { 0.0 }
        }).collect();

        let cells: Vec<String> = reaches.iter().map(|r| format!("{r:.4}")).collect();
        println!("{split:<14} {n_agents:>7} {diam:>8.0}   [{}]", cells.join(", "));
    }
}

/// CORRECTED reach-proof: the FULL ADMM loop, not one z-update. Perturb the
/// source corner's input patch, run the real encode→K-sweep→decode for varying
/// K, and measure how much the change reaches the far corner in the final x.
/// This locates the coordination horizon in K (the outer sweeps), which is
/// where the Sheaf's global propagation actually happens (the z-update is local).
#[test]
fn reach_vs_k_full_admm() {
    let Some((w, cfg)) = load_weights() else { return };
    let dv = cfg.d_v;
    let ks = [5usize, 16, 32, 64, 140];

    println!("\nFULL-ADMM reach = ‖Δx(far corner)‖ / ‖Δx(source corner)‖  from a localized input perturbation");
    println!("(model trains at K≈32)");
    println!("{:<14} {:>7} {:>6}   reach @ K = {:?}", "split", "agents", "diam", ks);
    println!("{}", "-".repeat(74));

    for split in ["test", "test_ood_4x"] {
        let Some((n_agents, edges, node_pos, patches, batch)) = load_split(&cfg, split) else {
            println!("{split:<14}  (not present)");
            continue;
        };
        let src = (0..n_agents).min_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let dst = (0..n_agents).max_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let diam = (node_pos[dst].0 - node_pos[src].0).abs() + (node_pos[dst].1 - node_pos[src].1).abs();

        // Perturb only the source agent's patch, batch element 0.
        let plen = patches.len() / (n_agents * batch);
        let mut pert = patches.clone();
        let base = (src * batch) * plen;
        for i in 0..plen {
            pert[base + i] += 1.0;
        }

        let dx_at = |b0: &[f32], b1: &[f32], agent: usize| -> f32 {
            (0..dv).map(|d| {
                let idx = (agent * batch) * dv + d;
                let diff = b1[idx] - b0[idx];
                diff * diff
            }).sum::<f32>().sqrt()
        };

        let cells: Vec<String> = ks.iter().map(|&k| {
            let b0 = forward(&w, &patches, &edges, &node_pos, n_agents, batch, k).final_x;
            let b1 = forward(&w, &pert, &edges, &node_pos, n_agents, batch, k).final_x;
            let s = dx_at(&b0, &b1, src);
            let t = dx_at(&b0, &b1, dst);
            let r = if s > 0.0 { t / s } else { 0.0 };
            format!("{r:.4}")
        }).collect();

        println!("{split:<14} {n_agents:>7} {diam:>6.0}   [{}]", cells.join(", "));
    }
}

fn soft_threshold(t: f32, k: f32) -> f32 {
    t.signum() * (t.abs() - k).max(0.0)
}

/// Map each coordinate value to its rank among distinct sorted values (grid index).
fn grid_index(vals: &[f32]) -> Vec<usize> {
    let mut uniq = vals.to_vec();
    uniq.sort_by(|a, b| a.partial_cmp(b).unwrap());
    uniq.dedup_by(|a, b| (*a - *b).abs() < 1e-3);
    vals.iter().map(|v| uniq.iter().position(|u| (u - v).abs() < 1e-3).unwrap()).collect()
}

/// COARSE-PATHWAY PROTOTYPE (two-level, on the FROZEN operator, no learned coarse
/// weights). Each outer sweep: pool agents into coarse blocks, diffuse on the
/// coarse grid (global mixing in few hops), prolong the globally-mixed component
/// back onto the fine agents. Re-runs the reach-vs-K measurement with vs without
/// this pathway. If OOD reach jumps off ~0, multi-scale structurally restores
/// reach on the real operator — the last gate-free piece before a retrain.
#[test]
fn coarse_pathway_reach() {
    let Some((w, cfg)) = load_weights() else { return };
    let dv = cfg.d_v;
    let rho = softplus(w.rho_raw + inv_softplus(cfg.rho_init));
    let ks = [5usize, 16, 32, 64, 140];
    let splits_env = std::env::var("MG_REACH_SPLITS").unwrap_or_else(|_| "test,test_ood_4x".into());

    println!("\nCOARSE-PATHWAY reach = ‖Δx(far)‖/‖Δx(src)‖   flat vs +coarse   (real ckpt, frozen)");
    println!("{}", "-".repeat(74));

    for split in splits_env.split(',') {
        let Some((n_agents, edges, node_pos, patches, batch)) = load_split(&cfg, split) else {
            println!("{split}: not present");
            continue;
        };
        let topo = build_edge_topo(&edges, &node_pos, cfg.num_directions);

        // Coarse structure: block each agent by (row/bf, col/bf); coarse 4-neighbours.
        let ri = grid_index(&node_pos.iter().map(|p| p.0).collect::<Vec<_>>());
        let ci = grid_index(&node_pos.iter().map(|p| p.1).collect::<Vec<_>>());
        let (nr, nc) = (*ri.iter().max().unwrap() + 1, *ci.iter().max().unwrap() + 1);
        let bf = 4usize;
        let (ncr, ncc) = (nr.div_ceil(bf), nc.div_ceil(bf));
        let n_blocks = ncr * ncc;
        let block_of: Vec<usize> = (0..n_agents).map(|a| (ri[a] / bf) * ncc + (ci[a] / bf)).collect();
        let mut members: Vec<Vec<usize>> = vec![vec![]; n_blocks];
        for a in 0..n_agents { members[block_of[a]].push(a); }
        let mut cneigh: Vec<Vec<usize>> = vec![vec![]; n_blocks];
        for br in 0..ncr {
            for bc in 0..ncc {
                let id = br * ncc + bc;
                if br > 0 { cneigh[id].push((br - 1) * ncc + bc); }
                if br + 1 < ncr { cneigh[id].push((br + 1) * ncc + bc); }
                if bc > 0 { cneigh[id].push(br * ncc + bc - 1); }
                if bc + 1 < ncc { cneigh[id].push(br * ncc + bc + 1); }
            }
        }
        let t_diffuse = ncr + ncc; // ~coarse diameter -> global mixing
        let (beta, wj) = (0.5f32, 2.0f32 / 3.0);

        let coarse_correct = |z: &mut [f32]| {
            let mut cpool = vec![0.0f32; n_blocks * dv];
            for b in 0..n_blocks {
                let m = members[b].len().max(1) as f32;
                for &a in &members[b] { for ch in 0..dv { cpool[b * dv + ch] += z[a * dv + ch]; } }
                for ch in 0..dv { cpool[b * dv + ch] /= m; }
            }
            let mut c = cpool.clone();
            for _ in 0..t_diffuse {
                let mut cn = c.clone();
                for b in 0..n_blocks {
                    if cneigh[b].is_empty() { continue; }
                    for ch in 0..dv {
                        let s: f32 = cneigh[b].iter().map(|&nb| c[nb * dv + ch]).sum();
                        cn[b * dv + ch] = (1.0 - wj) * c[b * dv + ch] + wj * (s / cneigh[b].len() as f32);
                    }
                }
                c = cn;
            }
            for b in 0..n_blocks {
                for &a in &members[b] {
                    for ch in 0..dv { z[a * dv + ch] += beta * (c[b * dv + ch] - cpool[b * dv + ch]); }
                }
            }
        };

        let run = |patch_src: &[f32], multiscale: bool| -> Vec<Vec<f32>> {
            let enc = encode(&w, patch_src, n_agents, batch, 0);
            let lora = LoraFactors { a: &enc.a, b: &enc.b };
            let geom = Geometry { cfg: &cfg, rm: &w.rm, topo: &topo, lora: &lora };
            let matvec = |v: &[f32]| -> Vec<f32> {
                let lv = geom.laplacian_apply(v, n_agents);
                (0..v.len()).map(|i| cfg.gamma * lv[i] + rho * v[i]).collect()
            };
            let mut z: Vec<f32> = enc.h.iter().flatten().copied().collect();
            let mut x = z.clone();
            let mut y = vec![0.0f32; n_agents * dv];
            let mut snaps = vec![];
            for k in 1..=*ks.last().unwrap() {
                for n in 0..n_agents {
                    for d in 0..dv {
                        let idx = n * dv + d;
                        let a = enc.q_diag[n][d] + rho;
                        let t = (rho * (z[idx] - y[idx]) - enc.q[n][d]) / a;
                        x[idx] = soft_threshold(t, enc.l1[n][d] / a).clamp(0.0, enc.upper[n][d]);
                    }
                }
                let z_target: Vec<f32> = (0..x.len()).map(|i| x[i] + y[i]).collect();
                let b: Vec<f32> = z_target.iter().map(|&v| rho * v).collect();
                z = cg(&matvec, &b, cfg.cg_iters); // note: from 0-init (probe)
                let _ = &z_target;
                if multiscale { coarse_correct(&mut z); }
                for i in 0..y.len() { y[i] += x[i] - z[i]; }
                if ks.contains(&k) { snaps.push(x.clone()); }
            }
            snaps
        };

        // corners + perturbed patch
        let src = (0..n_agents).min_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let dst = (0..n_agents).max_by(|&a, &b| (node_pos[a].0 + node_pos[a].1).partial_cmp(&(node_pos[b].0 + node_pos[b].1)).unwrap()).unwrap();
        let plen = patches.len() / (n_agents * batch);
        let mut pert = patches.clone();
        for i in 0..plen { pert[(src * batch) * plen + i] += 1.0; }

        // Report both the ratio AND absolute far-corner signal (the ratio can be
        // confounded if the coarse pathway also lifts the source's own block).
        let metrics = |b0: &[Vec<f32>], b1: &[Vec<f32>]| -> (Vec<String>, Vec<String>) {
            let mut ratio = vec![];
            let mut absdst = vec![];
            for ki in 0..ks.len() {
                let d = |ag: usize| (0..dv).map(|c| { let df = b1[ki][ag * dv + c] - b0[ki][ag * dv + c]; df * df }).sum::<f32>().sqrt();
                let (s, t) = (d(src), d(dst));
                ratio.push(format!("{:.4}", if s > 0.0 { t / s } else { 0.0 }));
                absdst.push(format!("{t:.2e}"));
            }
            (ratio, absdst)
        };

        let (fr, fa) = metrics(&run(&patches, false), &run(&pert, false));
        let (mr, ma) = metrics(&run(&patches, true), &run(&pert, true));
        println!("{split} ({n_agents} agents, coarse {ncr}x{ncc}), K={ks:?}");
        println!("   flat    ratio [{}]  |Δx(far)| [{}]", fr.join(", "), fa.join(", "));
        println!("   +coarse ratio [{}]  |Δx(far)| [{}]", mr.join(", "), ma.join(", "));
    }
}

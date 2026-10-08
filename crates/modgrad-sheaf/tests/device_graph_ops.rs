//! The Sheaf graph ops ported to `modgrad-device` (gather rows, scatter-add
//! rows, batched mat-vec, + backward) must match the tape's `GatherRows` /
//! `ScatterRows` / `BmvMm` nodes — forward values and VJPs — on the real maze
//! edge topology, batched across mazes with `fused::batched_indices`.
//!
//! Default build: dispatched through the registry to the CPU backend (exact).
//! `--features rocm`: additionally runs the device-resident kernels and
//! compares at rel ≤ 1e-5 (scatter uses float atomics → order-nondeterministic).

use modgrad_autograd::{Tape, Tensor};
use modgrad_device::backend::ops as dops;
use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::fused::batched_indices;
use modgrad_sheaf::train::{MazeGraph, Rng};

fn rel(a: &[f32], b: &[f32]) -> f32 {
    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
    (num.sqrt() / den.sqrt().max(1e-12)) as f32
}

fn randv(rng: &mut Rng, n: usize) -> Vec<f32> {
    (0..n).map(|_| rng.normal()).collect()
}

struct Case {
    n: usize,  // rows of the node tensor (batch · agents)
    e: usize,  // rows of the edge tensor (batch · edges)
    idx: Vec<u32>,
    x: Vec<f32>,     // [n, d]
    src: Vec<f32>,   // [e, d]
    bx: Vec<f32>,    // [e, k]
    bw: Vec<f32>,    // [e, m, k]
    g_gather: Vec<f32>,  // [e, d]
    g_scatter: Vec<f32>, // [n, d]
    g_bmv: Vec<f32>,     // [e, m]
}

const D: usize = 10;
const M: usize = 5;
const K: usize = 10;

fn case() -> Case {
    let cfg = SheafConfig::default();
    let g = MazeGraph::build(&cfg, 19, 19, 2, 8);
    let batch = 6;
    let us: Vec<usize> = g.edges.iter().map(|&(u, _)| u).collect();
    let idx = batched_indices(&us, g.n_agents, batch);
    let (n, e) = (batch * g.n_agents, idx.len());
    let mut rng = Rng::new(11);
    Case {
        n,
        e,
        idx,
        x: randv(&mut rng, n * D),
        src: randv(&mut rng, e * D),
        bx: randv(&mut rng, e * K),
        bw: randv(&mut rng, e * M * K),
        g_gather: randv(&mut rng, e * D),
        g_scatter: randv(&mut rng, n * D),
        g_bmv: randv(&mut rng, e * M),
    }
}

/// Tape reference: (gather out, d gather/dx), (scatter out, d scatter/dsrc),
/// (bmv out, dx, dw).
#[allow(clippy::type_complexity)]
fn tape_ref(c: &Case) -> ((Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>), (Vec<f32>, Vec<f32>, Vec<f32>)) {
    let idx: Vec<usize> = c.idx.iter().map(|&i| i as usize).collect();
    let mut t = Tape::new();
    let x = t.leaf(Tensor::from_slice(&c.x, c.n, D));
    let o = t.gather_rows(x, idx.clone());
    let gather_out = t.val(o).data.clone();
    let gx = t.backward_seeded(o, &c.g_gather).get(x).data.clone();

    let mut t = Tape::new();
    let s = t.leaf(Tensor::from_slice(&c.src, c.e, D));
    let o = t.scatter_add_rows(s, idx, c.n);
    let scatter_out = t.val(o).data.clone();
    let gs = t.backward_seeded(o, &c.g_scatter).get(s).data.clone();

    let mut t = Tape::new();
    let bx = t.leaf(Tensor::from_slice(&c.bx, c.e, K));
    let bw = t.leaf(Tensor::from_slice(&c.bw, c.e, M * K));
    let o = t.bmv_mm(bx, bw, M, K);
    let bmv_out = t.val(o).data.clone();
    let gr = t.backward_seeded(o, &c.g_bmv);
    ((gather_out, gx), (scatter_out, gs), (bmv_out, gr.get(bx).data.clone(), gr.get(bw).data.clone()))
}

#[test]
fn batched_indices_equal_per_maze_concat() {
    let cfg = SheafConfig::default();
    let g = MazeGraph::build(&cfg, 19, 19, 2, 8);
    let us: Vec<usize> = g.edges.iter().map(|&(u, _)| u).collect();
    let batch = 3;
    let mut rng = Rng::new(5);
    let x = randv(&mut rng, batch * g.n_agents * D);
    let bi = batched_indices(&us, g.n_agents, batch);
    let mut batched = vec![0.0f32; bi.len() * D];
    dops::gather_rows(&x, &bi, &mut batched, bi.len(), D).unwrap();
    let mut concat = Vec::new();
    for b in 0..batch {
        let xb = &x[b * g.n_agents * D..(b + 1) * g.n_agents * D];
        let ii: Vec<u32> = us.iter().map(|&u| u as u32).collect();
        let mut o = vec![0.0f32; ii.len() * D];
        dops::gather_rows(xb, &ii, &mut o, ii.len(), D).unwrap();
        concat.extend(o);
    }
    assert_eq!(batched, concat);
}

#[test]
fn registry_graph_ops_match_tape() {
    let c = case();
    let ((go, gx), (so, gs), (bo, bdx, bdw)) = tape_ref(&c);

    let mut out = vec![0.0f32; c.e * D];
    dops::gather_rows(&c.x, &c.idx, &mut out, c.e, D).unwrap();
    assert_eq!(out, go, "gather forward");
    let mut dx = vec![0.0f32; c.n * D];
    dops::scatter_add_rows(&c.g_gather, &c.idx, &mut dx, c.e, D).unwrap(); // adjoint of gather
    assert!(rel(&dx, &gx) < 1e-6, "gather backward rel {}", rel(&dx, &gx));

    let mut out = vec![0.0f32; c.n * D];
    dops::scatter_add_rows(&c.src, &c.idx, &mut out, c.e, D).unwrap();
    assert!(rel(&out, &so) < 1e-6, "scatter forward");
    let mut ds = vec![0.0f32; c.e * D];
    dops::gather_rows(&c.g_scatter, &c.idx, &mut ds, c.e, D).unwrap(); // adjoint of scatter
    assert_eq!(ds, gs, "scatter backward");

    let mut out = vec![0.0f32; c.e * M];
    dops::bmv_mm(&c.bx, &c.bw, &mut out, c.e, M, K).unwrap();
    assert!(rel(&out, &bo) < 1e-6, "bmv forward rel {}", rel(&out, &bo));
    let (mut dx, mut dw) = (vec![0.0f32; c.e * K], vec![0.0f32; c.e * M * K]);
    dops::bmv_mm_backward(&c.bx, &c.bw, &c.g_bmv, &mut dx, &mut dw, c.e, M, K).unwrap();
    assert!(rel(&dx, &bdx) < 1e-6 && rel(&dw, &bdw) < 1e-6, "bmv backward");
    println!("registry ({}): graph ops == tape", modgrad_device::backend::registry().iter().next().unwrap().name());
}

#[cfg(feature = "rocm")]
#[test]
fn resident_graph_ops_match_tape() {
    use modgrad_device::backend::sheaf_hip as sh;
    if !sh::kernels_present() {
        eprintln!("sheaf code object not built; skipping");
        return;
    }
    let c = case();
    let ((go, gx), (so, gs), (bo, bdx, bdw)) = tape_ref(&c);
    let up = |v: &[f32]| {
        let b = sh::alloc(v.len()).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let down = |b: &modgrad_device::backend::HipBuffer, n: usize| {
        let mut v = vec![0.0f32; n];
        b.copy_to_host(&mut v).unwrap();
        v
    };
    let idx = sh::upload_u32(&c.idx).unwrap();
    let ip = idx.device_ptr() as *const u32;
    unsafe {
        // gather fwd / bwd (= scatter of the cotangent)
        let x = up(&c.x);
        let o = sh::alloc(c.e * D).unwrap();
        dops::gather_rows_resident(x.f32_ptr(), ip, o.f32_at(0), c.e, D).unwrap();
        let g = up(&c.g_gather);
        let dx = up(&vec![0.0; c.n * D]);
        dops::scatter_add_rows_resident(g.f32_ptr(), ip, dx.f32_at(0), c.e, D).unwrap();
        let (o_h, dx_h) = (down(&o, c.e * D), down(&dx, c.n * D));
        println!("resident gather: fwd rel {:.2e}  bwd rel {:.2e}", rel(&o_h, &go), rel(&dx_h, &gx));
        assert!(rel(&o_h, &go) < 1e-6 && rel(&dx_h, &gx) < 1e-5);

        // scatter fwd / bwd (= gather of the cotangent)
        let s = up(&c.src);
        let so_d = up(&vec![0.0; c.n * D]);
        dops::scatter_add_rows_resident(s.f32_ptr(), ip, so_d.f32_at(0), c.e, D).unwrap();
        let g = up(&c.g_scatter);
        let ds = sh::alloc(c.e * D).unwrap();
        dops::gather_rows_resident(g.f32_ptr(), ip, ds.f32_at(0), c.e, D).unwrap();
        let (so_h, ds_h) = (down(&so_d, c.n * D), down(&ds, c.e * D));
        println!("resident scatter: fwd rel {:.2e}  bwd rel {:.2e}", rel(&so_h, &so), rel(&ds_h, &gs));
        assert!(rel(&so_h, &so) < 1e-5 && rel(&ds_h, &gs) < 1e-6);

        // bmv fwd / bwd
        let (bx, bw, g) = (up(&c.bx), up(&c.bw), up(&c.g_bmv));
        let o = sh::alloc(c.e * M).unwrap();
        dops::bmv_mm_resident(bx.f32_ptr(), bw.f32_ptr(), o.f32_at(0), c.e, M, K).unwrap();
        let (dx, dw) = (up(&vec![0.0; c.e * K]), up(&vec![0.0; c.e * M * K]));
        dops::bmv_mm_backward_resident(bx.f32_ptr(), bw.f32_ptr(), g.f32_ptr(), dx.f32_at(0), dw.f32_at(0), c.e, M, K)
            .unwrap();
        let (o_h, dx_h, dw_h) = (down(&o, c.e * M), down(&dx, c.e * K), down(&dw, c.e * M * K));
        println!(
            "resident bmv: fwd rel {:.2e}  dx rel {:.2e}  dw rel {:.2e}",
            rel(&o_h, &bo),
            rel(&dx_h, &bdx),
            rel(&dw_h, &bdw)
        );
        assert!(rel(&o_h, &bo) < 1e-5 && rel(&dx_h, &bdx) < 1e-5 && rel(&dw_h, &bdw) < 1e-5);
    }
}

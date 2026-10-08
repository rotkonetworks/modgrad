//! Train the `BoundaryHead` on the real retina over real glyph data.
//!
//! Thin driver over the shared `nn` module: disk-cached features (skip the
//! ~140s encode on rerun), one reusable `train_step` for both waking and
//! dream-replay, and a `TrainSel` for which modules train. Env: `TRAIN=head|
//! encoder|all`, `NN_NOCACHE=1` to force re-encode.
//!
//! Run:  cargo run --release --example bezier_fit --bin train_boundary

#[path = "nn.rs"]
mod nn;

use modgrad_codec::boundary::BoundaryHead;
use modgrad_codec::retina::VisualCortex;
use modgrad_training::optim::OptimizerConfig;
use nn::{encode_or_load, eval, gather, mse, train_step, HeadOpt, TrainSel, H, W};
use std::fs::File;
use std::io::Read;

fn load_pairs(path: &str, max: usize) -> (usize, Vec<Vec<f32>>, Vec<Vec<f32>>) {
    let mut f = File::open(path).expect("open train.bin");
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).unwrap();
    let count = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
    let n = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
    let (h, w) = (
        u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize,
        u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize,
    );
    assert_eq!((h, w), (H, W));
    let take = count.min(max);
    let (ab, mb) = (n * 2 * 4, h * w * 4);
    let (mut anchors, mut masks) = (Vec::with_capacity(take), Vec::with_capacity(take));
    for _ in 0..take {
        let mut a = vec![0u8; ab];
        f.read_exact(&mut a).unwrap();
        anchors.push(a.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
        let mut m = vec![0u8; mb];
        f.read_exact(&mut m).unwrap();
        masks.push(m.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    }
    (n, anchors, masks)
}

fn main() {
    let sel = TrainSel::default();
    let (n_ctrl, tr_anch, tr_mask) = load_pairs("data/prep_train/train.bin", 6000);
    let (n_va, va_anch, va_mask) = load_pairs("data/prep_val/train.bin", 1500);
    assert_eq!(n_ctrl, n_va);
    println!("train {} / val {} glyphs, N_CTRL={n_ctrl}  sel={sel:?}", tr_mask.len(), va_mask.len());
    let out = 2 * n_ctrl;

    // frozen encoder → disk-cached features (the perf win)
    let mut cortex = VisualCortex::preserve_spatial(H, W);
    let (ch, tr_feat) = encode_or_load(&cortex, &tr_mask, "data/feat_train.bin");
    let (_, va_feat) = encode_or_load(&cortex, &va_mask, "data/feat_val.bin");

    // ── SELECTIVE / JOINT path: fine-tune V4 through the head ────
    // Re-encodes per batch (encoder changes), so it's the slow path — bounded
    // to a subset here as a proof that "everything trains at once or selectively"
    // actually works and whether task-shaping V4 breaks the frozen plateau.
    if sel.encoder {
        use nn::{train_step_joint, encode_v4, EncOpt};
        let (nt, nv) = (800usize.min(tr_mask.len()), 300usize.min(va_mask.len()));
        println!("[joint] fine-tuning V4 (+head={}) on {nt} glyphs, re-encoding per batch", sel.head);
        let mut head = BoundaryHead::new(ch, 256, n_ctrl);
        let cfg_h = OptimizerConfig { lr: 2e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
        let cfg_e = OptimizerConfig { lr: 5e-4, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
        let mut hopt = HeadOpt::new(&head, cfg_h);
        let mut eopt = EncOpt::new(&cortex, cfg_e);
        // eval by RE-ENCODING val through the current (trained) cortex
        let eval_live = |cortex: &VisualCortex, head: &BoundaryHead| -> f32 {
            let mut se = 0.0f32; let mut cnt = 0;
            for i in 0..nv {
                let (p, _) = encode_v4(cortex, &va_mask[i]);
                let (pred, _) = head.forward(&p, 1);
                se += nn::px_err(&pred, &va_anch[i]); cnt += 1;
            }
            se / cnt as f32
        };
        println!("[joint] val {:.2}px @init", eval_live(&cortex, &head));
        let (bs, epochs) = (32usize, 12usize);
        let mut rng = 0x5A5A_1234u64;
        let nb = nt / bs;
        for epoch in 0..epochs {
            let mut ep = 0.0;
            for _ in 0..nb {
                let mut idxs = Vec::with_capacity(bs);
                for _ in 0..bs {
                    rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    idxs.push((rng >> 33) as usize % nt);
                }
                let masks: Vec<&[f32]> = idxs.iter().map(|&i| tr_mask[i].as_slice()).collect();
                let t = gather(&idxs.iter().map(|&i| tr_anch[i].as_slice()).collect::<Vec<_>>());
                ep += train_step_joint(&mut cortex, &mut head, &mut hopt, &mut eopt, &masks, &t, sel);
            }
            if epoch % 3 == 0 || epoch == epochs - 1 {
                println!("[joint] epoch {epoch:2}  train {:.5}  val {:.2}px", ep / nb as f32, eval_live(&cortex, &head));
            }
        }
        println!("[joint] done — V4 fine-tuned, val {:.2}px", eval_live(&cortex, &head));
        return;
    }

    // baseline: predict the training-mean anchors
    let mut mean_anchor = vec![0.0f32; out];
    for a in &tr_anch { for i in 0..out { mean_anchor[i] += a[i]; } }
    for v in mean_anchor.iter_mut() { *v /= tr_anch.len() as f32; }
    let base_pred = gather(&(0..va_anch.len()).map(|_| mean_anchor.as_slice()).collect::<Vec<_>>());
    let base_gt = gather(&va_anch.iter().map(|a| a.as_slice()).collect::<Vec<_>>());
    let (base_mse, base_px) = (mse(&base_pred, &base_gt).0, nn::px_err(&base_pred, &base_gt));
    println!("baseline (mean-anchor)   val mse {base_mse:.5}  ({base_px:.2}px)");

    // ── waking training ──────────────────────────────────────────
    let mut head = BoundaryHead::new(ch, 256, n_ctrl);
    let cfg = OptimizerConfig { lr: 2e-3, weight_decay: 1e-5, grad_clip: 1.0, ..Default::default() };
    let mut opt = HeadOpt::new(&head, cfg);
    let (batch, epochs) = (64usize, 60usize);
    let mut rng = 0x1234_5678u64;
    let nb = tr_feat.len() / batch;
    for epoch in 0..epochs {
        let mut ep = 0.0;
        for _ in 0..nb {
            let mut idxs = Vec::with_capacity(batch);
            for _ in 0..batch {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                idxs.push((rng >> 33) as usize % tr_feat.len());
            }
            let x = gather(&idxs.iter().map(|&i| tr_feat[i].as_slice()).collect::<Vec<_>>());
            let t = gather(&idxs.iter().map(|&i| tr_anch[i].as_slice()).collect::<Vec<_>>());
            ep += train_step(&mut head, &mut opt, &x, &t, batch);
        }
        if epoch % 20 == 0 || epoch == epochs - 1 {
            let (vm, vp) = eval(&head, &va_feat, &va_anch);
            println!("[wake] epoch {epoch:3}  train {:.5}  val {vm:.5} ({vp:.2}px)", ep / nb as f32);
        }
    }
    let (wm, wp) = eval(&head, &va_feat, &va_anch);
    println!("after waking:  val mse {wm:.5} ({wp:.2}px)  vs baseline {base_mse:.5} ({base_px:.2}px)");

    // ── DREAM (maze recipe): cadence-interleaved RECENT-hard replay ──
    // Unlike the naive post-hoc global-hardest hammer (which forgot), replay a
    // rolling buffer of recently-hard cases mixed with fresh, in short bursts
    // interleaved with fresh waking batches — regularization, not overfitting.
    let mut recent_hard: Vec<usize> = Vec::new();
    for round in 0..40 {
        // one waking batch, tracking which samples were hardest this batch
        let mut idxs = Vec::with_capacity(batch);
        for _ in 0..batch {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            idxs.push((rng >> 33) as usize % tr_feat.len());
        }
        let x = gather(&idxs.iter().map(|&i| tr_feat[i].as_slice()).collect::<Vec<_>>());
        let t = gather(&idxs.iter().map(|&i| tr_anch[i].as_slice()).collect::<Vec<_>>());
        train_step(&mut head, &mut opt, &x, &t, batch);
        // record this batch's hardest few into the rolling buffer (cap 64)
        let mut scored: Vec<(usize, f32)> = idxs
            .iter()
            .map(|&i| { let (p, _) = head.forward(&tr_feat[i], 1); (i, mse(&p, &tr_anch[i]).0) })
            .collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        for &(i, _) in scored.iter().take(4) { recent_hard.push(i); }
        if recent_hard.len() > 64 { let drop = recent_hard.len() - 64; recent_hard.drain(0..drop); }
        // dream burst: replay recent-hard + fresh, one shared train_step
        if round % 4 == 3 && recent_hard.len() >= 16 {
            let mut d = recent_hard[recent_hard.len() - 16..].to_vec();
            for _ in 0..16 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                d.push((rng >> 33) as usize % tr_feat.len());
            }
            let dx = gather(&d.iter().map(|&i| tr_feat[i].as_slice()).collect::<Vec<_>>());
            let dt = gather(&d.iter().map(|&i| tr_anch[i].as_slice()).collect::<Vec<_>>());
            train_step(&mut head, &mut opt, &dx, &dt, d.len());
        }
    }
    let (dm, dp) = eval(&head, &va_feat, &va_anch);
    println!("after dreaming: val mse {dm:.5} ({dp:.2}px)   [wake {wp:.2}px → dream {dp:.2}px]");

    let json = serde_json::to_string(&head).unwrap();
    std::fs::write("data/boundary_head.json", &json).unwrap();
    println!("saved head → data/boundary_head.json ({} KB)", json.len() / 1024);
    let _ = (W, sel.encoder);
}

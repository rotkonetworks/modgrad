//! Activation-sparsity sweep on the standalone byte-level FFN LM.
//!
//! Trains `FfnConfig::small(256)` from the same init for each
//! (gate, act_l1) pair and reports CE loss and hidden-activation L0.
//!
//! ```text
//! cargo run --release -p modgrad-ffn --example ffn_sparsity_sweep -- \
//!     corpus.txt [steps=3000] [runs=silu:0,relu:0,relu:2e-5,relu:1e-4,relu:1e-3]
//! ```
//!
//! The corpus is split 90/10 into train/val by byte offset. Steps are
//! sequential `context`-byte windows (wrapping), as in `isis learn-ffn`.
//!
//! Result (2026-10-08, corpus = the repo's own *.md files, 124 KB,
//! 4000 steps ≈ 2.3 epochs, ~0.85M params, one run per row, same init):
//!
//! | gate | act_l1 | train CE | val CE | val L0 / 512 | dead (last 100 steps) |
//! |------|--------|----------|--------|--------------|-----------------------|
//! | SiLU | 0      | 2.717    | 3.172  | 512.0        | 0.000                 |
//! | ReLU | 0      | 2.718    | 3.174  | 141.3        | 0.000                 |
//! | ReLU | 2e-5   | 2.718    | 3.174  | 141.2        | 0.000                 |
//! | ReLU | 1e-4   | 2.718    | 3.175  | 140.4        | 0.000                 |
//! | ReLU | 1e-3   | 2.717    | 3.174  | 131.4        | 0.000                 |
//! | ReLU | 1e-2   | 2.716    | 3.177  | 88.4         | 0.000                 |
//! | ReLU | 1e-1   | 2.710    | 3.171  | 29.7         | 0.049                 |
//!
//! At this scale and run length the paper's 2e-5 does nothing measurable;
//! the ReLU gate alone gives ~28% density, and coef 1e-1 reaches ~6%
//! with no CE change (val CE spread across rows ≈ 0.006, single seed).

use modgrad_ffn::*;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: ffn_sparsity_sweep corpus.txt [steps] [runs]");
    let steps: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(3000);
    let runs = args.get(3).cloned()
        .unwrap_or_else(|| "silu:0,relu:0,relu:2e-5,relu:1e-4,relu:1e-3".to_string());
    let reinit = std::env::var("DEAD_REINIT").ok().map(|s| s.parse::<f32>().unwrap());

    let bytes = std::fs::read(path).expect("read corpus");
    let toks: Vec<usize> = bytes.iter().map(|&b| b as usize).collect();
    let split = toks.len() * 9 / 10;
    let (train, val) = toks.split_at(split);
    eprintln!("corpus {} bytes: train {} / val {}; {steps} steps per run", toks.len(), train.len(), val.len());

    println!("| gate | act_l1 | train CE (last 200) | val CE | val L0 mean | val L0 max | dead frac (last 100 steps) | secs |");
    println!("|---|---|---|---|---|---|---|---|");
    for run in runs.split(',') {
        let (gate, coef) = run.split_once(':').expect("run = gate:coef");
        let gate = match gate { "silu" => GateAct::Silu, "relu" => GateAct::Relu, g => panic!("gate {g}") };
        let coef: f32 = coef.parse().unwrap();
        let t0 = std::time::Instant::now();
        let r = train_one(train, val, gate, coef, reinit, steps);
        println!("| {gate:?} | {coef:e} | {:.4} | {:.4} | {:.1} / {} | {} | {:.3} | {:.0} |",
            r.train_ce, r.val_ce, r.val_l0, r.hidden, r.val_l0_max, r.dead, t0.elapsed().as_secs_f32());
    }
}

struct RunOut { train_ce: f32, val_ce: f32, val_l0: f32, val_l0_max: usize, dead: f32, hidden: usize }

fn train_one(train: &[usize], val: &[usize], gate: GateAct, coef: f32,
             reinit: Option<f32>, steps: usize) -> RunOut {
    let cfg = FfnConfig::small(256).with_gate_act(gate);
    let ctx = cfg.context;
    let hidden = cfg.hidden;
    let n_layers = cfg.n_layers;
    let mut w = FfnWeights::new(cfg);
    let mut opt = FfnAdamW::new(&w).with_lr(1e-3);
    let mut g = FfnGradients::zeros(&w);
    let opts = FfnTrainOpts {
        act_l1: coef,
        dead_reinit: reinit.map(|lambda| DeadReinit { lambda, ..Default::default() }),
    };
    let mut win = SparsityWindow::new(n_layers, hidden);
    let mut tail = Vec::new();
    let mut off = 0usize;
    for step in 0..steps {
        if off + ctx + 1 > train.len() { off = 0; }
        let out = ffn_train_step_with(&mut w, &mut opt, &mut g, &train[off..off + ctx + 1], &opts);
        off += ctx;
        if step + 200 >= steps { tail.push(out.loss); }
        if step + 100 >= steps { win.observe(&out.stats); }
        if (step + 1) % 500 == 0 {
            eprintln!("  {gate:?} {coef:e} step {:5} ce {:.3} l0 {:.1} l1_pen {:.2e}",
                step + 1, out.loss, out.stats.l0_mean(), out.l1_penalty);
        }
    }

    // Validation: non-overlapping ctx windows.
    let (mut ce_sum, mut l0_sum, mut l0_max, mut nw) = (0.0f64, 0.0f64, 0usize, 0usize);
    let mut o = 0;
    while o + ctx + 1 <= val.len() {
        let chunk = &val[o..o + ctx + 1];
        let (logits, cache) = ffn_forward(&w, &chunk[..ctx]);
        let (ce, _) = ffn_loss(&logits, &chunk[1..]);
        let st = ffn_act_stats(&w, &cache);
        ce_sum += ce as f64;
        l0_sum += st.l0_mean() as f64;
        l0_max = l0_max.max(st.l0_max());
        nw += 1;
        o += ctx;
    }
    RunOut {
        train_ce: tail.iter().sum::<f32>() / tail.len().max(1) as f32,
        val_ce: (ce_sum / nw.max(1) as f64) as f32,
        val_l0: (l0_sum / nw.max(1) as f64) as f32,
        val_l0_max: l0_max,
        dead: win.dead_frac(),
        hidden,
    }
}

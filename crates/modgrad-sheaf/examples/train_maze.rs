//! Train the maze Sheaf-ADMM model natively (the paper's recipe, in Rust).
//!
//! Paper config (maze_sheaf.yaml): 50 epochs x 10k-maze split (80k augmented
//! rows), batch 128, AdamW lr 3e-4 wd 1e-6, warmup 200, clip 1.0, EMA 0.999,
//! K ~ U[15,40] per step (THE mechanism), eval on EMA at K=100, loss window 4.
//!
//! Everything is env-configurable so the same binary runs the smoke test, the
//! fixed-vs-uniform A/B, and the full run:
//!
//!   MG_TRAIN   path to train JSON   (default benchmarks/.../mazes_train.json)
//!   MG_VAL     path to val JSON     (default benchmarks/.../mazes_test.json)
//!   MG_OUT     checkpoint dir       (default /steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1/native_train)
//!   MG_INIT    scratch | <ckpt.json> (default scratch)
//!   MG_N       cap train mazes (0 = all)
//!   MG_EPOCHS, MG_BS, MG_LR, MG_WD, MG_WARMUP, MG_CLIP, MG_EMA, MG_SEED
//!   MG_KDIST   uniform | fixed      (default uniform)
//!   MG_KMIN, MG_KMAX (uniform; default 15, 40)   MG_KFIX (fixed; default 16)
//!   MG_KEVAL   eval iterations      (default 100)
//!   MG_WINDOW  loss window          (default 4)
//!   MG_VAL_EVERY validate every N epochs (default 5)
//!   MG_EVAL_N  cap val mazes (0 = all)
//!
//! Full paper run:
//!   cargo run --release -p modgrad-sheaf --example train_maze
//!
//! Smoke: MG_N=400 MG_EPOCHS=10 MG_VAL_EVERY=2 cargo run --release ...

use modgrad_sheaf::config::SheafConfig;
use modgrad_sheaf::train::{KSchedule, MazeSplit, TrainConfig, fit, init_params, load_checkpoint};

const BENCH: &str = "/steam/rotko/modgrad/benchmarks/maze_vs_sakana_v1";

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
}

fn main() {
    let cfg = SheafConfig::default();

    let train_path = std::env::var("MG_TRAIN").unwrap_or_else(|_| format!("{BENCH}/mazes_train.json"));
    let val_path = std::env::var("MG_VAL").unwrap_or_else(|_| format!("{BENCH}/mazes_test.json"));
    let out_dir = std::env::var("MG_OUT").unwrap_or_else(|_| format!("{BENCH}/native_train"));

    let mut train_split = match MazeSplit::load(&train_path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("cannot load train split ({e}); falling back to {val_path} FOR SMOKE ONLY");
            MazeSplit::load(&val_path).expect("val split must exist")
        }
    };
    let cap: usize = env_or("MG_N", 0);
    if cap > 0 {
        train_split = train_split.take(cap);
    }
    let val_split = MazeSplit::load(&val_path).expect("val split");

    let k_schedule = match std::env::var("MG_KDIST").as_deref() {
        Ok("fixed") => KSchedule::Fixed(env_or("MG_KFIX", 16)),
        _ => KSchedule::Uniform { min: env_or("MG_KMIN", 15), max: env_or("MG_KMAX", 40) },
    };
    let tc = TrainConfig {
        lr: env_or("MG_LR", 3e-4),
        weight_decay: env_or("MG_WD", 1e-6),
        epochs: env_or("MG_EPOCHS", 50),
        batch_size: env_or("MG_BS", 128),
        warmup_steps: env_or("MG_WARMUP", 200),
        grad_clip: env_or("MG_CLIP", 1.0),
        ema_decay: env_or("MG_EMA", 0.999),
        k_schedule,
        k_eval: env_or("MG_KEVAL", 100),
        loss_window: env_or("MG_WINDOW", 4),
        seed: env_or("MG_SEED", 42),
        val_every: env_or("MG_VAL_EVERY", 5),
        eval_n: env_or("MG_EVAL_N", 0),
    };

    let init = std::env::var("MG_INIT").unwrap_or_else(|_| "scratch".into());
    let (mut params, rho_raw) = if init == "scratch" {
        println!("init: scratch (seed {})", tc.seed);
        init_params(&cfg, tc.seed)
    } else {
        println!("init: checkpoint {init}");
        load_checkpoint(&init, &cfg).expect("load init checkpoint")
    };

    // Eval-only mode: MG_EVAL_ONLY=1 MG_INIT=<ckpt> [MG_KS=16,40,100] — score a
    // checkpoint on the val split at several K (the run-longer probe).
    if env_or("MG_EVAL_ONLY", 0usize) == 1 {
        let ks: Vec<usize> = std::env::var("MG_KS")
            .unwrap_or_else(|_| "16,40,100".into())
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        for k in ks {
            let ev = modgrad_sheaf::train::evaluate(&params, rho_raw, &val_split, &cfg, k, tc.eval_n);
            println!("K={k:3}  cell_acc {:.2}%  solve {:.1}%  (n={})", 100.0 * ev.cell_acc, 100.0 * ev.solve_rate, ev.n);
        }
        return;
    }

    let report = fit(&mut params, rho_raw, &train_split, &val_split, &cfg, &tc, &out_dir);

    println!("\n=== curve ===");
    for (e, l) in report.epoch_losses.iter().enumerate() {
        println!("epoch {e:3}  loss {l:.4}");
    }
    for (e, ca, sr) in &report.vals {
        println!("val @ epoch {e:3}  cell_acc {:.2}%  solve {:.1}%", 100.0 * ca, 100.0 * sr);
    }
    println!(
        "best solve {:.1}% @ epoch {} -> {out_dir}/sheaf_native_best{{,_ema}}.json",
        100.0 * report.best_solve.max(0.0),
        report.best_epoch
    );
}

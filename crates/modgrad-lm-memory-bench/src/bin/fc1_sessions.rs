//! FC-1 (docs/design/fc1-sessions.md, pre-registered 2026-11-03): does
//! memory grow across sessions, with correction and spacing? A session
//! driver around E19's night (`bin/e18_dream`, `E18_TRAIN_READ=1`, `E20_ARM`
//! unset): each day a memory-only test of every trained fact, feedback by
//! arm, then the night; the bank, read and optimiser states carry over. The
//! mechanics, allocation rules and checkpointing are in `modgrad_lm_memory_bench::fc1`.
//!
//!   fc1_sessions --arm study|correct|keep|massed [--seeds 0,1,2] [--days 7]
//!                [--night-steps 600] [--out DIR] [--ckpt DIR] [--smoke]
//!   fc1_sessions --verdict [--out DIR]     # §3 tables and §4 lines from DIR
//!
//! Resumable: a checkpoint per arm and seed is written after every night;
//! rerunning the same command continues where it stopped (kill it any time).
//! Kept cue texts are cached in `--ckpt` (cues.json) and shared by all arms.

use std::path::{Path, PathBuf};
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::DistillConfig;
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::{FrozenLm, MemoryAdapter};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory_bench::fc1::{self, Arm, Fc1Config, Session};

// E19's constants (bin/e18_dream.rs).
const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const M: usize = 64;
const BATCH: usize = 8;
const LR: f32 = 3e-3;
const READ_LR: f32 = 5e-4;

struct Args { arm: Option<Arm>, seeds: Vec<u64>, days: usize, steps: usize, out: PathBuf, ckpt: PathBuf, verdict: bool }

fn usage() -> ! {
    eprintln!("usage: fc1_sessions --arm study|correct|keep|massed [--seeds 0,1,2|0-2] [--days 7] [--night-steps 600] [--out DIR] [--ckpt DIR] [--smoke]\n       fc1_sessions --verdict [--out DIR]");
    std::process::exit(2)
}

fn parse_seeds(s: &str) -> Vec<u64> {
    if let Some((a, b)) = s.split_once('-') { (a.parse().unwrap_or_else(|_| usage())..=b.parse().unwrap_or_else(|_| usage())).collect() }
    else { s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| usage())).collect() }
}

fn args() -> Args {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let smoke = v.iter().any(|a| a == "--smoke");
    let mut a = Args { arm: None, seeds: if smoke { vec![0] } else { vec![0, 1, 2] }, days: if smoke { 2 } else { 7 },
        steps: if smoke { 20 } else { 600 }, out: PathBuf::from(if smoke { "benchmarks/fc1_sessions/smoke" } else { "benchmarks/fc1_sessions" }),
        ckpt: PathBuf::new(), verdict: false };
    let mut ckpt: Option<PathBuf> = None;
    let mut i = 0;
    while i < v.len() {
        let val = |i: usize| v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--arm" => { a.arm = Some(Arm::parse(&val(i)).unwrap_or_else(|| usage())); i += 1; }
            "--seeds" | "--seed" => { a.seeds = parse_seeds(&val(i)); i += 1; }
            "--days" => { a.days = val(i).parse().unwrap_or_else(|_| usage()); i += 1; }
            "--night-steps" => { a.steps = val(i).parse().unwrap_or_else(|_| usage()); i += 1; }
            "--out" => { a.out = PathBuf::from(val(i)); i += 1; }
            "--ckpt" => { ckpt = Some(PathBuf::from(val(i))); i += 1; }
            "--smoke" => {}
            "--verdict" => a.verdict = true,
            _ => usage(),
        }
        i += 1;
    }
    a.ckpt = ckpt.unwrap_or_else(|| a.out.join("ckpt"));
    if a.days < 1 || (!a.verdict && a.arm.is_none()) { usage() }
    a
}

/// Kept cue texts per trained fact, cached (E19's `cues` is slow: it
/// generates the self-written questions). Keyed by model and statements.
fn cue_texts_cached(lm: &FrozenLm, trained: &[Fact], cfg: &DistillConfig, dir: &Path) -> Vec<Vec<String>> {
    let path = dir.join("cues.json");
    let key: Vec<String> = std::iter::once(lm.name.clone()).chain(trained.iter().map(|f| f.statement.clone())).collect();
    if let Ok(s) = std::fs::read_to_string(&path) {
        let (k, v): (Vec<String>, Vec<Vec<String>>) = serde_json::from_str(&s).expect("cues.json");
        if k == key { return v; }
        eprintln!("{}: cached cues are for other facts or model; recomputing", path.display());
    }
    let t0 = Instant::now();
    let v: Vec<Vec<String>> = trained.iter().map(|f| fc1::cue_texts(lm, f, cfg)).collect();
    eprintln!("cue texts computed in {:.0}s", t0.elapsed().as_secs_f32());
    std::fs::create_dir_all(dir).expect("ckpt dir");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string(&(key, &v)).unwrap()).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    v
}

fn main() {
    let a = args();
    if a.verdict {
        for l in fc1::report(&fc1::load_runs(&a.out)) { println!("{l}"); }
        return;
    }
    let arm = a.arm.unwrap();
    let t_load = Instant::now();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family_bf16(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();

    // E19's facts: 30 trained (5 per relation), 30 untrained controls.
    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let relation: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).map(|i| i / 15).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();

    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 3.0, w_kl: 1.0 };
    let ad0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let bank_pool: Vec<f32> = DISTRACTORS[..15].iter()
        .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad0.normalise(r)).collect::<Vec<_>>()).collect();
    eprintln!("FC-1 arm {} seeds {:?} days {} night steps {} | out {} ckpt {} | load {:.1}s", arm.label(), a.seeds, a.days, a.steps,
        a.out.display(), a.ckpt.display(), t_load.elapsed().as_secs_f32());

    let t0 = Instant::now();
    let texts = cue_texts_cached(&lm, &trained, &dcfg, &a.ckpt);
    let fact_cues = fc1::cue_targets(&lm, &trained, &texts, &dcfg);
    let n_cues: usize = fact_cues.iter().map(|c| c.len()).sum();
    eprintln!("cues: {n_cues} kept over {} facts ({} without any) in {:.0}s", trained.len(), fact_cues.iter().filter(|c| c.is_empty()).count(), t0.elapsed().as_secs_f32());

    let t0 = Instant::now();
    let base = Session::baseline(&lm, &trained, &control);
    eprintln!("NONE cue {:.1} para {:.1} | control NONE cue {:.1} para {:.1} | calib NLL {:.3} ({:.0}s)", fc1::frac(&base.none_cue) * 100.0,
        fc1::frac(&base.none_para) * 100.0, base.ctrl_none_cue * 100.0, base.ctrl_none_para * 100.0, base.nll_none, t0.elapsed().as_secs_f32());

    let cfg = Fc1Config { layer: L, heads: HEADS.to_vec(), m: M, batch: BATCH, bank_lr: LR, read_lr: READ_LR, steps: a.steps, days: a.days };
    let s = Session { lm: &lm, cfg, dcfg, trained: &trained, control: &control, relation, fact_cues,
        fillers: DISTRACTORS[15..].to_vec(), bank_pool, ad0, base };
    for &seed in &a.seeds {
        let t0 = Instant::now();
        let ck = a.ckpt.join(arm.name()).join(format!("seed{seed}.bin"));
        let js = a.out.join(arm.name()).join(format!("seed{seed}.json"));
        let (run, _) = s.run_seed(arm, seed, Some(&ck), None, Some(&js));
        println!("{} seed {seed}: done ({} tests, {} nights, {:.0}s this process); massed schedule {:?}; cohort sizes {:?}", arm.label(), run.tests.len(),
            run.nights.len(), t0.elapsed().as_secs_f32(), run.massed, (0..fc1::COHORTS).map(|c| run.cohort.iter().filter(|&&x| x == c).count()).collect::<Vec<_>>());
    }
    for l in fc1::report(&fc1::load_runs(&a.out)) { println!("{l}"); }
}

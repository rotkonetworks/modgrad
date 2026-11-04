//! E23 (docs/design/e23-overwrite.md, pre-registered 2026-11-04): what
//! overwrites an unrehearsed cohort? FC-1's MASSED schedule under two night
//! variants (`fc1::Variant`): FREEZE (read trained on night 1 only) and
//! PARTITION (as FREEZE, and each night's bank step confined to the arriving
//! cohort's rows). MASSED itself is FC-1's (`--massed DIR`), not re-run.
//!
//!   e23_overwrite --variant freeze|partition [--seeds 0,1,2] [--out DIR] [--smoke]
//!   e23_overwrite --verdict [--out DIR] [--massed benchmarks/fc1_sessions/gpu/massed]
//!   e23_overwrite --precheck [--massed-ckpt benchmarks/fc1_sessions/gpu/ckpt/massed]
//!
//! Resumable like fc1_sessions: a checkpoint per variant and seed after every night.

use std::path::{Path, PathBuf};
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::DistillConfig;
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::{FrozenLm, MemoryAdapter};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS};
use modgrad_lm_memory_bench::fc1::{self, Arm, Fc1Config, SeedRun, Session, Variant};

// E19's constants (bin/e18_dream.rs), as bin/fc1_sessions.
const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const M: usize = 64;
const BATCH: usize = 8;
const LR: f32 = 3e-3;
const READ_LR: f32 = 5e-4;
const TEST: usize = 7;

fn usage() -> ! {
    eprintln!("usage: e23_overwrite --variant freeze|partition [--seeds 0,1,2] [--out DIR] [--smoke]\n       e23_overwrite --verdict [--out DIR] [--massed DIR]\n       e23_overwrite --precheck [--massed-ckpt DIR]");
    std::process::exit(2)
}

fn read_runs(dir: &Path) -> Vec<SeedRun> {
    let mut v: Vec<SeedRun> = std::fs::read_dir(dir).map(|rd| rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json"))
        .map(|p| serde_json::from_str(&std::fs::read_to_string(&p).unwrap()).unwrap_or_else(|e| panic!("{}: {e}", p.display()))).collect()).unwrap_or_default();
    v.retain(|r: &SeedRun| r.tests.len() >= TEST);
    v.sort_by_key(|r| r.seed);
    v
}

/// Primary (spec §2): cue recall of cohorts A and B at test 7, pooled.
fn primary(r: &SeedRun, para: bool) -> f32 { (fc1::cohort_recall(r, 0, TEST, para) + fc1::cohort_recall(r, 1, TEST, para)) / 2.0 }

fn verdict(out: &Path, massed_dir: &Path) {
    let massed = read_runs(massed_dir);
    println!("MASSED (FC-1, GPU build): seeds {:?}", massed.iter().map(|r| r.seed).collect::<Vec<_>>());
    let pct = |x: f32| x * 100.0;
    for v in [Variant::FreezeRead, Variant::Partition] {
        let runs = read_runs(&out.join(v.name()));
        let pairs: Vec<(&SeedRun, &SeedRun)> = runs.iter().filter_map(|a| massed.iter().find(|b| b.seed == a.seed).map(|b| (a, b))).collect();
        if pairs.is_empty() { println!("{}: no finished seed paired with MASSED", v.name()); continue; }
        let col = |f: &dyn Fn(&SeedRun) -> f32, first: bool| pairs.iter().map(|(a, b)| f(if first { a } else { b })).collect::<Vec<f32>>();
        println!("{} (seeds {:?}):", v.name().to_uppercase(), pairs.iter().map(|(a, _)| a.seed).collect::<Vec<_>>());
        for (c, n) in ["A", "B", "C"].iter().enumerate() {
            let arr = c + 2;
            println!("  cohort {n}: arrival test {arr} cue {:.1} (MASSED {:.1}) | test 7 cue {:.1} (MASSED {:.1}) para {:.1} (MASSED {:.1})",
                pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, arr, false), true)).0), pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, arr, false), false)).0),
                pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, TEST, false), true)).0), pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, TEST, false), false)).0),
                pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, TEST, true), true)).0), pct(fc1::mean_std(&col(&|r| fc1::cohort_recall(r, c, TEST, true), false)).0));
        }
        let drift = fc1::mean_std(&col(&|r| r.tests[TEST - 1].drift, true)).0;
        println!("  control test 7 (cue/para): {:.1}/{:.1} (MASSED {:.1}/{:.1}); drift test 7 {:+.4} (MASSED {:+.4})",
            pct(fc1::mean_std(&col(&|r| r.tests[TEST - 1].ctrl_cue, true)).0), pct(fc1::mean_std(&col(&|r| r.tests[TEST - 1].ctrl_para, true)).0),
            pct(fc1::mean_std(&col(&|r| r.tests[TEST - 1].ctrl_cue, false)).0), pct(fc1::mean_std(&col(&|r| r.tests[TEST - 1].ctrl_para, false)).0),
            drift, fc1::mean_std(&col(&|r| r.tests[TEST - 1].drift, false)).0);
        let (dq, sq) = fc1::gain(&col(&|r| primary(r, true), true), &col(&|r| primary(r, true), false));
        println!("  reworded question, A+B test 7: Δ {:+.1} (pooled std {:.1}) (reported, does not decide)", pct(dq), pct(sq));
        let (d, s) = fc1::gain(&col(&|r| primary(r, false), true), &col(&|r| primary(r, false), false));
        let word = if d >= 0.10 && d > 2.0 * s && drift.abs() <= 0.05 { "PROTECTS" } else if d < 0.10 { "NO" } else { "INCONCLUSIVE" };
        println!("  PRIMARY cue A+B test 7: {:.1} vs MASSED {:.1} → Δ {:+.1} (pooled std {:.1}) → {word}",
            pct(fc1::mean_std(&col(&|r| primary(r, false), true)).0), pct(fc1::mean_std(&col(&|r| primary(r, false), false)).0), pct(d), pct(s));
    }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).map(|i| v.get(i + 1).cloned().unwrap_or_else(|| usage()));
    let smoke = v.iter().any(|a| a == "--smoke");
    let out = PathBuf::from(val("--out").unwrap_or_else(|| if smoke { "benchmarks/e23_overwrite/smoke".into() } else { "benchmarks/e23_overwrite".into() }));
    if v.iter().any(|a| a == "--verdict") {
        verdict(&out, &PathBuf::from(val("--massed").unwrap_or_else(|| "benchmarks/fc1_sessions/gpu/massed".into())));
        return;
    }
    let precheck = v.iter().any(|a| a == "--precheck");
    let variant = if precheck { Variant::None } else { Variant::parse(&val("--variant").unwrap_or_else(|| usage())).unwrap_or_else(|| usage()) };
    let seeds: Vec<u64> = val("--seeds").map(|s| s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| usage())).collect()).unwrap_or(if smoke { vec![0] } else { vec![0, 1, 2] });

    let t_load = Instant::now();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let ad0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);

    if precheck {
        // Spec §4: total read drift and per-row bank movement in FC-1's final MASSED checkpoints.
        let dir = PathBuf::from(val("--massed-ckpt").unwrap_or_else(|| "benchmarks/fc1_sessions/gpu/ckpt/massed".into()));
        let bank_pool: Vec<f32> = DISTRACTORS[..15].iter()
            .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad0.normalise(r)).collect::<Vec<_>>()).collect();
        let flat = |a: &MemoryAdapter| [&a.wq, &a.wk, &a.wv, &a.wo, &a.b].iter().flat_map(|x| x.iter().copied()).collect::<Vec<f32>>();
        let w0 = flat(&ad0);
        for s in 0..3u64 {
            let Some(ck) = fc1::load_ckpt(&dir.join(format!("seed{s}.bin"))) else { println!("seed {s}: no checkpoint"); continue };
            let bank0 = fc1::initial_bank(&bank_pool, d, M, s);
            let w = flat(&ck.state.read);
            let n = |x: &[f32]| x.iter().map(|a| a * a).sum::<f32>().sqrt();
            let dw: Vec<f32> = w.iter().zip(&w0).map(|(a, b)| a - b).collect();
            let mut rows: Vec<(f32, f32)> = (0..M).map(|i| { let (a, b) = (&ck.state.bank[i * d..(i + 1) * d], &bank0[i * d..(i + 1) * d]);
                (n(&a.iter().zip(b).map(|(x, y)| x - y).collect::<Vec<_>>()), n(b)) }).collect();
            rows.sort_by(|a, b| (a.0 / a.1).total_cmp(&(b.0 / b.1)));
            let q = |p: f32| { let (a, b) = rows[((M - 1) as f32 * p) as usize]; a / b };
            println!("seed {s} (after {} nights): read ‖Δ‖/‖ad0‖ = {:.4}; bank rows ‖Δ_i‖/‖b0_i‖ quartiles min {:.3} q1 {:.3} median {:.3} q3 {:.3} max {:.3}",
                ck.run.nights.len(), n(&dw) / n(&w0), q(0.0), q(0.25), q(0.5), q(0.75), q(1.0));
        }
        return;
    }

    // As bin/fc1_sessions.
    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let relation: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).map(|i| i / 15).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 3.0, w_kl: 1.0 };
    let bank_pool: Vec<f32> = DISTRACTORS[..15].iter()
        .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad0.normalise(r)).collect::<Vec<_>>()).collect();
    eprintln!("E23 {} seeds {seeds:?} | out {} | load {:.1}s", variant.name().to_uppercase(), out.display(), t_load.elapsed().as_secs_f32());
    let texts: Vec<Vec<String>> = trained.iter().map(|f| fc1::cue_texts(&lm, f, &dcfg)).collect();
    let fact_cues = fc1::cue_targets(&lm, &trained, &texts, &dcfg);
    let n_cues: usize = fact_cues.iter().map(|c| c.len()).sum();
    assert_eq!(n_cues, 46, "E19's cue set on SmolLM2-360M is 46 cues (as FC-1)");
    let base = Session::baseline(&lm, &trained, &control);
    let steps = if smoke { 20 } else { 600 };
    let cfg = Fc1Config { layer: L, heads: HEADS.to_vec(), m: M, batch: BATCH, bank_lr: LR, read_lr: READ_LR, steps, days: if smoke { 3 } else { 7 } };
    let s = Session { lm: &lm, cfg, dcfg, trained: &trained, control: &control, relation, fact_cues,
        fillers: DISTRACTORS[15..].to_vec(), bank_pool, ad0, base };
    for &seed in &seeds {
        let t0 = Instant::now();
        let ck = out.join("ckpt").join(variant.name()).join(format!("seed{seed}.bin"));
        let js = out.join(variant.name()).join(format!("seed{seed}.json"));
        let (run, _) = s.run_seed_with(Arm::Massed, seed, Some(&ck), None, Some(&js), variant);
        println!("{} seed {seed}: done ({} tests, {:.0}s this process)", variant.name(), run.tests.len(), t0.elapsed().as_secs_f32());
    }
}

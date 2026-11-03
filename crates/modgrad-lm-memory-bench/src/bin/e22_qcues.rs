//! E22 (docs/design/e22-question-cues.md, pre-registered 2026-11-04): a
//! question cue for every fact. Arm QC-NIGHT only: E19's night (the fc1.rs
//! machinery E21 used, one night) with E19's 46 kept cues plus two
//! hand-written question cues per fact (`e21::QUESTION_CUES`), each kept
//! under E19's anchor rule with E19's statement as the teacher. The fact half
//! and the replay half stay equal (`fc1::night_list`), so the extra cues share
//! the fact half. E19-R's rows are E20's (`e21::e19r_rows`), not re-run.
//!
//!   e22_qcues [--seeds 0,1,2|0-2] [--steps 600] [--out DIR] [--smoke] [--pool-only]
//!   RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/e21/release/e22_qcues

use std::path::{Path, PathBuf};
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::DistillConfig;
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::{FrozenLm, MemoryAdapter};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS, LARGE_PER_RELATION};
use modgrad_lm_memory_bench::e21::{self, SeedRow};
use modgrad_lm_memory_bench::fc1::{self, Fc1Config, Session};

// E19's constants (bin/e18_dream.rs).
const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const M: usize = 64;
const BATCH: usize = 8;
const LR: f32 = 3e-3;
const READ_LR: f32 = 5e-4;
const RELATIONS: [&str; 6] = ["cat", "job", "birthplace", "colour", "car", "allergy"];

struct Args { seeds: Vec<u64>, steps: usize, out: PathBuf, smoke: bool, pool_only: bool }

fn usage() -> ! {
    eprintln!("usage: e22_qcues [--seeds 0,1,2|0-2] [--steps 600] [--out DIR] [--smoke] [--pool-only]");
    std::process::exit(2)
}

fn args() -> Args {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let smoke = v.iter().any(|a| a == "--smoke");
    let mut a = Args { seeds: if smoke { vec![0] } else { vec![0, 1, 2] }, steps: if smoke { 20 } else { 600 },
        out: PathBuf::from(if smoke { "benchmarks/e22_qcues/smoke" } else { "benchmarks/e22_qcues" }), smoke, pool_only: false };
    let mut i = 0;
    while i < v.len() {
        let val = |i: usize| v.get(i + 1).cloned().unwrap_or_else(|| usage());
        match v[i].as_str() {
            "--seeds" | "--seed" => {
                let s = val(i);
                a.seeds = if let Some((x, y)) = s.split_once('-') { (x.parse().unwrap_or_else(|_| usage())..=y.parse().unwrap_or_else(|_| usage())).collect() }
                    else { s.split(',').map(|x| x.trim().parse().unwrap_or_else(|_| usage())).collect() };
                i += 1;
            }
            "--steps" => { a.steps = val(i).parse().unwrap_or_else(|_| usage()); i += 1; }
            "--out" => { a.out = PathBuf::from(val(i)); i += 1; }
            "--smoke" => {}
            "--pool-only" => a.pool_only = true,
            _ => usage(),
        }
        i += 1;
    }
    a
}

/// E19's kept cue texts per fact (`fc1::cue_texts`), cached: `rehearse` generates.
fn e19_cues(lm: &FrozenLm, trained: &[Fact], cfg: &DistillConfig, dir: &Path) -> Vec<Vec<String>> {
    let path = dir.join("e19_cues.json");
    let key: Vec<String> = std::iter::once(lm.name.clone()).chain(trained.iter().map(|f| f.statement.clone())).collect();
    if let Ok(s) = std::fs::read_to_string(&path) {
        let (k, v): (Vec<String>, Vec<Vec<String>>) = serde_json::from_str(&s).expect("e19_cues.json");
        if k == key { return v; }
        eprintln!("{}: cached cues are for other facts or model; recomputing", path.display());
    }
    let v: Vec<Vec<String>> = trained.iter().map(|f| fc1::cue_texts(lm, f, cfg)).collect();
    std::fs::create_dir_all(dir).expect("cache dir");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string(&(key, &v)).unwrap()).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    v
}

fn mean(v: &[f32]) -> f32 { fc1::mean_std(v).0 }

fn main() {
    let a = args();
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
    let relation: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).map(|i| i / LARGE_PER_RELATION).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();

    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 3.0, w_kl: 1.0 };
    let ad0 = MemoryAdapter::from_heads(&lm.model, L, &HEADS, 0.0);
    let bank_pool: Vec<f32> = DISTRACTORS[..15].iter()
        .flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).flat_map(|r| ad0.normalise(r)).collect::<Vec<_>>()).collect();
    eprintln!("E22 QC-NIGHT seeds {:?} steps {} | out {} | load {:.1}s", a.seeds, a.steps, a.out.display(), t_load.elapsed().as_secs_f32());

    // ---- the cue pool: E19's kept cues, then the question cues that pass.
    let t0 = Instant::now();
    let e19 = e19_cues(&lm, &trained, &dcfg, &a.out.join("cache"));
    let n_e19: usize = e19.iter().map(|c| c.len()).sum();
    if name == "HuggingFaceTB/SmolLM2-360M" { assert_eq!(n_e19, 46, "E19's cue set on SmolLM2-360M is 46 cues (e19r.err)"); }
    let mut texts = e19.clone();
    let mut qc_kept = [[0usize; 2]; 6];
    let mut qc_lines = Vec::new();
    for (fi, f) in trained.iter().enumerate() {
        let anchor = fc1::last_anchor(&f.statement);
        for (k, q) in e21::question_cues(f, relation[fi]).into_iter().enumerate() {
            assert!(!texts[fi].contains(&q), "{q:?} duplicates an E19 cue");
            let tg = fc1::teach(&lm, f, &lm.encode(&q), &dcfg);
            let pass = fc1::passes_anchor(&lm, &tg, &anchor);
            qc_lines.push(format!("  {} QC{}: {}", if pass { "kept" } else { "drop" }, k + 1, q.replace('\n', " ")));
            if pass { qc_kept[relation[fi]][k] += 1; texts[fi].push(q); }
        }
    }
    let fact_cues = fc1::cue_targets(&lm, &trained, &texts, &dcfg);
    let n_cues: usize = fact_cues.iter().map(|c| c.len()).sum();
    let mut pool_lines = vec![format!("cue pool: {n_cues} kept = E19's {n_e19} + {} question cues (of {}), built in {:.0}s; fact items {} + replay {}",
        n_cues - n_e19, 2 * trained.len(), t0.elapsed().as_secs_f32(), 3 * n_cues, 3 * n_cues)];
    pool_lines.push(format!("  kept per relation (QC1, QC2 of 5 each): {}", RELATIONS.iter().zip(&qc_kept).map(|(r, k)| format!("{r} {}/{}", k[0], k[1])).collect::<Vec<_>>().join(", ")));
    pool_lines.push(format!("  facts with any question-form cue: E19 {} → QC-NIGHT {}", e19.iter().filter(|c| c.iter().any(|t| t.starts_with("Q:"))).count(),
        texts.iter().filter(|c| c.iter().any(|t| t.starts_with("Q:"))).count()));
    for l in &pool_lines { eprintln!("{l}"); }
    for l in &qc_lines { eprintln!("{l}"); }
    if a.pool_only { for l in &pool_lines { println!("{l}"); } return; }

    let t0 = Instant::now();
    let base = Session::baseline(&lm, &trained, &control);
    let ref_line = format!("NONE para {:.1} cue {:.1} | control NONE para {:.1} cue {:.1} | calib NLL {:.3} ({:.0}s)", fc1::frac(&base.none_para) * 100.0,
        fc1::frac(&base.none_cue) * 100.0, base.ctrl_none_para * 100.0, base.ctrl_none_cue * 100.0, base.nll_none, t0.elapsed().as_secs_f32());
    eprintln!("{ref_line}");
    let cfg = Fc1Config { layer: L, heads: HEADS.to_vec(), m: M, batch: BATCH, bank_lr: LR, read_lr: READ_LR, steps: a.steps, days: 1 };
    let ctrl_none = (base.ctrl_none_para, base.ctrl_none_cue);
    let s = Session { lm: &lm, cfg, dcfg, trained: &trained, control: &control, relation: relation.clone(), fact_cues,
        fillers: DISTRACTORS[15..].to_vec(), bank_pool, ad0, base };

    // ---- the nights.
    std::fs::create_dir_all(&a.out).expect("out dir");
    let mut rows: Vec<SeedRow> = Vec::new();
    let mut seed_lines = Vec::new();
    // Per relation, PARA TRAINED − INIT hits over seeds (reported, does not decide).
    let mut rel_gain = [[0i32; 2]; 6];
    for &seed in &a.seeds {
        let t0 = Instant::now();
        let (mut st, pool, ranges, replay) = s.start(seed);
        let init = s.test(0, &st);
        let list = fc1::night_list(&vec![1; trained.len()], &ranges, replay);
        assert_eq!(list.len(), 2 * 3 * n_cues, "fact half = replay half = 3 × kept cues");
        let mut rng = fc1::night_rng(seed, 1);
        let t1 = Instant::now();
        let (ml, mk) = s.night(&mut st, &pool, &list, a.steps, &mut rng, &format!("QC-NIGHT seed {seed}"));
        let night_s = t1.elapsed().as_secs_f32();
        let tr = s.test(1, &st);
        for (fi, &r) in relation.iter().enumerate() { rel_gain[r][0] += tr.para[fi] as i32 - init.para[fi] as i32; rel_gain[r][1] += 1; }
        let r = SeedRow { seed, init_para: fc1::frac(&init.para), init_cue: fc1::frac(&init.cue), para: fc1::frac(&tr.para), cue: fc1::frac(&tr.cue),
            ctrl_para: tr.ctrl_para, ctrl_cue: tr.ctrl_cue, drift: tr.drift, init_cue_w5: None, cue_w5: None };
        let l = format!("seed {seed}: INIT para {:.1} cue {:.1} | TRAINED para {:.1} cue {:.1} | control TRAINED para {:.1} cue {:.1} | NLL drift {:+.4} | night {} updates in {:.0}s ({:.2}s/update), mean latent {ml:.3} kl {mk:.3}; per-fact para {}; seed total {:.0}s",
            r.init_para * 100.0, r.init_cue * 100.0, r.para * 100.0, r.cue * 100.0, r.ctrl_para * 100.0, r.ctrl_cue * 100.0, r.drift, a.steps, night_s,
            night_s / a.steps.max(1) as f32, tr.para.iter().map(|&b| if b { '1' } else { '0' }).collect::<String>(), t0.elapsed().as_secs_f32());
        eprintln!("{l}");
        seed_lines.push(l);
        rows.push(r);
        std::fs::write(a.out.join("rows.json"), serde_json::to_string_pretty(&rows).unwrap()).expect("rows.json");
    }

    // ---- summary and verdict.
    let pct = |x: f32| x * 100.0;
    let col = |f: &dyn Fn(&SeedRow) -> f32| rows.iter().map(f).collect::<Vec<f32>>();
    let (gp, sp) = fc1::gain(&col(&|r| r.para), &col(&|r| r.init_para));
    let (gc, sc) = fc1::gain(&col(&|r| r.cue), &col(&|r| r.init_cue));
    let mut out = vec![format!("{}E22 QC-NIGHT | {name}, {} trained facts, seeds {:?}, {} updates × {BATCH}, {n_cues} cues, w_latent 3 w_kl 1, replay, read trained (E19), teacher = E19's statement",
        if a.smoke { "SMOKE (not a result: the verdict below decides nothing) | " } else { "" }, trained.len(), a.seeds, a.steps)];
    out.extend(pool_lines.drain(..));
    out.push(ref_line);
    out.extend(seed_lines);
    out.push(format!("PARAPHRASE: INIT {:.1} TRAINED {:.1} → gain {:+.1} (pooled std {:.1})", pct(mean(&col(&|r| r.init_para))), pct(mean(&col(&|r| r.para))), pct(gp), pct(sp)));
    out.push(format!("CUE:        INIT {:.1} TRAINED {:.1} → gain {:+.1} (pooled std {:.1})", pct(mean(&col(&|r| r.init_cue))), pct(mean(&col(&|r| r.cue))), pct(gc), pct(sc)));
    out.push(format!("PARA gain per relation (TRAINED − INIT, within-arm; reported, does not decide): {}",
        RELATIONS.iter().zip(&rel_gain).map(|(n, g)| format!("{n} {:+.1}", 100.0 * g[0] as f32 / g[1].max(1) as f32)).collect::<Vec<_>>().join(", ")));
    out.push(format!("control (untrained facts), TRAINED − NONE: paraphrase {:+.1}, cue {:+.1}",
        pct(mean(&col(&|r| r.ctrl_para)) - ctrl_none.0), pct(mean(&col(&|r| r.ctrl_cue)) - ctrl_none.1)));
    out.push(format!("calibration NLL drift {:+.4} ± {:.4}", mean(&col(&|r| r.drift)), fc1::mean_std(&col(&|r| r.drift)).1));
    out.push("VERDICT (spec §3, QC-NIGHT vs E19-R from benchmarks/e20_dream/e19r.err; E19-R ran the GPU build, this run the CPU one):".into());
    let (vl, _) = e21::verdict_for("QC-NIGHT", &rows, &e21::e19r_rows(), ctrl_none.0, ctrl_none.1);
    out.extend(vl);
    let summary = out.join("\n") + "\n";
    print!("{summary}");
    std::fs::write(a.out.join("summary.txt"), &summary).expect("summary.txt");
}

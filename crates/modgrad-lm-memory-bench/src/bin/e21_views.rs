//! E21 (docs/design/e21-good-views-night.md, pre-registered 2026-11-03): good
//! views in the night. Arm GV-NIGHT only: E19's night (`bin/e18_dream` with
//! `E18_TRAIN_READ=1`, as E20's E19-R reproduced it) with each training
//! cue's teacher reading one of five wordings W0–W4 of the fact (context
//! "{wording}\n"), and the prefix cue of each W1–W4 added to E19's cues. W5 is
//! held out of everything and gives CUE-W5. E19-R's rows are from E20
//! (`modgrad_lm_memory_bench::e21::e19r_rows`), not re-run.
//!
//!   e21_views [--seeds 0,1,2|0-2] [--steps 600] [--out DIR] [--cache DIR] [--smoke] [--pool-only]
//!   (--pool-only: build and print the cue pool, then exit)
//!   RAYON_NUM_THREADS=4 MODGRAD_BACKEND=cpu nice -n 19 target/.../e21_views
//!
//! The night is fc1.rs's E19 machinery: `Session::start` (initial bank from
//! `SimpleRng(1000 + seed)` before anything else, then 3 filler lengths per
//! kept cue, then the replay items), a draw list with the fact half and the
//! replay half equal (`night_list`, every fact × 1), `Session::night`
//! (`student_grads`, read Adam 5e-4, bank Adam 3e-3, 8 items per update).
//! The update draws use `fc1::night_rng(seed, 1)`: the pool differs from
//! E19's, so its draws can't be E19's anyway.
//!
//! **Cues** (`e21::plan_cues`, amendment 1). Per trained fact: E19's
//! candidate texts (the prefix cue and the self-written questions, `rehearse`
//! on the statement), then the prefix (text before {X}) of each W1–W4 that
//! names the person. Each candidate is checked with E19's anchor rule under
//! every W0–W4; it is kept if at least one passes, and its teacher is drawn
//! uniformly among the passing wordings with a fixed rng (`e21::DRAW_SEED`),
//! shared by its three filler items and by all seeds. An E19-origin candidate
//! is kept only if it passes under W0, so the E19-origin kept set is exactly
//! E19's 46 cues (asserted, `e21::check_kept`); extra question cues would add
//! question practice, the form closest to PARA.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::{teacher, DistillConfig};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::rehearse::{prefix_cue, rehearse};
use modgrad_lm_memory::{FrozenLm, LmInputs, MemoryAdapter};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION, DISTRACTORS, LARGE_PER_RELATION};
use modgrad_lm_memory_bench::e21::{self, CueSource, SeedRow, WORDINGS, HELD_OUT, N_TRAIN};
use modgrad_lm_memory_bench::fc1::{self, Fc1Config, Session};

// E19's constants (bin/e18_dream.rs).
const L: usize = 22;
const HEADS: [usize; 4] = [9, 12, 14, 4];
const LATENT: usize = 27;
const M: usize = 64;
const BATCH: usize = 8;
const LR: f32 = 3e-3;
const READ_LR: f32 = 5e-4;

struct Args { seeds: Vec<u64>, steps: usize, out: PathBuf, cache: PathBuf, smoke: bool, pool_only: bool }

fn usage() -> ! {
    eprintln!("usage: e21_views [--seeds 0,1,2|0-2] [--steps 600] [--out DIR] [--cache DIR] [--smoke] [--pool-only]");
    std::process::exit(2)
}

fn args() -> Args {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let smoke = v.iter().any(|a| a == "--smoke");
    let mut a = Args { seeds: if smoke { vec![0] } else { vec![0, 1, 2] }, steps: if smoke { 20 } else { 600 },
        out: PathBuf::from(if smoke { "benchmarks/e21_views/smoke" } else { "benchmarks/e21_views" }), cache: PathBuf::from("benchmarks/e21_views/cache"), smoke, pool_only: false };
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
            "--cache" => { a.cache = PathBuf::from(val(i)); i += 1; }
            "--smoke" => {}
            "--pool-only" => a.pool_only = true,
            _ => usage(),
        }
        i += 1;
    }
    a
}

/// E19's candidate cue texts per fact (before the teacher check): its prefix
/// cue, then the self-written questions. Cached: `rehearse` generates.
fn e19_candidates(lm: &FrozenLm, trained: &[Fact], dir: &Path) -> Vec<Vec<String>> {
    let path = dir.join("e19_candidates.json");
    let key: Vec<String> = std::iter::once(lm.name.clone()).chain(trained.iter().map(|f| f.statement.clone())).collect();
    if let Ok(s) = std::fs::read_to_string(&path) {
        let (k, v): (Vec<String>, Vec<Vec<String>>) = serde_json::from_str(&s).expect("e19_candidates.json");
        if k == key { return v; }
        eprintln!("{}: cached candidates are for other facts or model; recomputing", path.display());
    }
    let t0 = Instant::now();
    let v: Vec<Vec<String>> = trained.iter().map(|f| {
        let mut t = vec![prefix_cue(&f.statement).expect("prefix cue")];
        for qa in rehearse(lm, &f.statement).qas { t.push(format!("Q: {}\nA:", qa.question)); }
        for x in &t { assert!(!x.to_lowercase().contains(&f.question.to_lowercase()), "training cue equals the evaluation question: {x}"); }
        t
    }).collect();
    eprintln!("E19 candidate cues generated in {:.0}s", t0.elapsed().as_secs_f32());
    std::fs::create_dir_all(dir).expect("cache dir");
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, serde_json::to_string(&(key, &v)).unwrap()).unwrap();
    std::fs::rename(&tmp, &path).unwrap();
    v
}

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
    eprintln!("E21 GV-NIGHT seeds {:?} steps {} | out {} | load {:.1}s", a.seeds, a.steps, a.out.display(), t_load.elapsed().as_secs_f32());

    // ---- the cue pool (amendment 1): every candidate checked under each of
    // W0–W4 with E19's anchor rule; its teacher drawn among the passing ones.
    let t0 = Instant::now();
    let cand = e19_candidates(&lm, &trained, &a.cache);
    let plan = e21::plan_cues(&trained, &relation, &cand);
    let mut targets: Vec<Vec<Vec<Option<Arc<modgrad_lm_memory::distill::Target>>>>> = Vec::new();
    let mut passes: Vec<Vec<[bool; N_TRAIN]>> = Vec::new();
    for ((f, &r), cs) in trained.iter().zip(&relation).zip(&plan) {
        let anchor = fc1::last_anchor(&f.statement);
        let (mut tf, mut pf) = (Vec::new(), Vec::new());
        for c in cs {
            let cue = lm.encode(&c.text);
            let mut p = [false; N_TRAIN];
            let tg: Vec<Option<Arc<_>>> = (0..N_TRAIN).map(|k| {
                let tg = teacher(&lm.model, &lm.encode(&e21::teacher_context(f, r, k)), &cue, &dcfg.latent);
                p[k] = fc1::passes_anchor(&lm, &tg, &anchor);
                p[k].then(|| Arc::new(tg))
            }).collect();
            tf.push(tg);
            pf.push(p);
        }
        targets.push(tf);
        passes.push(pf);
    }
    let draws = e21::draw_teachers(&e21::eligible(&plan, &passes));
    let kept = e21::keep_cues(&plan, &draws);
    let (n_e19, empty) = e21::check_kept(&plan, &passes, &kept);
    e21::assert_w5_absent(&trained, &relation, &kept);
    if name == "HuggingFaceTB/SmolLM2-360M" { assert_eq!(n_e19, 46, "E19's cue set on SmolLM2-360M is 46 cues (e19r.err)"); }
    let fact_cues: Vec<Vec<(String, Arc<modgrad_lm_memory::distill::Target>)>> = targets.iter().zip(&draws).zip(&plan)
        .map(|((tf, df), cs)| tf.iter().zip(df).zip(cs).filter_map(|((t, d), c)| d.map(|k| (c.text.clone(), t[k].clone().expect("drawn teacher passed")))).collect()).collect();
    drop(targets);
    let n_cues: usize = fact_cues.iter().map(|c| c.len()).sum();
    // Composition: [E19 prefix, E19 question, W1..W4 prefix] × [candidates, kept].
    let kind = |c: &CueSource| match c { CueSource::E19Prefix => 0, CueSource::E19Question => 1, CueSource::Wording(k) => 1 + k };
    let mut comp = [[0usize; 2]; 2 + N_TRAIN - 1];
    let mut spread = [[0usize; N_TRAIN]; 2 + N_TRAIN - 1];
    let mut pass_k = [0usize; N_TRAIN];
    let mut n_pass_hist = [0usize; N_TRAIN + 1];
    for ((cs, pf), df) in plan.iter().zip(&passes).zip(&draws) {
        for ((c, p), d) in cs.iter().zip(pf).zip(df) {
            let i = kind(&c.source);
            comp[i][0] += 1;
            if let Some(k) = d { comp[i][1] += 1; spread[i][*k] += 1; }
            for k in 0..N_TRAIN { pass_k[k] += p[k] as usize; }
            n_pass_hist[p.iter().filter(|&&x| x).count()] += 1;
        }
    }
    let names = ["E19 prefix", "E19 question", "W1 prefix", "W2 prefix", "W3 prefix", "W4 prefix"];
    let n_cand: usize = comp.iter().map(|x| x[0]).sum();
    let mut pool_lines = vec![
        format!("cue pool (amendment 1): {n_cues} kept of {n_cand} candidates over {} facts, built in {:.0}s; E19-origin cues kept: exactly E19's set (candidates passing under W0), {n_e19}",
            trained.len(), t0.elapsed().as_secs_f32()),
        format!("  facts without cues: {}", if empty.is_empty() { "none".to_string() } else { empty.iter().map(|&f| format!("{:?} (E19 had none either)", trained[f].statement)).collect::<Vec<_>>().join(", ") }),
        format!("  {:<13} {:>5} {:>5}   drawn teacher W0 W1 W2 W3 W4", "source", "cand", "kept"),
    ];
    for (i, n) in names.iter().enumerate() {
        pool_lines.push(format!("  {:<13} {:>5} {:>5}   {:>16}", n, comp[i][0], comp[i][1], spread[i].iter().map(|x| format!("{x:>2}")).collect::<Vec<_>>().join(" ")));
    }
    let tot: Vec<usize> = (0..N_TRAIN).map(|k| spread.iter().map(|r| r[k]).sum()).collect();
    pool_lines.push(format!("  {:<13} {:>5} {:>5}   {:>16}", "all", n_cand, n_cues, tot.iter().map(|x| format!("{x:>2}")).collect::<Vec<_>>().join(" ")));
    pool_lines.push(format!("  candidates passing under each wording: {}", (0..N_TRAIN).map(|k| format!("W{k} {}/{n_cand}", pass_k[k])).collect::<Vec<_>>().join(", ")));
    pool_lines.push(format!("  candidates by number of passing wordings 0..5: {n_pass_hist:?}"));
    pool_lines.push(format!("  items: {} fact items (3 filler lengths per cue) + {} replay = {}", 3 * n_cues, 3 * n_cues, 6 * n_cues));
    for l in &pool_lines { eprintln!("{l}"); }
    for (f, c) in trained.iter().zip(&kept).step_by(5) { eprintln!("  {} → {:?}", f.statement, c.iter().map(|x| format!("{} [W{}]", x.text, x.teacher)).collect::<Vec<_>>()); }
    if a.pool_only { for l in &pool_lines { println!("{l}"); } return; }

    // ---- references (seed-independent).
    let t0 = Instant::now();
    let base = Session::baseline(&lm, &trained, &control);
    // CUE-W5's prompt: the held-out wording's prefix (statements are unique: one fact per name).
    let w5_map: std::collections::HashMap<String, String> = all.iter().enumerate()
        .map(|(i, f)| (f.statement.clone(), e21::wording_prefix(WORDINGS[i / LARGE_PER_RELATION][HELD_OUT], &e21::person(f)).unwrap())).collect();
    assert_eq!(w5_map.len(), all.len());
    let w5p = |f: &Fact| w5_map[&f.statement].clone();
    let (w5p_tr, w5p_ct): (&dyn Fn(&Fact) -> String, &dyn Fn(&Fact) -> String) = (&w5p, &w5p);
    let none = LmInputs::default();
    let text = |f: &Fact| LmInputs { prefix: lm.encode(&format!("{}\n", f.statement)), ..Default::default() };
    let text_frac = |p: &dyn Fn(&Fact) -> String| fc1::frac(&trained.iter().map(|f| fc1::four_way_each(&lm, std::slice::from_ref(f), p, &text(f))[0]).collect::<Vec<_>>());
    let none_w5 = fc1::frac(&fc1::four_way_each(&lm, &trained, w5p_tr, &none));
    let ctrl_none_w5 = fc1::frac(&fc1::four_way_each(&lm, &control, w5p_ct, &none));
    let (text_para, text_cue, text_w5) = (text_frac(&fc1::para_prompt), text_frac(&fc1::cue_prompt), text_frac(w5p_tr));
    let ref_line = format!("NONE para {:.1} cue {:.1} cue-W5 {:.1} | TEXT (W0 in context) para {:.1} cue {:.1} cue-W5 {:.1} | control NONE para {:.1} cue {:.1} cue-W5 {:.1} | calib NLL {:.3} ({:.0}s)",
        fc1::frac(&base.none_para) * 100.0, fc1::frac(&base.none_cue) * 100.0, none_w5 * 100.0, text_para * 100.0, text_cue * 100.0, text_w5 * 100.0,
        base.ctrl_none_para * 100.0, base.ctrl_none_cue * 100.0, ctrl_none_w5 * 100.0, base.nll_none, t0.elapsed().as_secs_f32());
    eprintln!("{ref_line}");

    let cfg = Fc1Config { layer: L, heads: HEADS.to_vec(), m: M, batch: BATCH, bank_lr: LR, read_lr: READ_LR, steps: a.steps, days: 1 };
    let ctrl_none = (base.ctrl_none_para, base.ctrl_none_cue);
    let s = Session { lm: &lm, cfg, dcfg, trained: &trained, control: &control, relation: relation.clone(), fact_cues,
        fillers: DISTRACTORS[15..].to_vec(), bank_pool, ad0, base };

    // ---- the nights.
    std::fs::create_dir_all(&a.out).expect("out dir");
    let mut rows: Vec<SeedRow> = Vec::new();
    let mut seed_lines = Vec::new();
    let mut ctrl_w5 = Vec::new();
    for &seed in &a.seeds {
        let t0 = Instant::now();
        let (mut st, pool, ranges, replay) = s.start(seed);
        let init = s.test(0, &st);
        let init_w5 = fc1::frac(&fc1::four_way_each(&lm, &trained, w5p_tr, &fc1::with_bank(&st.read, Some(&st.bank))));
        let list = fc1::night_list(&vec![1; trained.len()], &ranges, replay);
        assert_eq!(list.len(), 2 * 3 * n_cues, "fact half = replay half = 3 × kept cues");
        let mut rng = fc1::night_rng(seed, 1);
        let t1 = Instant::now();
        let (ml, mk) = s.night(&mut st, &pool, &list, a.steps, &mut rng, &format!("GV-NIGHT seed {seed}"));
        let night_s = t1.elapsed().as_secs_f32();
        let tr = s.test(1, &st);
        let inp = fc1::with_bank(&st.read, Some(&st.bank));
        let tr_w5 = fc1::frac(&fc1::four_way_each(&lm, &trained, w5p_tr, &inp));
        let ct_w5 = fc1::frac(&fc1::four_way_each(&lm, &control, w5p_ct, &inp));
        ctrl_w5.push(ct_w5);
        let r = SeedRow { seed, init_para: fc1::frac(&init.para), init_cue: fc1::frac(&init.cue), para: fc1::frac(&tr.para), cue: fc1::frac(&tr.cue),
            ctrl_para: tr.ctrl_para, ctrl_cue: tr.ctrl_cue, drift: tr.drift, init_cue_w5: Some(init_w5), cue_w5: Some(tr_w5) };
        let l = format!("seed {seed}: INIT para {:.1} cue {:.1} cue-W5 {:.1} | TRAINED para {:.1} cue {:.1} cue-W5 {:.1} | control TRAINED para {:.1} cue {:.1} cue-W5 {:.1} | NLL drift {:+.4} | night {} updates in {:.0}s ({:.2}s/update), mean latent {ml:.3} kl {mk:.3}; seed total {:.0}s",
            r.init_para * 100.0, r.init_cue * 100.0, init_w5 * 100.0, r.para * 100.0, r.cue * 100.0, tr_w5 * 100.0,
            r.ctrl_para * 100.0, r.ctrl_cue * 100.0, ct_w5 * 100.0, r.drift, a.steps, night_s, night_s / a.steps.max(1) as f32, t0.elapsed().as_secs_f32());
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
    let (gw, sw) = fc1::gain(&col(&|r| r.cue_w5.unwrap()), &col(&|r| r.init_cue_w5.unwrap()));
    let mut out = vec![
        format!("{}E21 GV-NIGHT | {name}, {} trained facts, seeds {:?}, {} updates × {BATCH}, {n_cues} cues, w_latent 3 w_kl 1, replay, read trained (E19), teacher wordings W0–W4, W5 held out",
            if a.smoke { "SMOKE (not a result: the verdict below decides nothing) | " } else { "" }, trained.len(), a.seeds, a.steps),
    ];
    out.extend(pool_lines.drain(..));
    out.push(ref_line);
    out.extend(seed_lines);
    out.push(format!("PARAPHRASE: INIT {:.1} TRAINED {:.1} → gain {:+.1} (pooled std {:.1})", pct(mean(&col(&|r| r.init_para))), pct(mean(&col(&|r| r.para))), pct(gp), pct(sp)));
    out.push(format!("CUE:        INIT {:.1} TRAINED {:.1} → gain {:+.1} (pooled std {:.1})", pct(mean(&col(&|r| r.init_cue))), pct(mean(&col(&|r| r.cue))), pct(gc), pct(sc)));
    out.push(format!("CUE-W5:     NONE {:.1} INIT {:.1} TRAINED {:.1} → gain {:+.1} (pooled std {:.1})", pct(none_w5),
        pct(mean(&col(&|r| r.init_cue_w5.unwrap()))), pct(mean(&col(&|r| r.cue_w5.unwrap()))), pct(gw), pct(sw)));
    out.push(format!("control (untrained facts), TRAINED − NONE: paraphrase {:+.1}, cue {:+.1}, cue-W5 {:+.1}",
        pct(mean(&col(&|r| r.ctrl_para)) - ctrl_none.0), pct(mean(&col(&|r| r.ctrl_cue)) - ctrl_none.1), pct(mean(&ctrl_w5) - ctrl_none_w5)));
    out.push(format!("calibration NLL drift {:+.4} ± {:.4}", mean(&col(&|r| r.drift)), fc1::mean_std(&col(&|r| r.drift)).1));
    out.push("VERDICT (spec §3, GV-NIGHT vs E19-R from benchmarks/e20_dream/e19r.err; E19-R ran the GPU build, this run the CPU one):".into());
    let (vl, _) = e21::verdict(&rows, &e21::e19r_rows(), ctrl_none.0, ctrl_none.1);
    out.extend(vl);
    let summary = out.join("\n") + "\n";
    print!("{summary}");
    std::fs::write(a.out.join("summary.txt"), &summary).expect("summary.txt");
}

fn mean(v: &[f32]) -> f32 { fc1::mean_std(v).0 }

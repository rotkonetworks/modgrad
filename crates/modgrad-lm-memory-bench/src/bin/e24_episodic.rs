//! E24 (docs/design/e24-episodic.md, pre-registered 2026-11-04): the
//! episodic tier on FC-1's schedule. No gradient anywhere: each arriving
//! cohort's statements are stored once in `EpisodeStore` (`what` = the
//! frozen model's mean hidden state after block 22); a test prompt recalls
//! the nearest episode and its statement is read in context. FC-1's facts,
//! cohorts (`fc1::cohorts`), prompts and 4-way scoring; the bank's rows are
//! FC-1's json, compared in `--verdict`.
//!
//!   e24_episodic [--seeds 0,1,2] [--out DIR]       # runs and prints the verdict
//!
//! Amendment 1 (after the first launch's retrieval@1 was 0): the key is the
//! mean of block-8 states over the tokens after the first, minus the
//! calibration mean, and ALWAYS reads by `EpisodeStore::nearest_dense`.
//! GATED still uses the store's kWTA `peek`, as registered (reported only).

use std::path::PathBuf;
use std::time::Instant;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::bench::{fact_set_large, Fact, CALIBRATION};
use modgrad_lm_memory_bench::fc1::{self, SeedRun, COHORTS};
use modgrad_lm_memory_bench::keys25::{Key, KeyIndex};
use modgrad_memory::episode::{Affect, Cue, EncoderId, EpisodeId, EpisodeStore, Facet, Precision, Recall, StoreConfig};
use serde::Serialize;

/// Key layer (amendment 1: chosen on held-out facts by `bin/e24_keys`).
const L: usize = 8;
const DAYS: usize = 7;

#[derive(Serialize, Default, Clone)]
struct Test { day: usize, cue: Vec<bool>, para: Vec<bool>, gated_cue: Vec<bool>, gated_para: Vec<bool>, ret_cue: Vec<bool>, ret_para: Vec<bool>,
    ctrl_cue: f32, ctrl_para: f32, gated_ctrl_cue: f32, gated_ctrl_para: f32, drift: f32, gated_drift: f32, gate_rate: f32 }

#[derive(Serialize)]
struct Run { seed: u64, cohort: Vec<usize>, tests: Vec<Test> }

struct Mem<'a> { lm: &'a FrozenLm, store: EpisodeStore, text: Vec<(EpisodeId, String)>, enc: EncoderId, where_: Facet, centre: Vec<f32>,
    /// E25: the ALWAYS read by an `e25-keys.md` key instead of the store's dense K0.
    keyed: Option<(Key, KeyIndex<'a>)>,
    /// `--via-store`: the key's fixed vector is the store's `what` facet and the
    /// ALWAYS read is `EpisodeStore::nearest_dense` (the SDK path), not `KeyIndex`.
    via_store: bool }

impl Mem<'_> {
    fn key(&self, text: &str) -> Facet {
        if self.via_store {
            let (k, ix) = self.keyed.as_ref().expect("--via-store needs --key");
            return Facet { enc: self.enc.clone(), v: ix.facet(*k, text) };
        }
        let d = self.lm.model.config.model_dim.get();
        // Amendment 1: mean over tokens after the first, minus the calibration mean.
        let h = self.lm.token_hidden(&self.lm.encode(text), L);
        let rows: Vec<&[f32]> = h.chunks(d).skip(1).collect();
        let mut v: Vec<f32> = self.centre.iter().map(|c| -c).collect();
        for r in &rows { for (a, x) in v.iter_mut().zip(*r) { *a += x / rows.len() as f32; } }
        Facet { enc: self.enc.clone(), v }
    }
    fn put(&mut self, statement: &str) {
        let id = self.store.store(self.key(statement), self.where_.clone(), Affect::default()).expect("store");
        self.text.push((id, statement.to_string()));
        if let Some((_, ix)) = &mut self.keyed { ix.add(statement); }
    }
    fn payload(&self, id: EpisodeId) -> &str { &self.text.iter().find(|(i, _)| *i == id).expect("payload").1 }
    /// (ALWAYS: nearest statement, GATED: statement on a Hit) for a prompt.
    fn read(&self, prompt: &str) -> (Option<String>, Option<String>) {
        if self.text.is_empty() { return (None, None); }
        let cue = Cue { what: Some(self.key(prompt)), ..Default::default() };
        let near = match &self.keyed {
            Some((k, ix)) if !self.via_store => ix.nearest(*k, prompt).map(|i| self.text[i].1.clone()),
            _ => self.store.nearest_dense(&cue, 1).expect("nearest").first().map(|(id, _)| self.payload(*id).to_string()),
        };
        let gated = match self.store.peek(&cue).expect("peek") { Recall::Hit { id, .. } => Some(self.payload(id).to_string()), _ => None };
        (near, gated)
    }
}

fn inputs(lm: &FrozenLm, ctx: &Option<String>) -> LmInputs {
    LmInputs { prefix: ctx.as_ref().map(|s| lm.encode(&format!("{s}\n"))).unwrap_or_default(), ..Default::default() }
}

fn main() {
    let v: Vec<String> = std::env::args().skip(1).collect();
    let val = |k: &str| v.iter().position(|a| a == k).and_then(|i| v.get(i + 1).cloned());
    let seeds: Vec<u64> = val("--seeds").map(|s| s.split(',').map(|x| x.trim().parse().unwrap()).collect()).unwrap_or(vec![0, 1, 2]);
    let key = val("--key").map(|k| Key::parse(&k).unwrap_or_else(|| panic!("--key K0..K5")));
    let via_store = v.iter().any(|a| a == "--via-store");
    let out = PathBuf::from(val("--out").unwrap_or_else(|| "benchmarks/e24_episodic".into()));
    std::fs::create_dir_all(&out).unwrap();
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 1024, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();

    let all = fact_set_large(0);
    let trained: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f.clone()).collect();
    let relation: Vec<usize> = (0..all.len()).filter(|i| i % 15 < 5).map(|i| i / 15).collect();
    let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();
    let distract: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (10..15).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();
    assert_eq!((trained.len(), control.len(), distract.len()), (30, 30, 30));

    let none = LmInputs::default();
    let nll = |inp_for: &dyn Fn(&str) -> LmInputs| -> f32 {
        CALIBRATION.iter().map(|t| { let toks = lm.encode(t); -lm.score(&toks[..1], &[toks[1..].to_vec()], &inp_for(t))[0] }).sum::<f32>() / CALIBRATION.len() as f32
    };
    let nll_none = nll(&|_| none.clone());
    let one = |f: &Fact, prompt: &dyn Fn(&Fact) -> String, ctx: &Option<String>| fc1::four_way_each(&lm, std::slice::from_ref(f), prompt, &inputs(&lm, ctx))[0];

    // Calibration mean of the key layer's states (tokens after the first): the key's centre.
    let crows: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), L).chunks(d).skip(1).flat_map(|r| r.to_vec()).collect::<Vec<f32>>()).collect();
    let nc = crows.len() / d;
    let mut centre = vec![0.0f32; d];
    for r in crows.chunks(d) { for (a, x) in centre.iter_mut().zip(r) { *a += x / nc as f32; } }
    let mut summary = Vec::new();
    for &seed in &seeds {
        let t0 = Instant::now();
        let cohort = fc1::cohorts(&relation, seed);
        // Via the store, the facet is the key's fixed vector: K5 is [unit(block-8 mean) ; unit(block-28
        // last token)], 2·d wide (EncoderId version 3 marks the two-layer key; `layer` names block 8).
        let (enc, what_dim) = match (via_store, key) {
            (true, Some(Key::K5)) => (EncoderId { model: name.into(), layer: 8, precision: Precision::Bf16, version: 3 }, 2 * d),
            (true, Some(Key::K0)) | (true, Some(Key::K2)) => (EncoderId { model: name.into(), layer: 8, precision: Precision::Bf16, version: 4 + key.unwrap() as u32 }, d),
            (true, k) => panic!("--via-store supports --key K0, K2 or K5, got {k:?}"),
            (false, _) => (EncoderId { model: name.into(), layer: L as u16, precision: Precision::Bf16, version: 2 }, d),
        };
        let wenc = EncoderId { model: "constant".into(), layer: 0, precision: Precision::F32, version: 1 };
        let mut mem = Mem { lm: &lm, store: EpisodeStore::new(StoreConfig::new(256, enc.clone(), what_dim, wenc.clone(), 1)), text: Vec::new(), enc, where_: Facet { enc: wenc, v: vec![1.0] }, centre: centre.clone(),
            keyed: key.map(|k| (k, KeyIndex::new(&lm, CALIBRATION))), via_store };
        let mut run = Run { seed, cohort: cohort.clone(), tests: Vec::new() };
        for day in 1..=DAYS {
            // Test day d before night d (FC-1's order). Day 1's test is before any write.
            let mut t = Test { day, ..Default::default() };
            for f in &trained {
                for (prompt, hit, gate, ret) in [(&fc1::cue_prompt as &dyn Fn(&Fact) -> String, &mut t.cue, &mut t.gated_cue, &mut t.ret_cue),
                                                 (&fc1::para_prompt, &mut t.para, &mut t.gated_para, &mut t.ret_para)] {
                    let (near, gated) = mem.read(&prompt(f));
                    ret.push(near.as_deref() == Some(f.statement.as_str()));
                    hit.push(one(f, prompt, &near));
                    gate.push(one(f, prompt, &gated));
                }
            }
            let (mut cc, mut cp, mut gc, mut gp, mut gates, mut reads) = (0, 0, 0, 0, 0, 0);
            for f in &control {
                for (k, prompt) in [&fc1::cue_prompt as &dyn Fn(&Fact) -> String, &fc1::para_prompt].into_iter().enumerate() {
                    let (near, gated) = mem.read(&prompt(f));
                    reads += 1; gates += gated.is_some() as usize;
                    let (a, b) = (one(f, prompt, &near) as usize, one(f, prompt, &gated) as usize);
                    if k == 0 { cc += a; gc += b; } else { cp += a; gp += b; }
                }
            }
            let n = control.len() as f32;
            (t.ctrl_cue, t.ctrl_para, t.gated_ctrl_cue, t.gated_ctrl_para) = (cc as f32 / n, cp as f32 / n, gc as f32 / n, gp as f32 / n);
            t.gate_rate = gates as f32 / reads.max(1) as f32;
            t.drift = nll(&|s| inputs(&lm, &mem.read(s).0)) - nll_none;
            t.gated_drift = nll(&|s| inputs(&lm, &mem.read(s).1)) - nll_none;
            let line = format!("seed {seed} test {day}: {} | ret@1 cue {:.0} para {:.0} | control cue {:.1} para {:.1} (gated {:.1}/{:.1}) | drift {:+.4} (gated {:+.4}, gate rate {:.0}%) | store {}",
                (0..COHORTS).map(|c| { let ix: Vec<usize> = (0..30).filter(|&i| cohort[i] == c).collect();
                    let p = |v: &[bool]| 100.0 * ix.iter().filter(|&&i| v[i]).count() as f32 / ix.len() as f32;
                    format!("{} cue {:.0} para {:.0}", (b'A' + c as u8) as char, p(&t.cue), p(&t.para)) }).collect::<Vec<_>>().join(" | "),
                fc1::frac(&t.ret_cue) * 100.0, fc1::frac(&t.ret_para) * 100.0, t.ctrl_cue * 100.0, t.ctrl_para * 100.0, t.gated_ctrl_cue * 100.0, t.gated_ctrl_para * 100.0,
                t.drift, t.gated_drift, t.gate_rate * 100.0, mem.text.len());
            eprintln!("{line}");
            run.tests.push(t);
            if day == 1 { for f in &distract { mem.put(&f.statement); } }
            // Night d: the cohort arriving on day d is written once.
            for (i, f) in trained.iter().enumerate() { if fc1::arrival(cohort[i]) == day { mem.put(&f.statement); } }
        }
        std::fs::write(out.join(format!("seed{seed}.json")), serde_json::to_string_pretty(&run).unwrap()).unwrap();
        eprintln!("seed {seed} done in {:.0}s", t0.elapsed().as_secs_f32());
        summary.push(run);
    }

    // ---- verdict (spec §3) against FC-1's rows.
    let load = |arm: &str| -> Vec<SeedRun> { seeds.iter().map(|s| serde_json::from_str(&std::fs::read_to_string(format!("benchmarks/fc1_sessions/gpu/{arm}/seed{s}.json")).unwrap()).unwrap()).collect() };
    let (study, massed) = (load("study"), load("massed"));
    let ep = |f: &dyn Fn(&Test) -> f32| summary.iter().map(|r| f(&r.tests[DAYS - 1])).collect::<Vec<f32>>();
    let bank = |rs: &[SeedRun], para: bool| rs.iter().map(|r| fc1::frac(if para { &r.tests[DAYS - 1].para } else { &r.tests[DAYS - 1].cue })).collect::<Vec<f32>>();
    let pct = |x: f32| x * 100.0;
    let m = |v: &[f32]| fc1::mean_std(v).0;
    let e_para = ep(&|t| fc1::frac(&t.para));
    let e_cue = ep(&|t| fc1::frac(&t.cue));
    let mut lines = vec![format!("E24 EPISODIC (ALWAYS read{}), seeds {seeds:?}, test {DAYS}", key.map_or(String::new(), |k| format!(", E25 key {} {}", k.name(), k.label())))];
    for (n, b) in [("STUDY-ALL", &study), ("MASSED", &massed)] {
        let (dp, sp) = fc1::gain(&e_para, &bank(b, true));
        let (dc, sc) = fc1::gain(&e_cue, &bank(b, false));
        lines.push(format!("  vs {n}: para {:.1} vs {:.1} → Δ {:+.1} (pooled std {:.1}); cue {:.1} vs {:.1} → Δ {:+.1} (std {:.1})",
            pct(m(&e_para)), pct(m(&bank(b, true))), pct(dp), pct(sp), pct(m(&e_cue)), pct(m(&bank(b, false))), pct(dc), pct(sc)));
    }
    let ctrl_none_cue = fc1::frac(&fc1::four_way_each(&lm, &control, &fc1::cue_prompt, &none));
    let ctrl_none_para = fc1::frac(&fc1::four_way_each(&lm, &control, &fc1::para_prompt, &none));
    let (cc, cp) = (m(&ep(&|t| t.ctrl_cue)) - ctrl_none_cue, m(&ep(&|t| t.ctrl_para)) - ctrl_none_para);
    let (gcc, gcp) = (m(&ep(&|t| t.gated_ctrl_cue)) - ctrl_none_cue, m(&ep(&|t| t.gated_ctrl_para)) - ctrl_none_para);
    lines.push(format!("  control TRAINED − NONE (cue/para): ALWAYS {:+.1}/{:+.1}, GATED {:+.1}/{:+.1}", pct(cc), pct(cp), pct(gcc), pct(gcp)));
    lines.push(format!("  drift test {DAYS}: ALWAYS {:+.4}, GATED {:+.4} (gate rate {:.0}%)", m(&ep(&|t| t.drift)), m(&ep(&|t| t.gated_drift)), pct(m(&ep(&|t| t.gate_rate)))));
    lines.push(format!("  GATED recall test {DAYS}: para {:.1} cue {:.1}; retrieval@1 cue {:.1} para {:.1}", pct(m(&ep(&|t| fc1::frac(&t.gated_para)))), pct(m(&ep(&|t| fc1::frac(&t.gated_cue)))),
        pct(m(&ep(&|t| fc1::frac(&t.ret_cue)))), pct(m(&ep(&|t| fc1::frac(&t.ret_para))))));
    let coh = |r: &Run, day: usize| { let ix: Vec<usize> = (0..30).filter(|&i| r.cohort[i] == 0).collect(); ix.iter().filter(|&&i| r.tests[day - 1].cue[i]).count() as f32 / ix.len() as f32 };
    lines.push(format!("  interference cohort A cue: test 3 − test 2 {:+.1}, test 4 − test 2 {:+.1}",
        pct(m(&summary.iter().map(|r| coh(r, 3) - coh(r, 2)).collect::<Vec<_>>())), pct(m(&summary.iter().map(|r| coh(r, 4) - coh(r, 2)).collect::<Vec<_>>()))));
    let (dp, sp) = fc1::gain(&e_para, &bank(&study, true));
    let word = if dp >= 0.10 && dp > 2.0 * sp && cc.abs() <= 0.10 && cp.abs() <= 0.10 { "REFERENCE HOLDS" } else if dp < 0.10 { "NO" } else { "INCONCLUSIVE" };
    lines.push(format!("  → {word} (primary: para vs STUDY-ALL; control ±10)"));
    let s = lines.join("\n") + "\n";
    print!("{s}");
    std::fs::write(out.join("summary.txt"), &s).unwrap();
}

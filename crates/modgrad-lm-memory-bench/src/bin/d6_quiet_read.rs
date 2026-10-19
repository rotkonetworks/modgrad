//! D6 (ctm-lm.md §15): retrain the 3B moment K/V read to stay quiet off-cue.
//! D2: on SmolLM3-3B the read costs +0.136 nats on unrelated text once
//! context is present. E20's off-cue replay never showed it that case: its
//! filler cue had nothing before it, and on 3B any prefix is welcome
//! context there (E20 drift −1.02 vs none), so the plain-model teacher
//! rewarded the read for being read. D4: a fixed logit bias on the memory
//! trades the drift against recall. Here the read learns both: off-cue
//! replay in context (memory present, neutral text, then an unrelated
//! sentence; teacher = the plain model on the same text) and a learned
//! per-layer gate (`kv_read::KvGate`, a logit bias on the memory rows per
//! read layer, trained with the projections, which can learn to overcome it
//! where the cue asks for memory).
//!   cargo run --release -p modgrad-lm-memory-bench --bin d6_quiet_read   (D6_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM3-3B bf16, weights on the GPU, moments after block 25, read into
//!   26–35, latent block 30, loss §11 (latent + KL, weights 1 / 1), as E20.
//! - Start: E20's trained read (benchmarks/e20_kv_read_3b/read_seed0.bin),
//!   gate 0 at every layer. Trained: projections (Adam 2e-4) and gate (Adam
//!   1e-2). 600 steps × batch 8, 1 seed. Budget: one run, ≤ 3 GPU hours
//!   including capture and evaluation; no second run under this
//!   registration.
//! - Batch (training timelines 0–159 only, none from any evaluation world):
//!   3 on-cue (E9's recipe: question + gold, the resolved turns' moments,
//!   half the time with 1–6 other turns; teacher = the lived conversation);
//!   2 off-cue as E20 (a `TRAIN_FILLER` sentence alone, 1–6 random moments,
//!   plain teacher); 3 off-cue in context (2–5 `TRAIN_FILLER` sentences as
//!   context, then another one as the cue, 1–6 random moments; teacher = the
//!   plain model on context + cue). E20 had 4 on / 4 off, none in context.
//! - Evaluation (dev worlds 0–7): recall = E9's questions, resolved moments,
//!   calibrated 4-way (E20's KV-1 measure), TEXT-1 beside; drift = D2's
//!   items and measure (CTX+KV − CTX, nats). Arms: E20 (ungated), D6 (read +
//!   gate), D6-NO-GATE (D6's projections, gate removed: which part did it).
//!   Held-out worlds 0–7: the same, reported (no bar).
//! - THE READ STAYS QUIET if D6's dev drift ≤ +0.05, KV READS (KV-1 ≥
//!   TEXT-1 − 10 in every category, e11_kv_read.rs's bar), and D6's mean
//!   recall within 2 points of E20's.
//! - Predictions: the gate settles around −1.5 (lower layers more negative
//!   than upper ones); D6 drift ≈ +0.03, recall within 1 point of E20;
//!   D6-NO-GATE drifts more than D6 but less than E20 (≈ +0.08): both parts
//!   contribute.
//!
//! RESULT (2026-10-19, 1 seed, ~2.5 GPU hours: capture 9.5 min, 600 steps
//! at ~8.5 s, evaluation ~55 min): THE READ STAYS QUIET: YES. Dev: D6 drift
//! +0.028 (E20 +0.136), recall 100 in every category (E20 99.7, TEXT-1 100).
//! Held-out (no bar): drift +0.008 (E20 +0.104), recall 95.8 (E20 96.9,
//! TEXT-1 99.0; Current 91.7 and Previous 89.6 vs E20's 93.8 / 93.8). The
//! gate is not what did it: D6-NO-GATE (the same projections, gate
//! removed) drifts *less* (+0.018 dev, +0.001 held-out) and recalls as well
//! or better (100 dev, 97.4 held-out). The in-context off-cue replay taught
//! the projections themselves to be quiet once text is present; the gate
//! drifted to −0.3…−0.9 (lowest layers 26/28 and 31–33) and only costs a
//! little recall on held-out. Wrong predictions: gate ≈ −1.5 (−0.65 mean);
//! D6-NO-GATE ≈ +0.08 (it is the quietest arm); "both parts contribute"
//! (only the replay does). Use D6's projections without the gate.

use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::distill::{student_input, teacher, DistillConfig, StudentInput, Target};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::kv_read::{kv_gated_grads, GateAdam, KvGate, KvReadAdam, KvReadGrads, MomentKvRead};
use modgrad_lm_memory::{FrozenLm, LmInputs, ReadPath, Recalled, TextRead};
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS, TRAIN_FILLER};
use modgrad_lm_memory_bench::moment_read::{cue, lived, world, World};
use modgrad_lm_memory_bench::timeline::{heldout_timeline, timeline, training_timeline, Timeline, KINDS};

const LAYER: usize = 25;
const LATENT: usize = 30;
const BATCH: usize = 8;
const STEPS: usize = 600;
const LR: f32 = 2e-4;
const GATE_LR: f32 = 1e-2;

fn rows_of(w: &World, turns: &[usize]) -> Vec<f32> { turns.iter().flat_map(|&i| w.moments[i].rows.clone()).collect() }
fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn inputs(read: &MomentKvRead, gate: Option<&KvGate>, rows: &[f32], prefix: Vec<u32>) -> LmInputs {
    LmInputs { prefix, kv_prefix: Some(Arc::new(read.prepare(rows))), kv_layer_bias: gate.map(|g| g.layer_bias(read)).unwrap_or_default(), ..Default::default() }
}

/// Recall per kind (calibrated 4-way, resolved moments) and D2's drift.
struct Eval { text1: [f32; 6], arms: Vec<([f32; 6], f32)> }

fn evaluate(lm: &FrozenLm, worlds: &[World], arms: &[(&MomentKvRead, Option<&KvGate>)]) -> Eval {
    let neutral_all: Vec<u32> = DISTRACTORS.iter().flat_map(|t| lm.encode(&format!("{t}\n"))).collect();
    let cal: Vec<Vec<u32>> = CALIBRATION.iter().map(|t| lm.encode(t)).collect();
    let nll = |inp: &LmInputs| cal.iter().map(|k| -lm.score(&k[..1], &[k[1..].to_vec()], inp)[0] as f64).sum::<f64>() / cal.len() as f64;
    let none = LmInputs::default();
    let (mut text1, mut hits, mut n) = ([0usize; 6], vec![[0usize; 6]; arms.len()], [0usize; 6]);
    let mut drift = vec![0f64; arms.len()];
    let mut items = 0usize;
    for (wi, w) in worlds.iter().enumerate() {
        for q in &w.t.questions {
            if q.resolved.is_empty() { continue; }
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            n[k] += 1;
            let prior = scores(lm, &none, &q.text, &q.candidates);
            let right = |inp: &LmInputs| argmax(&scores(lm, inp, &q.text, &q.candidates).iter().zip(&prior).map(|(a, c)| a - c).collect::<Vec<_>>()) == 0;
            let notes = TextRead.inputs(lm, &Recalled { texts: q.resolved.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() });
            text1[k] += right(&notes) as usize;
            let rows = rows_of(w, &q.resolved);
            for (a, (r, g)) in arms.iter().enumerate() { hits[a][k] += right(&inputs(r, *g, &rows, Vec::new())) as usize; }
        }
        // D2's items (same seeds).
        let mut rng = SimpleRng::new(0xD1_0000 + wi as u64);
        for _ in 0..4 {
            let mut turns: Vec<usize> = Vec::new();
            while turns.len() < 6 { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } }
            let rows = rows_of(w, &turns);
            let notes = TextRead.inputs(lm, &Recalled { texts: turns.iter().map(|&t| w.t.turns[t].stamped()).collect(), ..Default::default() });
            let ctx: Vec<u32> = neutral_all[..notes.prefix.len().min(neutral_all.len())].to_vec();
            let base = nll(&LmInputs { prefix: ctx.clone(), ..Default::default() });
            for (a, (r, g)) in arms.iter().enumerate() { drift[a] += nll(&inputs(r, *g, &rows, ctx.clone())) - base; }
            items += 1;
        }
        eprintln!("eval world {wi}: drift {:?}", drift.iter().map(|d| (d / items as f64) as f32).collect::<Vec<_>>());
    }
    let pct = |h: &[usize; 6]| { let mut o = [0f32; 6]; for k in 0..6 { o[k] = 100.0 * h[k] as f32 / n[k].max(1) as f32; } o };
    Eval { text1: pct(&text1), arms: hits.iter().zip(&drift).map(|(h, d)| (pct(h), (d / items as f64) as f32)).collect() }
}

fn main() {
    let name = "HuggingFaceTB/SmolLM3-3B";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("D6_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { let b = model.upload_weights_to_device().expect("upload"); eprintln!("D6_GPU: {:.2} GB resident", b as f64 / 1e9); }
        #[cfg(not(feature = "rocm"))]
        panic!("D6_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let (stored, e20): (String, MomentKvRead) = bincode::deserialize(&std::fs::read("benchmarks/e20_kv_read_3b/read_seed0.bin").expect("E20 read")).expect("decode");
    assert_eq!(stored, name);
    assert_eq!(e20.from, LAYER);
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let cfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let t0 = Instant::now();
    let train: Vec<World> = (0..160).map(|w| world(&lm, LAYER, training_timeline(w))).collect();
    eprintln!("training moments captured in {:.0}s", t0.elapsed().as_secs_f32());
    let filler: Vec<Vec<u32>> = TRAIN_FILLER.iter().map(|t| lm.encode(t)).collect();
    let filler_nl: Vec<Vec<u32>> = TRAIN_FILLER.iter().map(|t| lm.encode(&format!("{t}\n"))).collect();

    let mut read = e20.clone();
    let mut gate = KvGate::uniform(&read, 0.0);
    let mut opt = KvReadAdam::new(&read, LR);
    let mut gopt = GateAdam::new(&gate, GATE_LR);
    let mut rng = SimpleRng::new(0xD6_0000);
    let t1 = Instant::now();
    for step in 0..STEPS {
        let mut g: Option<KvReadGrads> = None;
        let mut dgate = vec![0f32; gate.bias.len()];
        let (mut lat, mut kl) = ([0f32; 3], [0f32; 3]);
        for b in 0..BATCH {
            let w = &train[rng.below(train.len())];
            let random_turns = |rng: &mut SimpleRng| -> Vec<usize> { (0..1 + rng.below(6)).map(|_| rng.below(w.t.turns.len())).collect() };
            // 0: on-cue, 1: off-cue alone, 2: off-cue in context.
            let (kind, inp, tg, rows): (usize, StudentInput, Target, Vec<f32>) = match b {
                0 | 3 | 6 => {
                    let q = &w.t.questions[rng.below(w.t.questions.len())];
                    let mut turns = q.resolved.clone();
                    if rng.below(2) == 0 { for _ in 0..1 + rng.below(6) { let j = rng.below(w.t.turns.len()); if !turns.contains(&j) { turns.push(j); } } }
                    let c = lm.encode(&cue(&q.text, &q.candidates[0]));
                    (0, student_input(&lm.model, LAYER, &[], &c), teacher(&lm.model, &lm.encode(&lived(w, &q.resolved)), &c, &cfg.latent), rows_of(w, &turns))
                }
                1 | 4 => {
                    let c = &filler[rng.below(filler.len())];
                    (1, student_input(&lm.model, LAYER, &[], c), teacher(&lm.model, &[], c, &cfg.latent), rows_of(w, &random_turns(&mut rng)))
                }
                _ => {
                    let mut picked: Vec<usize> = Vec::new();
                    let nctx = 2 + rng.below(4);
                    while picked.len() < nctx + 1 { let j = rng.below(filler.len()); if !picked.contains(&j) { picked.push(j); } }
                    let ctx: Vec<u32> = picked[..nctx].iter().flat_map(|&j| filler_nl[j].clone()).collect();
                    let c = &filler[picked[nctx]];
                    (2, student_input(&lm.model, LAYER, &ctx, c), teacher(&lm.model, &ctx, c, &cfg.latent), rows_of(w, &random_turns(&mut rng)))
                }
            };
            let (p, gr, dg) = kv_gated_grads(&lm.model, &read, &gate, &rows, &inp, &tg, &cfg);
            lat[kind] += p.latent;
            kl[kind] += p.kl;
            for (a, x) in dgate.iter_mut().zip(&dg) { *a += x; }
            match &mut g { Some(a) => a.add(&gr), None => g = Some(gr) }
        }
        let mut g = g.unwrap();
        g.scale(1.0 / BATCH as f32);
        dgate.iter_mut().for_each(|x| *x /= BATCH as f32);
        opt.step(&mut read, &g);
        gopt.step(&mut gate, &dgate);
        if step % 50 == 0 || step + 1 == STEPS {
            eprintln!("step {step}: on {:.3}/{:.3} off {:.3}/{:.3} in-ctx {:.3}/{:.3} (latent/kl) gate {:?} ({:.2}s/step)",
                lat[0] / 3.0, kl[0] / 3.0, lat[1] / 2.0, kl[1] / 2.0, lat[2] / 3.0, kl[2] / 3.0,
                gate.bias.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>(), t1.elapsed().as_secs_f32() / (step + 1) as f32);
        }
    }
    let _ = std::fs::create_dir_all("benchmarks/d6_quiet_read");
    std::fs::write("benchmarks/d6_quiet_read/read_gate_seed0.bin", bincode::serialize(&(name, &read, &gate)).unwrap()).expect("save");

    println!("D6 quiet read, {name} layer {LAYER}, from E20, {STEPS} steps × {BATCH}; gate {:?}", gate.bias);
    let arms_named = ["E20", "D6", "D6-NO-GATE"];
    let arms: [(&MomentKvRead, Option<&KvGate>); 3] = [(&e20, None), (&read, Some(&gate)), (&read, None)];
    let mut verdict = false;
    for (set, make) in [("dev", timeline as fn(usize) -> Timeline), ("held-out", heldout_timeline)] {
        let worlds: Vec<World> = (0..8).map(|w| world(&lm, LAYER, make(w))).collect();
        let e = evaluate(&lm, &worlds, &arms);
        let pr = |v: &[f32; 6]| v.iter().map(|x| format!("{x:5.1}")).collect::<Vec<_>>().join(" ");
        let mean = |v: &[f32; 6]| v.iter().sum::<f32>() / 6.0;
        println!("{set}: recall {} | drift (D2 shift, nats)", KINDS.iter().map(|k| format!("{k:?}")).collect::<Vec<_>>().join(" / "));
        println!("  TEXT-1      {}  (mean {:.1})", pr(&e.text1), mean(&e.text1));
        for (a, nm) in arms_named.iter().enumerate() {
            println!("  {nm:11} {}  (mean {:.1}) | drift {:+.4}", pr(&e.arms[a].0), mean(&e.arms[a].0), e.arms[a].1);
        }
        if set == "dev" {
            let (r, dr) = (&e.arms[1].0, e.arms[1].1);
            let reads = (0..6).all(|k| r[k] >= e.text1[k] - 10.0);
            let close = mean(r) >= mean(&e.arms[0].0) - 2.0;
            println!("  D6: drift ≤ +0.05 {} | KV READS {} | recall within 2 of E20 {}", dr <= 0.05, reads, close);
            verdict = dr <= 0.05 && reads && close;
        }
    }
    println!("THE READ STAYS QUIET: {}", if verdict { "YES" } else { "NO" });
}

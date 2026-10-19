//! C1 (ctm-lm.md §16): teach the rider what to hold. The brain perceives a
//! whole timeline as lived (session by session, chunk by chunk, its state
//! carried through), and its final slots are what the frozen LM reads when a
//! question comes with nothing else in context. Teacher: the LM reading the
//! lived conversations before the cue (E9/E11's recipe); off-cue replay
//! (filler, teacher = the plain LM) keeps the slots quiet where nothing is
//! asked (D6). The gradient reaches the slots through the frozen upper
//! blocks (`kv_student_row_grads`) and the brain through its tape.
//!   cargo run --release -p modgrad-lm-memory-bench --bin c1_rider_train
//!   C1_STEPS (400), C1_SEED (0), C1_POINTER (1), C1_GATE (-2), C1_TEMP (0.1), C1_SHORT (0), C1_CHAT (0), C1_SLOTS (8), C1_NOEVAL=1 (timing smoke)
//!
//! PRE-REGISTERED (written 2026-10-19, before the first run):
//! - SmolLM2-360M bf16, block 22, chunk 32, 4 ticks, 8 slots, CTM + CMM
//!   (the C0 rider). Training: `training_timeline` 0–159 (vocabulary
//!   disjoint from E8's); per step one timeline, 2 questions and 1 filler;
//!   Adam 1e-3 on every brain parameter.
//! - Evaluation (C0's): E8 dev worlds 0–7, cue-only context, 4-way
//!   calibrated. RIDER (trained); SHUF (the same brain's slots from another
//!   dev world: memory or habit?). C0 gives NONE / RIDER-untrained /
//!   RETRIEVE / ROWS for the band.
//! - Structural limit: a pointer slot holds blends of rows it chose while
//!   perceiving, without knowing the question; 8 slots for ≈ 60 turns. It
//!   cannot reach ROWS (the answer's own turn handed over); a partial lift
//!   over NONE that SHUF does not have is the win.
//! - Logged from step 0 (the pilot's two failure modes): the mean gate on
//!   chunks, and the pointer attention entropy (÷ ln c; 1 = uniform).
//! - SMALL WIN if RIDER − SHUF ≥ 5 points overall.
//! - AMENDED before any run (2026-10-19, after C0: blends of more than a
//!   few rows are read poorly): pointer temperature 0.1, so each slot starts
//!   near one row; entropy then starts low and the log watches it not
//!   collapse to a fixed row.
//! - Predictions: RIDER ≈ NONE + 8; SHUF ≈ NONE + 2; gate moves away from
//!   σ(−2) on fact chunks; entropy falls from ≈ 0.99 to ≈ 0.8.
//!
//! RESULT (2026-10-19, seed 0, temperature 0.1): SMALL WIN: NO. All
//! (4-way): NONE 24.2, RIDER 23.8, SHUF 20.7 (RIDER − SHUF +3.1). Training
//! loss 1.76 → 1.30 per item (the log lines before 399 print sums of 25,
//! a logging bug since fixed); the gate never moved (0.10–0.13, the
//! pilot's failure mode one) while the pointer went one-hot (entropy 0.22
//! → 0.04). With a flat gate of ≈ 0.12 a slot keeps ≈ 0.88ⁿ of what it
//! held n chunks ago, so after a 30-chunk timeline it holds the last few
//! chunks; the loss gain is not memory of the timeline. Predictions:
//! RIDER ≈ NONE + 8 (no), SHUF ≈ NONE + 2 (−3.5), gate moves (no),
//! entropy ≈ 0.8 (0.04: the temperature amendment changed the start).
//!
//! PRE-REGISTERED C2 (2026-10-19, before running; C1_SHORT=1): can a
//! trained CTM carry ONE conversation into the frozen LM? Per question the
//! brain perceives only the sessions holding its answer (the teacher's
//! context, 2–4 chunks), from a fresh state; training as C1 with one
//! question and one filler per step. Evaluation per question (fresh brain,
//! its lived sessions); SHUF = the same question index's slots from the
//! next dev world (a different conversation). C0's ROWS (98.8) is the
//! ceiling, NONE 24.2 the floor. SMALL WIN if RIDER − SHUF ≥ 5 and RIDER ≥
//! NONE + 10. Also run untrained (C1_STEPS=0) as the start point.
//! Predictions: untrained RIDER ≈ 35 (sharp pointers on the fact rows),
//! trained ≈ 55, SHUF ≈ 22: YES.
//!
//! RESULT C2 (2026-10-19, seed 0): SMALL WIN: YES. All (4-way): NONE 24.2;
//! untrained RIDER 46.1 (SHUF 27.3); trained RIDER 59.4, SHUF 22.3 (+37.1
//! over SHUF, +35.2 over NONE). Per kind, trained: Current 41.7, Previous
//! 64.6, When 91.7 (untrained 25.0), Where 64.6, Alias 46.9, Lure 34.4
//! (untrained 59.4 — one seed, trades away). Loss 1.46 → 1.01; this time
//! the gate learned (0.12 → 0.22) and the pointer stayed sharp (≈ 0.05).
//! A trained CTM measurably moves the frozen LM: over a conversation it
//! perceived, with nothing but the question in context. Predictions:
//! untrained ≈ 35 (46.1), trained ≈ 55 (59.4), SHUF ≈ 22 (22.3).
//!
//! PRE-REGISTERED C3 (2026-10-19, before running; C1_SHORT=1 C1_CHAT=1):
//! C2 in the format ctm_chat speaks. Turns are "User: …" lines, the
//! teacher's cue and the evaluation prompt "User: {q}\nAssistant: …".
//! In chat, C2's brain steers the LM but garbles the answer ("On the left
//! side of the horse."). 4-way as C2, plus open generation: is the gold
//! value in the first 12 generated tokens (greedy)? SMALL WIN (4-way) as
//! C2; OPEN WIN if open RIDER − SHUF ≥ 10. Predictions: 4-way RIDER ≈ 55,
//! SHUF ≈ 22; open NONE ≈ 3, RIDER ≈ 20, SHUF ≈ 3: both YES.
//!
//! RESULT C3 (2026-10-19, seed 0): SMALL WIN: NO by C2's full bar (RIDER
//! − SHUF +8.2 passes, RIDER − NONE +8.6 < 10; the printed verdict checks
//! only the first). 4-way: NONE 23.4, RIDER 32.0 (Where 60.4), SHUF 23.8.
//! OPEN WIN: NO — gold in the first 12 tokens: NONE 2.0, RIDER 1.6, SHUF
//! 1.6. The gate stayed flat (0.12) in this format. Eight one-token slots
//! steer the LM but cannot spell a value (E12 spoke 81% with whole turns).
//! Predictions: 4-way RIDER ≈ 55 (32.0), open RIDER ≈ 20 (1.6).
//!
//! PRE-REGISTERED C4 (2026-10-19, before running; C1_SHORT=1 C1_CHAT=1
//! C1_SLOTS=32): capacity. C3 with 32 slots (core width 256 so each slot's
//! sync group has 8 neurons). Same bars as C3, with the full C2 bar
//! enforced in the verdict. Predictions: 4-way RIDER ≈ 45, open ≈ 8: 4-way
//! YES, open NO.
//!
//! RESULT C4 (2026-10-19, seed 0): SMALL WIN: YES; OPEN WIN: YES. 4-way:
//! NONE 23.4, RIDER 68.4 (Current 45.8, Previous 62.5, When 93.8, Where
//! 100, Alias 28.1, Lure 65.6), SHUF 26.2. Open generation, gold in the
//! first 12 tokens: NONE 2.0, RIDER 28.5 (When 58.3, Lure 43.8, Previous
//! 35.4; Where 4.2), SHUF 5.5. Capacity was the bottleneck: 8 one-token
//! slots steer, 32 let the LM say the value. The gate stayed ≈ 0.12 (short
//! episodes need little holding). Predictions: 4-way 45 (68.4), open 8
//! (28.5): both better than predicted.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use modgrad_autograd::{Ops, Tape, Tensor};
use modgrad_compute::neuron::SimpleRng;
use modgrad_ctm::cmm::{CmmConfig, CmmMemory, CtmCoreConfig};
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::brain::BrainConfig;
use modgrad_lm_memory::distill::{student_input, teacher, DistillConfig};
use modgrad_lm_memory::keys::LayerStats;
use modgrad_lm_memory::kv_read::{kv_student_row_grads, MomentKvRead};
use modgrad_lm_memory::rider::{Rider, RiderConfig};
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_lm_memory_bench::bench::{CALIBRATION, TRAIN_FILLER};
use modgrad_lm_memory_bench::moment_read::{cue, header};
use modgrad_lm_memory_bench::timeline::{timeline, training_timeline, Timeline, KINDS};
use modgrad_traits::optim::{adam_bias_correction, adamw_update};

const LAYER: usize = 22;
const LATENT: usize = 27;
const CHUNK: usize = 32;
const TICKS: usize = 4;

static CHAT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
fn chat() -> bool { CHAT.load(std::sync::atomic::Ordering::Relaxed) }
/// A question as the LM sees it (with the gold answer for a training cue).
fn ask(q: &str, gold: Option<&str>) -> String {
    match (chat(), gold) {
        (true, Some(g)) => format!("User: {q}\nAssistant: {g}"),
        (true, None) => format!("User: {q}\nAssistant:"),
        (false, Some(g)) => cue(q, g),
        (false, None) => format!("Q: {q}\nA:"),
    }
}

/// The sessions of a timeline as lived text, in order.
fn sessions(t: &Timeline) -> Vec<(usize, String)> {
    let n_s = t.turns.iter().map(|x| x.session).max().unwrap() + 1;
    (0..n_s).map(|s| {
        let idx: Vec<usize> = (0..t.turns.len()).filter(|&i| t.turns[i].session == s).collect();
        let h = header(t.turns[idx[0]].day, t.turns[idx[0]].place);
        let turn = |i: usize| if chat() { format!("User: {}", t.turns[i].text) } else { t.turns[i].text.clone() };
        (s, format!("{h}\n{}\n", idx.iter().map(|&i| turn(i)).collect::<Vec<_>>().join("\n")))
    }).collect()
}
/// The sessions holding `turns`, as lived (the teacher's context).
fn lived(t: &Timeline, turns: &[usize]) -> String {
    let mut ss: Vec<usize> = turns.iter().map(|&i| t.turns[i].session).collect();
    ss.sort_unstable();
    ss.dedup();
    let all = sessions(t);
    ss.iter().map(|&s| all[s].1.clone()).collect()
}

fn main() {
    let env = |k: &str, v: i64| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(v);
    let (steps, seed) = (env("C1_STEPS", 400) as usize, env("C1_SEED", 0) as u64);
    let (pointer, gate) = (env("C1_POINTER", 1) == 1, env("C1_GATE", -2) as f32);
    // C2: short episodes — the brain perceives only the sessions holding the
    // question's answer (what the teacher reads), not the whole timeline.
    let short = env("C1_SHORT", 0) == 1;
    let n_slots = env("C1_SLOTS", 8) as usize;
    // C3: the chat format ctm_chat speaks — turns as "User: …" lines, cues
    // and questions as "User: …\nAssistant: …"; evaluated in open generation too.
    let chat = env("C1_CHAT", 0) == 1;
    CHAT.store(chat, std::sync::atomic::Ordering::Relaxed);
    let temp = std::env::var("C1_TEMP").ok().and_then(|s| s.parse().ok()).unwrap_or(0.1f32);
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let lm = FrozenLm { model: load_hf_llama_family_bf16(&snap, 4096, None).unwrap(), tok, name: name.into() };
    let d = lm.model.config.model_dim.get();
    let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), LATENT)).collect();
    let dcfg = DistillConfig { latent: LayerStats::from_rows(LATENT, &calib, d), w_latent: 1.0, w_kl: 1.0 };
    let read = MomentKvRead::from_model(&lm.model, LAYER);
    let brain = BrainConfig {
        d_lm: d, heads: 4, d_head: 32, n_action: 64, slots: n_slots, pairs_per_slot: 16, slot_rank: 16,
        persist: true, gate_bias: gate, pointer, ptr_dim: 32, ptr_temp: temp,
        core: CtmCoreConfig { d_in: 64, d: (8 * n_slots).max(128), m_s: 4, nlm_hidden: 8, n_sync: 8, out_dims: 1 },
    };
    let mem = CmmConfig { m_l: 8, blocks: 1, heads: 4, ..Default::default() };
    let rcfg = RiderConfig { layer: LAYER, chunk: CHUNK, ticks: TICKS };
    let mut rider: Rider<CmmMemory> = Rider::new(&lm, brain, &mem, rcfg, 0xC1 + seed);
    let out = format!("benchmarks/c1_rider_train/{}{}{}{}seed{seed}", if n_slots != 8 { format!("m{n_slots}_") } else { String::new() }, if chat { "chat_" } else { "" }, if short { "short_" } else { "" }, if pointer { "" } else { "free_" });
    let _ = std::fs::create_dir_all(&out);
    println!("C1 rider training, {name}; pointer {pointer} (temperature {temp}), gate bias {gate}, {steps} steps, seed {seed}");

    // Percepts of a timeline (frozen side, cached): per chunk the block-22 rows.
    let mut cache: HashMap<(usize, usize), Vec<Vec<f32>>> = HashMap::new();
    let chunked = |texts: &[String]| -> Vec<Vec<f32>> {
        texts.iter().flat_map(|s| lm.encode(s).chunks(CHUNK).map(|c| lm.token_hidden(c, LAYER)).collect::<Vec<_>>()).collect()
    };
    let percepts = |t: &Timeline, qi: Option<usize>| -> Vec<Vec<f32>> {
        match qi {
            None => chunked(&sessions(t).into_iter().map(|x| x.1).collect::<Vec<_>>()),
            Some(qi) => chunked(&[lived(t, &t.questions[qi].resolved)]),
        }
    };
    let train: Vec<Timeline> = (0..160).map(training_timeline).collect();
    let n_p = rider.store.data.len();
    let (mut m1, mut m2) = (vec![0.0f32; n_p], vec![0.0f32; n_p]);
    let mut rng = SimpleRng::new(0xC1_00 + seed);
    let t0 = Instant::now();
    let (mut lsum, mut gsum, mut esum, mut nlog) = (0.0f32, 0.0f32, 0.0f32, 0usize);
    for step in 0..steps {
        let wi = rng.below(train.len());
        let t = &train[wi];
        let qi = rng.below(t.questions.len());
        let key = (wi, if short { qi } else { usize::MAX });
        let ps = cache.entry(key).or_insert_with(|| percepts(t, short.then_some(qi))).clone();
        // The brain perceives the whole timeline on a tape.
        let mut tape = Tape::new();
        let leaves = rider.store.lift_tape(&mut tape);
        let mut st = rider.brain.init(&mut tape, &leaves, 1);
        let mut slots = None;
        for h in &ps {
            let n = h.len() / d;
            let x = tape.constant(Tensor::from_slice(h, n, d));
            let co = rider.brain.chunk_out(&mut tape, &leaves, &mut st, &x, 1, n, TICKS);
            if let Some(g) = &co.gate { gsum += tape.vals[g.0].data.iter().sum::<f32>() / tape.vals[g.0].data.len() as f32; }
            if let Some(a) = &co.ptr_att {
                let att = &tape.vals[a.0].data;
                let ent: f32 = att.chunks(n).map(|r| -r.iter().map(|p| if *p > 0.0 { p * p.ln() } else { 0.0 }).sum::<f32>()).sum::<f32>() / n_slots as f32;
                esum += if n > 1 { ent / (n as f32).ln() } else { 1.0 };
            }
            nlog += 1;
            slots = Some(co.slots);
        }
        let slots = slots.unwrap();
        let sv = tape.vals[slots.0].data.clone();
        // Loss at the slots: 2 questions + 1 off-cue filler.
        let mut seed_g = vec![0.0f32; sv.len()];
        let mut loss = 0.0;
        let items = if short { 2 } else { 3 };
        for k in 0..items {
            let (c, tg) = if k + 1 < items {
                let q = if short { &t.questions[qi] } else { &t.questions[rng.below(t.questions.len())] };
                let c = lm.encode(&ask(&q.text, Some(&q.candidates[0])));
                let tg = teacher(&lm.model, &lm.encode(&lived(t, &q.resolved)), &c, &dcfg.latent);
                (c, tg)
            } else {
                let c = lm.encode(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())]);
                let tg = teacher(&lm.model, &[], &c, &dcfg.latent);
                (c, tg)
            };
            let inp = student_input(&lm.model, LAYER, &[], &c);
            let (parts, dr) = kv_student_row_grads(&lm.model, &read, &sv, &inp, &tg, &dcfg);
            loss += parts.total();
            for (a, b) in seed_g.iter_mut().zip(&dr) { *a += b / items as f32; }
        }
        lsum += loss / items as f32;
        let grads = tape.backward_seeded(slots, &seed_g);
        let g = rider.store.collect_grads(&grads, &leaves);
        let (bc1, bc2) = adam_bias_correction(0.9, 0.999, (step + 1) as u32);
        adamw_update(&mut rider.store.data, &g, &mut m1, &mut m2, 1e-3, 0.9, 0.999, 1e-8, 0.0, bc1, bc2, 1.0);
        if step % 25 == 0 || step + 1 == steps {
            let k = if step == 0 { 1.0 } else { ((step - 1) % 25 + 1) as f32 };
            eprintln!("step {step}: loss {:.3} | gate {:.3} | pointer entropy {:.3} | {:.1}s/step",
                lsum / k, gsum / nlog.max(1) as f32, esum / nlog.max(1) as f32, t0.elapsed().as_secs_f32() / (step + 1) as f32);
            println!("step {step}: loss {:.3} gate {:.3} entropy {:.3}", lsum / k, gsum / nlog.max(1) as f32, esum / nlog.max(1) as f32);
            lsum = 0.0; gsum = 0.0; esum = 0.0; nlog = 0;
        }
    }
    let _ = std::fs::write(format!("{out}/brain.bin"), bincode::serialize(&rider.store.data).unwrap());

    if env("C1_NOEVAL", 0) == 1 { return; }
    // Evaluation on E8 dev worlds 0–7.
    let dev: Vec<Timeline> = (0..8).map(timeline).collect();
    // Slots per dev world (whole timeline) or per question (short episodes).
    let mut perceive = |texts: Vec<String>| -> Vec<f32> {
        rider.reset();
        for s in texts { rider.perceive(&lm.encode(&s)); }
        rider.slots().to_vec()
    };
    let dev_slots: Vec<Vec<Vec<f32>>> = dev.iter().map(|t| if short {
        t.questions.iter().map(|q| perceive(vec![lived(t, &q.resolved)])).collect()
    } else {
        vec![perceive(sessions(t).into_iter().map(|x| x.1).collect())]
    }).collect();
    let slots_for = |wi: usize, qi: usize| -> &Vec<f32> { if short { &dev_slots[wi][qi] } else { &dev_slots[wi][0] } };
    let inp = |rows: &[f32]| LmInputs { kv_prefix: Some(Arc::new(read.prepare(rows))), ..Default::default() };
    let nk = KINDS.len();
    let (mut r_rider, mut r_shuf, mut r_none, mut n) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    let (mut g_rider, mut g_shuf, mut g_none) = (vec![0usize; nk], vec![0usize; nk], vec![0usize; nk]);
    for (wi, t) in dev.iter().enumerate() {
        for (qi, q) in t.questions.iter().enumerate() {
            let k = KINDS.iter().position(|x| *x == q.kind).unwrap();
            let prompt = lm.encode(&ask(&q.text, None));
            let conts: Vec<Vec<u32>> = q.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
            let prior = lm.score(&prompt, &conts, &LmInputs::default());
            let ok = |s: &[f32]| (1..s.len()).all(|j| s[0] - prior[0] > s[j] - prior[j]);
            r_none[k] += (1..prior.len()).all(|j| prior[0] > prior[j]) as usize;
            r_rider[k] += ok(&lm.score(&prompt, &conts, &inp(slots_for(wi, qi)))) as usize;
            // Another world's slots (short: the same question index of the next world).
            let wj = (wi + 1) % dev.len();
            r_shuf[k] += ok(&lm.score(&prompt, &conts, &inp(slots_for(wj, qi.min(dev[wj].questions.len() - 1))))) as usize;
            if chat {
                let stop = lm.encode("\nUser:");
                let said = |i: &LmInputs| lm.generate(&prompt, i, 12, &stop).to_lowercase().contains(&q.candidates[0].to_lowercase());
                g_none[k] += said(&LmInputs::default()) as usize;
                g_rider[k] += said(&inp(slots_for(wi, qi))) as usize;
                g_shuf[k] += said(&inp(slots_for(wj, qi.min(dev[wj].questions.len() - 1)))) as usize;
            }
            n[k] += 1;
        }
    }
    let row = |r: &[usize]| format!("{} | {:5.1}", (0..nk).map(|k| format!("{:8.1}", 100.0 * r[k] as f32 / n[k] as f32)).collect::<Vec<_>>().join(" "),
        100.0 * r.iter().sum::<usize>() as f32 / n.iter().sum::<usize>() as f32);
    println!("{:7} | {} | all", "arm", KINDS.iter().map(|k| format!("{:>8}", format!("{k:?}"))).collect::<Vec<_>>().join(" "));
    println!("{:7} | {}", "NONE", row(&r_none));
    println!("{:7} | {}", "RIDER", row(&r_rider));
    println!("{:7} | {}", "SHUF", row(&r_shuf));
    if chat {
        println!("open generation (gold in the first 12 tokens):");
        println!("{:7} | {}", "NONE", row(&g_none));
        println!("{:7} | {}", "RIDER", row(&g_rider));
        println!("{:7} | {}", "SHUF", row(&g_shuf));
    }
    let all = |r: &[usize]| 100.0 * r.iter().sum::<usize>() as f32 / n.iter().sum::<usize>() as f32;
    let win = all(&r_rider) - all(&r_shuf) >= 5.0 && (!short || all(&r_rider) - all(&r_none) >= 10.0);
    println!("SMALL WIN: {} (RIDER − SHUF {:+.1}, RIDER − NONE {:+.1})", if win { "YES" } else { "NO" }, all(&r_rider) - all(&r_shuf), all(&r_rider) - all(&r_none));
    if chat {
        let o = all(&g_rider) - all(&g_shuf);
        println!("OPEN WIN: {} (RIDER − SHUF {o:+.1})", if o >= 10.0 { "YES" } else { "NO" });
    }
}

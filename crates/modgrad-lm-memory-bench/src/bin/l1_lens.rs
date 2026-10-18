//! L-series (ctm-lm.md §15): the Jacobian lens on our memory. What is a
//! stored moment, or the memory read's injection, disposed to make the
//! model say? No probe, no training: `lens_l(v) = unembed(J_l v)`
//! (`modgrad_transformer::lens`).
//!   cargo run --release -p modgrad-lm-memory-bench --bin l1_lens
//!   L_MODEL (default SmolLM2-360M), L_PARTS=0,1,2
//!
//! PRE-REGISTERED (written 2026-10-17, before the first run):
//! - J_l estimated on CALIBRATION + DISTRACTORS (42 prompts; disjoint from
//!   every probe below), central differences ε = 1e-2 × |v|.
//! - L0 validation. "Fact: The currency used in the country shaped like a
//!   boot is", the "boot" position (README's positions=[-2]); layers
//!   8/16/22/28. Report the best rank of " Italy", " Italian", " euro",
//!   " Rome" under the Jacobian lens and the plain logit lens (unembed(h)).
//!   VALID if at some middle layer (8–22) the Jacobian lens ranks one of them
//!   in the top 50 and ranks them better than the logit lens there. If not,
//!   L1/L2 are reported but not interpreted (lens or model too weak).
//! - L1 coreference, E10 pronoun turns, worlds 0–39 (as P1): the "She" row
//!   at layer 22 in its live conversation. RIGHT if the referent's first
//!   name token outranks the other person's under the lens (chance 50; pairs
//!   whose first tokens coincide are skipped). ALONE control: the same turn
//!   with only its header. Logit lens reported beside it.
//!   READABLE WITHOUT TRAINING if lens ≥ 70 with ALONE ≤ 60.
//! - L2 the read: E9-recipe read (benchmarks/e10_context/read_seed0.bin) over
//!   the resolved moments of each E8 dev question (worlds 0–7); its
//!   injection at layer 22 on the "A:" row, lens-decoded. Report how often
//!   the gold value's first token outranks the competing candidate (the
//!   other value for Current/Previous/Lure, else the best distractor), and
//!   the top tokens for the first 6 questions. Descriptive; no bar.
//! - Predictions: L0 valid on 3B, borderline on 360M; L1 ≈ 65 (like P1's
//!   probe), logit lens near 50; L2 shows the read injecting the
//!   question's relation words more than the value.
//!
//! RESULT L0 (2026-10-17): NOT VALID on both. 360M: best Italy-set rank
//! 3744–5610 at every layer; the lens at "boot" reads word pieces ("strap",
//! "leg", "-ers"). 3B: Italian @ 1104 / 186, Italy @ 109 / 9 at layers
//! 8 / 16 / 22 / 28, logit lens 27k–53k throughout: the lens transports the
//! concept (it rises to rank 9 at 28) but misses the top-50-by-layer-22 bar.
//! J was averaged over 42 short sentences (the paper: 1000 × 128 tokens).
//!
//! PRE-REGISTERED L0 v2 (written after that result, before running it):
//! L_CORPUS=long builds J from 160 prompts of ~64 tokens (concatenated
//! training-timeline turns and filler; still disjoint from L1/L2 probes).
//! Same L0 rule. If v2 passes on 3B, L1 runs on 3B; L2 stays 360M
//! (that's where the read was trained) and descriptive.
//! AMENDED before any v2 result (the first v2 launch was stopped unfinished:
//! all 64 source positions × 160 prompts cost hours per layer on 3B): v2
//! averages J over 8 evenly spaced source positions per prompt
//! (`transport_sampled`), the same expectation estimated with fewer copies.
//!
//! RESULT L0 v2 (2026-10-18, 3B, GPU weights): VALID by the rule — Italy @ 33
//! at layer 22 (logit lens 36787). But noisy: layer 8 Italian @ 859, 16 euro
//! @ 11582, 28 Italy @ 644 (v1: 1104 / 186 / 109 / 9), top tokens junk.
//! Eight sampled sources and bf16 activations make J noisy. L1 on 3B is not
//! run: one J·v costs ~160k token-rows and L1 needs ~480; the feasible form is
//! reverse mode, one backward per (candidate name, prompt) giving uᵀJ, left
//! for when the lens is needed again (P1 and E13 answered the coreference
//! question meanwhile).

use std::sync::Arc;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::{CALIBRATION, DISTRACTORS};
use modgrad_lm_memory_bench::contextual::{contextual, CKind};
use modgrad_lm_memory_bench::moment_read::{bank, header, load, world};
use modgrad_lm_memory::moments::capture_session;
use modgrad_lm_memory_bench::timeline::{timeline, Kind};
use modgrad_lm_memory::{FrozenLm, MemoryAdapter};
use modgrad_transformer::lens::{rank_of, transport_sampled, unembed, LensCorpus};

const L: usize = 22;
const EPS: f32 = 1e-2;

fn first_tok(lm: &FrozenLm, word: &str) -> u32 { lm.encode(&format!(" {word}"))[0] }

fn main() {
    let name = std::env::var("L_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM2-360M".into());
    let parts: Vec<u32> = std::env::var("L_PARTS").unwrap_or_else(|_| "0,1,2".into()).split(',').filter_map(|s| s.parse().ok()).collect();
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    // L_GPU=1 (--features rocm build): frozen weights resident on the GPU.
    if std::env::var("L_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { let b = model.upload_weights_to_device().expect("upload"); eprintln!("L_GPU: {:.2} GB resident", b as f64 / 1e9); }
        #[cfg(not(feature = "rocm"))]
        panic!("L_GPU needs a --features rocm build");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();
    let nb = lm.model.blocks.len();
    let long = std::env::var("L_CORPUS").is_ok_and(|v| v == "long");
    let max_src = if long { 8 } else { usize::MAX };
    let lens = |model: &modgrad_transformer::model::GptModel, corpus: &LensCorpus, vs: &[Vec<f32>], eps: f32| -> Vec<Vec<f32>> {
        transport_sampled(model, corpus, vs, eps, max_src).iter().map(|t| unembed(model, t)).collect()
    };
    let corpus_prompts: Vec<Vec<u32>> = if long {
        // v2: 160 prompts of ~64 tokens from training-timeline turns.
        (0..160).map(|w| {
            let t = modgrad_lm_memory_bench::timeline::training_timeline(w);
            let mut toks = Vec::new();
            for turn in &t.turns { if toks.len() >= 64 { break; } toks.extend(lm.encode(&format!("{} ", turn.text))); }
            toks.truncate(64);
            toks
        }).collect()
    } else { CALIBRATION.iter().chain(DISTRACTORS).map(|t| lm.encode(t)).collect() };
    println!("L-series Jacobian lens, {name} ({nb} blocks), J on {} prompts", corpus_prompts.len());

    if parts.contains(&0) {
        let p = lm.encode("Fact: The currency used in the country shaped like a boot is");
        let pos = p.len() - 2;
        let targets: Vec<(&str, u32)> = ["Italy", "Italian", "euro", "Rome"].iter().map(|w| (*w, first_tok(&lm, w))).collect();
        println!("L0: position {pos} = {:?}", lm.tok.decode(&[p[pos]]).unwrap_or_default());
        let mut valid = false;
        for layer in [8usize, 16, 22, 28].into_iter().filter(|&l| l + 1 < nb) {
            let corpus = LensCorpus::new(&lm.model, layer, &corpus_prompts);
            let h = lm.token_hidden(&p, layer);
            let v = h[pos * d..(pos + 1) * d].to_vec();
            let jl = &lens(&lm.model, &corpus, &[v.clone()], EPS)[0];
            let ll = unembed(&lm.model, &v);
            let best = |lg: &[f32]| targets.iter().map(|(w, t)| (rank_of(lg, *t), *w)).min().unwrap();
            let (bj, bl) = (best(jl), best(&ll));
            let top: Vec<String> = { let mut i: Vec<usize> = (0..jl.len()).collect(); i.sort_by(|&a, &b| jl[b].total_cmp(&jl[a]));
                i.iter().take(8).map(|&t| lm.tok.decode(&[t as u32]).unwrap_or_default()).collect() };
            println!("  layer {layer:2}: jacobian best {} @ {:6} | logit {} @ {:6} | jacobian top {:?}", bj.1, bj.0, bl.1, bl.0, top);
            if layer <= 22 && bj.0 < 50 && bj.0 < bl.0 { valid = true; }
        }
        println!("L0 → {}", if valid { "VALID" } else { "NOT VALID (L1/L2 reported, not interpreted)" });
    }

    let corpus = LensCorpus::new(&lm.model, L, &corpus_prompts);
    if parts.contains(&1) {
        let (mut right, mut right_logit, mut right_alone, mut n) = (0, 0, 0, 0);
        for w in 0..40 {
            let c = contextual(w);
            for q in c.questions.iter().filter(|q| q.kind == CKind::Pronoun).step_by(2) {
                let s = c.turns[q.fact_turns[0]].session;
                let conv: Vec<String> = c.turns.iter().filter(|t| t.session == s).map(|t| t.text.clone()).collect();
                let who = |t: &str| t.split_whitespace().find(|x| x.chars().next().is_some_and(char::is_uppercase) && *x != "I" && *x != "Later").unwrap().to_string();
                let names = [who(&conv[0]), who(&conv[3])];
                let toks = [first_tok(&lm, &names[0]), first_tok(&lm, &names[1])];
                if toks[0] == toks[1] { continue; }
                let h = header(c.turns[q.fact_turns[0]].day, c.turns[q.fact_turns[0]].place);
                let hn = lm.encode(&format!("{h}\n")).len();
                let live = capture_session(&lm, L, &h, &conv);
                for (fact, refer) in [(1usize, 0usize), (4, 1)] {
                    let she = live[fact].rows[hn * d..(hn + 1) * d].to_vec();
                    let alone = capture_session(&lm, L, &h, &conv[fact..=fact]).remove(0);
                    let she_alone = alone.rows[hn * d..(hn + 1) * d].to_vec();
                    let out = lens(&lm.model, &corpus, &[she.clone(), she_alone], EPS);
                    let logit = unembed(&lm.model, &she);
                    let beats = |lg: &[f32]| (rank_of(lg, toks[refer]) < rank_of(lg, toks[1 - refer])) as usize;
                    right += beats(&out[0]);
                    right_alone += beats(&out[1]);
                    right_logit += beats(&logit);
                    n += 1;
                }
            }
        }
        let pct = |x: usize| 100.0 * x as f32 / n.max(1) as f32;
        let (j, a) = (pct(right), pct(right_alone));
        println!("L1 coreference ({n} turns): jacobian {j:.1} | logit {:.1} | ALONE {a:.1} → {}", pct(right_logit),
            if j >= 70.0 && a <= 60.0 { "READABLE WITHOUT TRAINING" } else { "not" });
    }

    if parts.contains(&2) {
        let path = std::path::Path::new("benchmarks/e10_context/read_seed0.bin");
        match load(path, &name) {
            Err(e) => println!("L2 skipped: {e}"),
            Ok(ad) => {
                let (mut gold_wins, mut n, mut shown) = (0, 0, 0);
                for wi in 0..8 {
                    let w = world(&lm, L, timeline(wi));
                    for q in &w.t.questions {
                        let rows = bank(&ad, &w, &q.resolved);
                        let pm = ad.prepare_rows(&rows);
                        let prompt = lm.encode(&format!("Q: {}\nA:", q.text));
                        let h = lm.token_hidden(&prompt, L);
                        let (delta, _) = ad.forward(&h, &pm);
                        let last = prompt.len() - 1;
                        let v = delta[last * d..(last + 1) * d].to_vec();
                        let lg = &lens(&lm.model, &corpus, &[v], EPS)[0];
                        let gold = rank_of(lg, first_tok(&lm, &q.candidates[0]));
                        let rival = match q.kind { Kind::Current | Kind::Previous | Kind::Lure => rank_of(lg, first_tok(&lm, &q.candidates[1])),
                            _ => q.candidates[1..].iter().map(|c| rank_of(lg, first_tok(&lm, c))).min().unwrap() };
                        gold_wins += (gold < rival) as usize;
                        n += 1;
                        if shown < 6 {
                            let mut i: Vec<usize> = (0..lg.len()).collect();
                            i.sort_by(|&a, &b| lg[b].total_cmp(&lg[a]));
                            let top: Vec<String> = i.iter().take(8).map(|&t| lm.tok.decode(&[t as u32]).unwrap_or_default()).collect();
                            println!("  L2 {:?}: {} | gold {} @ {gold}, rival @ {rival} | top {:?}", q.kind, q.text, q.candidates[0], top);
                            shown += 1;
                        }
                    }
                }
                println!("L2 read injection ({n} questions): gold outranks its rival in {:.1}%", 100.0 * gold_wins as f32 / n as f32);
                let _ = Arc::new(());
                let _: Option<MemoryAdapter> = None;
            }
        }
    }
}

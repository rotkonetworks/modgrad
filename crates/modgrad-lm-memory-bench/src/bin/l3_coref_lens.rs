//! L3 (ctm-lm.md §14–15): is the referent of a pronoun addressable in
//! Jacobian space? P1: a *trained* linear map reads who "She" is from the
//! stored state (77%); E13: the model's own attention can't find it by name.
//! The Jacobian lens is an *untrained* linear map into what the model is
//! disposed to say. If it ranks the referent's name above the other
//! person's, Jacobian space is where a moment becomes addressable by name.
//!   cargo run --release -p modgrad-lm-memory-bench --bin l3_coref_lens   (L_GPU=1 with --features rocm)
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Items: E10's pronoun pairs, worlds 0–39 (as P1): the "She" row of each
//!   fact turn, taken in its live conversation; ALONE control = the same turn
//!   captured after its header only. Pairs whose names share a first token
//!   are skipped.
//! - Lens: reverse mode (`lens::cotransport`), J averaged over 160 prompts of
//!   64 tokens from training timelines (as L0 v2; disjoint from E10). Score
//!   of a name = (Jᵀ u_name) · v with u the name's first-token cotangent.
//! - RIGHT if the referent outranks the other person (chance 50).
//! - Primary: SmolLM3-3B, layer 22 (where L0 v2 validated). READABLE BY THE
//!   LENS if RIGHT ≥ 70 and ALONE ≤ 60. Exploratory: 3B layers 16 / 25 / 30,
//!   and the plain logit lens beside each.
//! - Prediction: ≈ 65 at 3B layer 22 (P1's untrained-raw cosine was ≈ 50,
//!   its trained map 64–77); ALONE ≈ 50.
//!
//! RESULT (2026-10-18, 3B, GPU weights): NOT READABLE. Jacobian lens 53.3 /
//! 49.2 / 53.8 / 54.6 at layers 22 / 16 / 25 / 30 (ALONE 50.0, logit lens
//! 49–52). The referent is not in the "She" row along the directions that
//! lead to saying the name; P1's trained map found it in other directions.
//! Jacobian-space keys won't do coreference; it stays a write-time job.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::contextual::{contextual, CKind};
use modgrad_lm_memory_bench::moment_read::header;
use modgrad_lm_memory::moments::capture_session;
use modgrad_lm_memory_bench::timeline::training_timeline;
use modgrad_lm_memory::FrozenLm;
use modgrad_transformer::lens::{cotransport, token_cotangent, LensCorpus};

struct Item { header: String, turns: Vec<String>, fact: usize, who: usize, names: [String; 2] }

fn dot(a: &[f32], b: &[f32]) -> f32 { a.iter().zip(b).map(|(x, y)| x * y).sum() }

fn main() {
    let name = std::env::var("L_MODEL").unwrap_or_else(|_| "HuggingFaceTB/SmolLM3-3B".into());
    let layers: Vec<usize> = std::env::var("L_LAYERS").unwrap_or_else(|_| "22,16,25,30".into()).split(',').filter_map(|s| s.parse().ok()).collect();
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("L_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
        #[cfg(not(feature = "rocm"))]
        panic!("L_GPU needs --features rocm");
    }
    let lm = FrozenLm { model, tok, name: name.clone() };
    let d = lm.model.config.model_dim.get();

    // Items, as P1.
    let mut items: Vec<Item> = Vec::new();
    for w in 0..40 {
        let c = contextual(w);
        for q in c.questions.iter().filter(|q| q.kind == CKind::Pronoun).step_by(2) {
            let (a, b) = (q.fact_turns[0], q.fact_turns[1]);
            let s = c.turns[a].session;
            let conv: Vec<String> = c.turns.iter().filter(|t| t.session == s).map(|t| t.text.clone()).collect();
            let who = |t: &str| t.split_whitespace().find(|x| x.chars().next().is_some_and(char::is_uppercase) && *x != "I" && *x != "Later").unwrap().to_string();
            let names = [who(&conv[0]), who(&conv[3])];
            let h = header(c.turns[a].day, c.turns[a].place);
            let fa = conv.iter().position(|t| *t == c.turns[a].text).unwrap();
            let fb = conv.iter().rposition(|t| *t == c.turns[b].text).unwrap();
            items.push(Item { header: h.clone(), turns: conv.clone(), fact: fa, who: 0, names: names.clone() });
            items.push(Item { header: h, turns: conv, fact: fb, who: 1, names });
        }
    }
    let first = |n: &str| lm.encode(&format!(" {n}"))[0];
    items.retain(|it| first(&it.names[0]) != first(&it.names[1]));
    let mut toks: Vec<u32> = items.iter().flat_map(|it| [first(&it.names[0]), first(&it.names[1])]).collect();
    toks.sort_unstable();
    toks.dedup();
    let corpus_prompts: Vec<Vec<u32>> = (0..160).map(|w| {
        let t = training_timeline(w);
        let mut v = Vec::new();
        for turn in &t.turns { if v.len() >= 64 { break; } v.extend(lm.encode(&format!("{} ", turn.text))); }
        v.truncate(64);
        v
    }).collect();
    println!("L3 coreference through the Jacobian lens, {name}, {} turns, {} candidate name tokens, J on {} × 64-token prompts (chance 50)",
        items.len(), toks.len(), corpus_prompts.len());
    for &layer in &layers {
        if layer + 1 >= lm.model.blocks.len() { continue; }
        let t0 = std::time::Instant::now();
        let corpus = LensCorpus::new(&lm.model, layer, &corpus_prompts);
        let us: Vec<Vec<f32>> = toks.iter().map(|&t| token_cotangent(&lm.model, t)).collect();
        let jt = cotransport(&lm.model, &corpus, &us);
        let col = |t: u32| toks.iter().position(|&x| x == t).unwrap();
        let (mut right, mut right_alone, mut right_logit, mut n) = (0, 0, 0, 0);
        for it in &items {
            let hn = lm.encode(&format!("{}\n", it.header)).len();
            let live = capture_session(&lm, layer, &it.header, &it.turns).remove(it.fact);
            let alone = capture_session(&lm, layer, &it.header, &it.turns[it.fact..=it.fact]).remove(0);
            let (she, she_alone) = (&live.rows[hn * d..(hn + 1) * d], &alone.rows[hn * d..(hn + 1) * d]);
            let (r, o) = (col(first(&it.names[it.who])), col(first(&it.names[1 - it.who])));
            right += (dot(&jt[r], she) > dot(&jt[o], she)) as usize;
            right_alone += (dot(&jt[r], she_alone) > dot(&jt[o], she_alone)) as usize;
            right_logit += (dot(&us[r], she) > dot(&us[o], she)) as usize;
            n += 1;
        }
        let pct = |x: usize| 100.0 * x as f32 / n as f32;
        let (j, a) = (pct(right), pct(right_alone));
        let primary = layer == 22;
        println!("  layer {layer:2}: jacobian {j:5.1} | ALONE {a:5.1} | logit lens {:5.1} ({:.0}s){}", pct(right_logit), t0.elapsed().as_secs_f32(),
            if primary { format!(" → {}", if j >= 70.0 && a <= 60.0 { "READABLE BY THE LENS" } else { "not readable" }) } else { String::new() });
    }
}

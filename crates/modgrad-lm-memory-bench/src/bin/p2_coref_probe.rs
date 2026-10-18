//! P2: which coreference prompt does the 3B resolver need? Calibration
//! worlds only (contextual / contextual_gendered 100–104); E14's evaluation
//! worlds stay untouched. The best variant here is frozen into E14 v2.
//!   cargo run --release -p modgrad-lm-memory-bench --bin p2_coref_probe   (P_GPU=1 with --features rocm)
//!
//! Variants, scoring each candidate name (the conversation's names so far,
//! last 4):
//!   V0 "<history>\n<turn>\nIn the last sentence, "<p>" refers to" + " <name>" (E14 v1)
//!   V1 V0 minus the same prompt with no history (cancels name priors)
//!   V2 "<history>\n<turn>\nQuestion: In the last sentence, who is "<p>"?\nAnswer:" + " <name>"
//!   V3 V2 minus V2 with no history
//!   V4 substitution: the turn with the pronoun replaced by each name,
//!      mean log-probability after the history (Winograd-style)
//!   V5 V4 minus the substituted turn's log-probability with no history
//!   V6 V0 after four worked examples (generic names and activities)

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::contextual::{contextual, contextual_gendered, CWorld};
use modgrad_lm_memory::coref::pronoun;
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use modgrad_memory::entity::Mentions;

fn main() {
    let name = "HuggingFaceTB/SmolLM3-3B";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    #[allow(unused_mut)]
    let mut model = load_hf_llama_family_bf16(&snap, 2048, None).unwrap();
    if std::env::var("P_GPU").is_ok_and(|v| v == "1") {
        #[cfg(feature = "rocm")]
        { model.upload_weights_to_device().expect("upload"); }
    }
    let lm = FrozenLm { model, tok, name: name.into() };
    let score = |prompt: &str, cands: &[String]| -> Vec<f32> {
        let p = lm.encode(prompt);
        let conts: Vec<Vec<u32>> = cands.iter().map(|n| lm.encode(&format!(" {n}"))).collect();
        lm.score(&p, &conts, &LmInputs::default())
    };
    let argmax = |s: &[f32]| (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
    for (set, make) in [("E10-calib", contextual as fn(usize) -> CWorld), ("E10b-calib", contextual_gendered)] {
        let (mut right, mut n) = ([0usize; 7], 0usize);
        for w in 100..105 {
            let c = make(w);
            // Gold referent of each fact turn: the person whose question's gold is in it.
            let gold_of = |i: usize| -> Option<String> {
                c.questions.iter().find(|q| q.fact_turns.contains(&i) && c.turns[i].text.contains(&q.candidates[0]))
                    .map(|q| q.text.split_whitespace().nth(3).unwrap().to_string())
            };
            let mut history: Vec<String> = Vec::new();
            let mut names: Vec<String> = Vec::new();
            let mut session = usize::MAX;
            for (i, t) in c.turns.iter().enumerate() {
                if t.session != session { history.clear(); names.clear(); session = t.session; }
                if let (Some(p), Some(gold)) = (pronoun(&t.text), gold_of(i)) {
                    let cands: Vec<String> = names.iter().rev().take(4).cloned().collect();
                    if cands.len() >= 2 && cands.contains(&gold) {
                        let h = history.join("\n");
                        let v0 = score(&format!("{h}\n{}\nIn the last sentence, \"{p}\" refers to", t.text), &cands);
                        let v0n = score(&format!("{}\nIn the last sentence, \"{p}\" refers to", t.text), &cands);
                        let v2 = score(&format!("{h}\n{}\nQuestion: In the last sentence, who is \"{p}\"?\nAnswer:", t.text), &cands);
                        let v2n = score(&format!("{}\nQuestion: In the last sentence, who is \"{p}\"?\nAnswer:", t.text), &cands);
                        let cal = |a: &[f32], b: &[f32]| -> Vec<f32> { a.iter().zip(b).map(|(x, y)| x - y).collect() };
                        let g = cands.iter().position(|x| *x == gold).unwrap();
                        // Substitution: replace the pronoun (whole word, first match) by each name.
                        let subst = |name: &str| -> String {
                            let mut done = false;
                            t.text.split(' ').map(|w| {
                                let core: String = w.chars().filter(|c| c.is_alphabetic()).collect();
                                if !done && core.to_lowercase() == p {
                                    done = true;
                                    let rest: String = w.chars().skip_while(|c| c.is_alphabetic()).collect();
                                    format!("{name}{rest}")
                                } else { w.to_string() }
                            }).collect::<Vec<_>>().join(" ")
                        };
                        let sent_lp = |ctx: &str, name: &str| -> f32 {
                            let toks = lm.encode(&subst(name));
                            let pre = lm.encode(ctx);
                            let pre = if pre.is_empty() { lm.encode("\n") } else { pre };
                            lm.score(&pre, &[toks], &LmInputs::default())[0]
                        };
                        let v4: Vec<f32> = cands.iter().map(|nm| sent_lp(&format!("{h}\n"), nm)).collect();
                        let v4n: Vec<f32> = cands.iter().map(|nm| sent_lp("\n", nm)).collect();
                        const SHOTS: &str = "I saw Harriet at the station. Later Victor arrived.\nHe bought a newspaper.\nIn the last sentence, \"he\" refers to Victor\n\n\
I had lunch with Gloria and Desmond.\nShe ordered the soup.\nIn the last sentence, \"she\" refers to Gloria\n\n\
Walter called me, and then Agnes texted.\nHe sounded tired.\nIn the last sentence, \"he\" refers to Walter\n\n\
I met Rupert at the library. Later Edith joined us.\nShe was reading a novel.\nIn the last sentence, \"she\" refers to Edith\n\n";
                        let v6 = score(&format!("{SHOTS}{h}\n{}\nIn the last sentence, \"{p}\" refers to", t.text), &cands);
                        for (k, s) in [v0.clone(), cal(&v0, &v0n), v2.clone(), cal(&v2, &v2n), v4.clone(), cal(&v4, &v4n), v6].iter().enumerate() { right[k] += (argmax(s) == g) as usize; }
                        n += 1;
                    }
                }
                for m in LexicalMentions.extract(&t.text) {
                    let s = m.alias_of.unwrap_or(m.surface);
                    names.retain(|x| *x != s);
                    names.push(s);
                }
                history.push(t.text.clone());
            }
        }
        let pct = |k: usize| 100.0 * right[k] as f32 / n as f32;
        println!("{set} ({n} pronoun turns): V0 {:.1} | V1 {:.1} | V2 {:.1} | V3 {:.1} | V4 {:.1} | V5 {:.1} | V6 {:.1}", pct(0), pct(1), pct(2), pct(3), pct(4), pct(5), pct(6));
    }
}

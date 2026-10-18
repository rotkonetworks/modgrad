//! Can the frozen model write its own rehearsal material for the night
//! (ctm-lm.md §9.3 step 2)? A capability probe, not a pre-registered test.
//!   cargo run --release -p modgrad-lm-memory-bench --bin night_rehearsal_probe [model]
//!
//! For held-out facts, few-shot prompts ask the model for a paraphrase and a
//! question. Every check is oracle-free, using only the fact's own text:
//! - paraphrase usable: keeps the person and the value, and differs from the original;
//! - question usable: names the person, ends with '?', doesn't contain the value, and
//!   is self-consistent: with the fact in context, the model's own greedy
//!   answer is a substring of the fact.
//! Also reported: whether the self-consistent answer is the fact's value.
//!
//! RESULT 2026-10-11 (SmolLM2-360M, 30 held-out facts): single prompt:
//! paraphrase usable 28/30, question usable 30/30, self-consistent 25/30
//! (all 25 ask for the value). `rehearse()` with 3 greedy styles: only 1.10
//! distinct usable paraphrases per fact; the styles mostly collapse to one
//! pattern. Diversity needs sampling, not more greedy prompts. Sampling plus
//! the own-likelihood filter: see rehearse.rs and bin/rehearsal_filter_probe.

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::fact_set_large;
use modgrad_lm_memory::rehearse::{rehearse, rehearse_with, Sampling};
use modgrad_lm_memory::{FrozenLm, LmInputs};

const PARA: &str = "Rewrite each sentence in different words.
Sentence: Kalin plays the cello.
Rewrite: The cello is the instrument Kalin plays.
Sentence: Vemar lives by the Danube river.
Rewrite: Vemar's home is near the Danube river.
Sentence: Tisro's favourite dessert is baklava.
Rewrite: Baklava is the dessert Tisro likes best.
Sentence: {F}
Rewrite:";

const QUES: &str = "Write a question that asks for the last fact in the sentence.
Sentence: Kalin plays the cello.
Question: Which instrument does Kalin play?
Sentence: Vemar lives by the Danube river.
Question: Which river does Vemar live by?
Sentence: Tisro's favourite dessert is baklava.
Question: What is Tisro's favourite dessert?
Sentence: {F}
Question:";

fn main() {
    let name = std::env::args().nth(1).unwrap_or("HuggingFaceTB/SmolLM2-360M".into());
    let snap = hf_cache_snapshot(&name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.clone() };
    // 5 facts per evaluation relation (6 relations), rotation 0.
    let facts: Vec<_> = fact_set_large(0).into_iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f).collect();
    let none = LmInputs::default();
    let (mut p_ok, mut q_ok, mut q_cons, mut q_right) = (0, 0, 0, 0);
    let low = |s: &str| s.to_lowercase();
    for f in &facts {
        let person = f.statement.split(|c: char| c == ' ' || c == '\'').next().unwrap();
        let para = lm.generate(&lm.encode(&PARA.replace("{F}", &f.statement)), &none, 32, &[]);
        let pu = low(&para).contains(&low(person)) && low(&para).contains(&low(&f.answer)) && low(&para) != low(&f.statement);
        p_ok += pu as usize;
        let q = lm.generate(&lm.encode(&QUES.replace("{F}", &f.statement)), &none, 32, &[]);
        let qu = low(&q).contains(&low(person)) && q.trim_end().ends_with('?') && !low(&q).contains(&low(&f.answer));
        q_ok += qu as usize;
        let (mut cons, mut right) = (false, false);
        let mut ans = String::new();
        if qu {
            ans = lm.generate(&lm.encode(&format!("{}\nQ: {}\nA:", f.statement, q)), &none, 12, &[]);
            let a = low(ans.trim().trim_end_matches('.'));
            cons = !a.is_empty() && low(&f.statement).contains(&a);
            right = cons && a.contains(&low(&f.answer));
        }
        q_cons += cons as usize;
        q_right += right as usize;
        eprintln!("{}\n  para [{}] {}\n  ques [{}] {}\n  ans  [{}] {}", f.statement, if pu { "ok" } else { "--" }, para,
            if qu { "ok" } else { "--" }, q, if right { "ok" } else if cons { "cons" } else { "--" }, ans);
    }
    let n = facts.len();
    // The library version: three paraphrase styles plus a self-checked question.
    let (mut paras, mut qas) = (0usize, 0usize);
    for f in &facts {
        let r = rehearse(&lm, &f.statement);
        paras += r.paraphrases.len();
        qas += r.qas.len();
        eprintln!("rehearse: {} → {:?} | {:?}", f.statement, r.paraphrases, r.qas);
    }
    println!("rehearse(): {:.2} distinct usable paraphrases per fact (of 3 styles), {qas}/{n} self-checked QAs", paras as f32 / n as f32);
    let mut sp = 0usize;
    for (i, f) in facts.iter().enumerate() {
        let r = rehearse_with(&lm, &f.statement, &Sampling { seed: i as u64, ..Sampling::default() });
        sp += r.paraphrases.len();
        if i < 6 { eprintln!("sampled: {} → {:?}", f.statement, r.paraphrases); }
    }
    println!("rehearse_with(default sampling + own-likelihood filter): {:.2} distinct paraphrases per fact", sp as f32 / n as f32);
    println!("{name}: {n} facts | paraphrase usable {p_ok}/{n} | question usable {q_ok}/{n} | self-consistent {q_cons}/{n} | consistent and asks for the value {q_right}/{n}");
}

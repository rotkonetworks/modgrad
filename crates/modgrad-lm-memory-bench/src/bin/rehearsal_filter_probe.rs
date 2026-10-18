//! Which oracle-free filter keeps sampled rehearsal paraphrases true to the
//! episode (ctm-lm.md §9.3 step 2)? Sampling gives varied phrasings but also
//! false ones ("Dmitri's cat is a dog called Tofu") that pass the anchor check.
//!
//!   cargo run --release -p modgrad-lm-memory-bench --bin rehearsal_filter_probe -- gen <dump.json> [model]
//!   cargo run --release -p modgrad-lm-memory-bench --bin rehearsal_filter_probe -- rescore <dump.json> <out.json> <judge model>
//!   cargo run --release -p modgrad-lm-memory-bench --bin rehearsal_filter_probe -- analyse <dump.json> <labels.json>
//!
//! `gen` draws, for 30 held-out facts and 3 styles, one greedy and 4 sampled
//! paraphrases at each of two temperatures, dedupes per fact after
//! normalisation, and records per candidate: anchor pass, round-trip answers
//! (the original's own questions answered from the paraphrase), a yes/no
//! same-meaning score, reconstruction likelihood of the original, and the
//! candidate's own likelihood. `analyse` reports precision and yield per
//! filter against hand labels (true = states exactly the episode's fact and
//! nothing unsupported).

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::fact_set_large;
use modgrad_lm_memory::{FrozenLm, LmInputs};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

const STYLES: &[&str] = &[
    "Rewrite each sentence in different words.
Sentence: Kalin plays the cello.
Rewrite: The cello is the instrument Kalin plays.
Sentence: Vemar lives by the Danube river.
Rewrite: Vemar's home is near the Danube river.
Sentence: {F}
Rewrite:",
    "Say the same thing as a short note to a friend.
Fact: Kalin plays the cello.
Note: Did you know Kalin plays the cello?
Fact: Vemar lives by the Danube river.
Note: Vemar's house is right by the Danube river.
Fact: {F}
Note:",
    "Restate the fact starting with the person's name and the word 'has' or 'is'.
Fact: Tisro's favourite dessert is baklava.
Restated: Tisro is someone whose favourite dessert is baklava.
Fact: Kalin plays the cello.
Restated: Kalin is a cello player.
Fact: {F}
Restated:",
];

/// Asks for the last fact (the "what").
const Q_WHAT: &str = "Write a question that asks for the last fact in the sentence.
Sentence: Kalin plays the cello.
Question: Which instrument does Kalin play?
Sentence: Vemar lives by the Danube river.
Question: Which river does Vemar live by?
Sentence: Tisro's favourite dessert is baklava.
Question: What is Tisro's favourite dessert?
Sentence: {F}
Question:";

/// Asks for the person (the "who").
const Q_WHO: &str = "Write a question whose answer is the person in the sentence.
Sentence: Kalin plays the cello.
Question: Who plays the cello?
Sentence: Vemar lives by the Danube river.
Question: Who lives by the Danube river?
Sentence: Tisro's favourite dessert is baklava.
Question: Whose favourite dessert is baklava?
Sentence: {F}
Question:";

const SAME: &str = "Does the second sentence say the same thing as the first?
First: Kalin plays the cello.
Second: The cello is the instrument Kalin plays.
Answer: Yes
First: Vemar lives by the Danube river.
Second: Vemar swims in the Danube river.
Answer: No
First: Tisro's favourite dessert is baklava.
Second: Tisro is a baklava.
Answer: No
First: Lumo was born in Riga.
Second: Riga is the city where Lumo was born.
Answer: Yes
First: Sefa drives a tractor.
Second: Sefa's tractor is red and old.
Answer: No
First: {E}
Second: {P}
Answer:";

const TEMPS: &[f32] = &[0.6, 0.9];
const SAMPLES: usize = 4;

#[derive(Serialize, Deserialize, Clone)]
struct Probe { question: String, answer: String }

#[derive(Serialize, Deserialize)]
struct FactRec {
    statement: String,
    first: String,
    last: String,
    /// Self-checked questions from the original (None if the check failed).
    what: Option<Probe>,
    who: Option<Probe>,
    /// Mean log-prob of the original after "In other words:" with no paraphrase.
    recon_base: f32,
}

#[derive(Serialize, Deserialize)]
struct Cand {
    fact: usize,
    text: String,
    norm: String,
    /// (style, temperature; 0 = greedy) of every draw that gave this text.
    sources: Vec<(usize, f32)>,
    anchors_ok: bool,
    what_answer: Option<String>,
    who_answer: Option<String>,
    /// log P(" Yes") − log P(" No") on the same-meaning prompt.
    same: f32,
    /// Mean log-prob of the original after the paraphrase + "In other words:".
    recon: f32,
    /// Mean log-prob of the paraphrase under its first generating style.
    own: f32,
}

#[derive(Serialize, Deserialize)]
struct Dump {
    model: String,
    /// Model that computed `same` and `recon` if not the writer.
    #[serde(default)]
    judge: Option<String>,
    facts: Vec<FactRec>,
    cands: Vec<Cand>,
}

fn norm(s: &str) -> String {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

fn anchors(text: &str) -> Vec<String> {
    const STOP: &[&str] = &["the", "and", "his", "her", "its", "who", "was", "are", "is", "has", "for", "with", "that", "this", "from"];
    text.split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase())
        .filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str())).collect()
}

/// Ask `q` with `ctx` in context; greedy, short.
fn ask(lm: &FrozenLm, ctx: &str, q: &str, stop: &[u32]) -> String {
    lm.generate(&lm.encode(&format!("{ctx}\nQ: {q}\nA:")), &LmInputs::default(), 12, stop)
}

/// A question from `tmpl` about `episode`, kept if it ends with '?', doesn't
/// contain `hide`, and the answer from the episode contains `want`.
fn self_checked(lm: &FrozenLm, tmpl: &str, episode: &str, hide: &str, want: &str, stop: &[u32]) -> Option<Probe> {
    let q = lm.generate(&lm.encode(&tmpl.replace("{F}", episode)), &LmInputs::default(), 32, stop);
    if !q.trim_end().ends_with('?') || norm(&q).split(' ').any(|w| w == hide) { return None; }
    let a = ask(lm, episode, &q, stop);
    norm(&a).split(' ').any(|w| w == want).then(|| Probe { question: q, answer: a })
}

fn generate(path: &str, name: &str) {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let eos: Vec<u32> = ["<|endoftext|>", "<|im_end|>"].iter().filter_map(|t| tok.inner().token_to_id(t)).collect();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.into() };
    let none = LmInputs::default();
    let facts: Vec<_> = fact_set_large(0).into_iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(_, f)| f).collect();
    let mut recs = Vec::new();
    let mut cands: Vec<Cand> = Vec::new();
    for (fi, f) in facts.iter().enumerate() {
        let ep = &f.statement;
        let a = anchors(ep);
        let (first, last) = (a[0].clone(), a[a.len() - 1].clone());
        let what = self_checked(&lm, Q_WHAT, ep, &last, &last, &eos);
        let who = self_checked(&lm, Q_WHO, ep, &first, &first, &eos);
        let recon_base = lm.score(&lm.encode("In other words:"), &[lm.encode(&format!(" {ep}"))], &none)[0];
        let mut mine: Vec<Cand> = Vec::new();
        for (si, style) in STYLES.iter().enumerate() {
            let prompt = lm.encode(&style.replace("{F}", ep));
            let mut draws = vec![(0.0f32, lm.generate(&prompt, &none, 40, &eos))];
            for (ti, &t) in TEMPS.iter().enumerate() {
                for k in 0..SAMPLES {
                    let seed = 0x5EED ^ ((fi * 10_000 + si * 1000 + ti * 100 + k) as u64);
                    draws.push((t, lm.generate_sampled(&prompt, &none, 40, &eos, t, 0.95, seed)));
                }
            }
            for (t, text) in draws {
                let n = norm(&text);
                if n.is_empty() { continue; }
                if let Some(c) = mine.iter_mut().find(|c| c.norm == n) { c.sources.push((si, t)); continue; }
                let words: Vec<&str> = n.split(' ').collect();
                let anchors_ok = words.contains(&first.as_str()) && words.contains(&last.as_str()) && n != norm(ep);
                mine.push(Cand { fact: fi, text, norm: n, sources: vec![(si, t)], anchors_ok,
                    what_answer: None, who_answer: None, same: 0.0, recon: 0.0, own: 0.0 });
            }
        }
        for c in mine.iter_mut().filter(|c| c.anchors_ok) {
            c.what_answer = what.as_ref().map(|p| ask(&lm, &c.text, &p.question, &eos));
            c.who_answer = who.as_ref().map(|p| ask(&lm, &c.text, &p.question, &eos));
            let s = lm.score(&lm.encode(&SAME.replace("{E}", ep).replace("{P}", &c.text)), &[lm.encode(" Yes"), lm.encode(" No")], &none);
            c.same = s[0] - s[1];
            c.recon = lm.score(&lm.encode(&format!("{}\nIn other words:", c.text)), &[lm.encode(&format!(" {ep}"))], &none)[0];
            let style = STYLES[c.sources[0].0].replace("{F}", ep);
            c.own = lm.score(&lm.encode(&style), &[lm.encode(&format!(" {}", c.text))], &none)[0];
        }
        eprintln!("[{fi}] {ep}: {} distinct, {} pass anchors | what {:?} | who {:?}", mine.len(),
            mine.iter().filter(|c| c.anchors_ok).count(), what.as_ref().map(|p| &p.question), who.as_ref().map(|p| &p.question));
        recs.push(FactRec { statement: ep.clone(), first, last, what, who, recon_base });
        cands.extend(mine);
    }
    let dump = Dump { model: name.into(), judge: None, facts: recs, cands };
    std::fs::write(path, serde_json::to_string_pretty(&dump).unwrap()).unwrap();
    println!("wrote {} candidates ({} pass anchors) to {path}", dump.cands.len(), dump.cands.iter().filter(|c| c.anchors_ok).count());
}

fn has(ans: &Option<String>, w: &str) -> bool { ans.as_ref().is_some_and(|a| norm(a).split(' ').any(|x| x == w)) }

/// Recompute the judge signals (`same`, `recon`, `recon_base`) with another
/// model, keeping the writer's candidates and `own`.
fn rescore(path: &str, out: &str, name: &str) {
    let mut d: Dump = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 1024, None).unwrap();
    let lm = FrozenLm { model, tok, name: name.into() };
    let none = LmInputs::default();
    for f in d.facts.iter_mut() {
        f.recon_base = lm.score(&lm.encode("In other words:"), &[lm.encode(&format!(" {}", f.statement))], &none)[0];
    }
    for (i, c) in d.cands.iter_mut().filter(|c| c.anchors_ok).enumerate() {
        let ep = &d.facts[c.fact].statement;
        let s = lm.score(&lm.encode(&SAME.replace("{E}", ep).replace("{P}", &c.text)), &[lm.encode(" Yes"), lm.encode(" No")], &none);
        c.same = s[0] - s[1];
        c.recon = lm.score(&lm.encode(&format!("{}\nIn other words:", c.text)), &[lm.encode(&format!(" {ep}"))], &none)[0];
        if i % 20 == 0 { eprintln!("{i}: same {:+.2} | {}", c.same, c.text); }
    }
    d.judge = Some(name.into());
    std::fs::write(out, serde_json::to_string_pretty(&d).unwrap()).unwrap();
}

#[derive(Deserialize, Clone, Copy, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Label { True, Wrong, Harmful }

fn analyse(path: &str, labels: &str) {
    let d: Dump = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    // Labels: fact index → normalised text → true | wrong | harmful (would
    // teach a wrong answer to the recall question). "_rubric" documents them.
    let mut raw: BTreeMap<String, serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(labels).unwrap()).unwrap();
    raw.remove("_rubric");
    let lab: BTreeMap<String, BTreeMap<String, Label>> = raw.into_iter().map(|(k, v)| (k, serde_json::from_value(v).unwrap())).collect();
    let label = |c: &Cand| *lab.get(&c.fact.to_string()).and_then(|m| m.get(&c.norm))
        .unwrap_or_else(|| panic!("unlabelled: [{}] {}", c.fact, c.norm));
    let good = |c: &Cand| label(c) == Label::True;
    let n = d.facts.len() as f32;
    type Filter<'a> = (&'a str, Box<dyn Fn(&Cand) -> bool + 'a>);
    let from = |temps: &'static [f32]| move |c: &Cand| c.sources.iter().any(|s| temps.contains(&s.1));
    let rt = |c: &Cand| { let f = &d.facts[c.fact]; has(&c.what_answer, &f.last) && has(&c.who_answer, &f.first) };
    let rt_what = |c: &Cand| has(&c.what_answer, &d.facts[c.fact].last);
    let pmi = |c: &Cand| c.recon - d.facts[c.fact].recon_base;
    let filters: Vec<Filter> = vec![
        ("anchors, greedy only", Box::new(from(&[0.0]))),
        ("anchors, greedy + T0.6", Box::new(from(&[0.0, 0.6]))),
        ("anchors, greedy + T0.9", Box::new(from(&[0.0, 0.9]))),
        ("anchors, all", Box::new(|_| true)),
        ("+ round-trip what", Box::new(rt_what)),
        ("+ round-trip what+who", Box::new(rt)),
        ("+ same > 0", Box::new(|c: &Cand| c.same > 0.0)),
        ("+ recon pmi > 0", Box::new(move |c: &Cand| pmi(c) > 0.0)),
        ("+ own > -0.6", Box::new(|c: &Cand| c.own > -0.6)),
        ("+ own > -0.5", Box::new(|c: &Cand| c.own > -0.5)),
        ("greedy + T0.6, own > -0.6", Box::new(move |c: &Cand| from(&[0.0, 0.6])(c) && c.own > -0.6)),
    ];
    let pool: Vec<&Cand> = d.cands.iter().filter(|c| c.anchors_ok).collect();
    let pos = pool.iter().filter(|c| good(c)).count();
    let bad = pool.iter().filter(|c| label(c) == Label::Harmful).count();
    println!("writer {}, judge {}: {} anchor-passing candidates, {pos} true ({:.0}%), {bad} harmful", d.model,
        d.judge.as_deref().unwrap_or(&d.model), pool.len(), 100.0 * pos as f32 / pool.len() as f32);
    println!("{:<34} {:>5} {:>5} {:>9} {:>9} {:>7} {:>8}", "filter", "kept", "true", "precision", "true/fact", "recall", "harmful");
    for (name, f) in &filters {
        let kept: Vec<_> = pool.iter().filter(|c| f(c)).collect();
        let t = kept.iter().filter(|c| good(c)).count();
        let h = kept.iter().filter(|c| label(c) == Label::Harmful).count();
        let facts_hit = (0..d.facts.len()).filter(|&i| kept.iter().any(|c| c.fact == i && good(c))).count();
        println!("{name:<34} {:>5} {t:>5} {:>8.0}% {:>9.2} {:>6.0}% {h:>4} {:>3.0}%  ({facts_hit}/{} facts with ≥1 true)", kept.len(),
            100.0 * t as f32 / kept.len().max(1) as f32, t as f32 / n, 100.0 * t as f32 / pos.max(1) as f32,
            100.0 * h as f32 / kept.len().max(1) as f32, d.facts.len());
    }
    // Threshold-free view of the scalar signals: AUROC of true vs not, and of harmful vs not.
    let auroc = |s: &dyn Fn(&Cand) -> f32, pos: &dyn Fn(&Cand) -> bool| {
        let (p, q): (Vec<&Cand>, Vec<&Cand>) = pool.iter().copied().partition(|c| pos(c));
        let wins: f32 = p.iter().map(|a| q.iter().map(|b| match s(a).total_cmp(&s(b)) {
            std::cmp::Ordering::Greater => 1.0, std::cmp::Ordering::Equal => 0.5, _ => 0.0 }).sum::<f32>()).sum();
        wins / (p.len() * q.len()).max(1) as f32
    };
    for (name, s) in [("same", Box::new(|c: &Cand| c.same) as Box<dyn Fn(&Cand) -> f32>),
                      ("recon pmi", Box::new(move |c: &Cand| pmi(c))), ("own", Box::new(|c: &Cand| c.own))] {
        println!("AUROC {name:<10} true vs rest {:.3} | not-harmful vs harmful {:.3}", auroc(&*s, &good), auroc(&*s, &|c| label(c) != Label::Harmful));
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("gen") => generate(&args[2], args.get(3).map(String::as_str).unwrap_or("HuggingFaceTB/SmolLM2-360M")),
        Some("rescore") => rescore(&args[2], &args[3], &args[4]),
        Some("analyse") => analyse(&args[2], &args[3]),
        _ => eprintln!("usage: rehearsal_filter_probe gen <dump.json> [model] | rescore <dump.json> <out.json> <judge model> | analyse <dump.json> <labels.json>"),
    }
}

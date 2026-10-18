//! E14 (ctm-lm.md §14, after E13): coreference resolved at write time.
//! The agent stores each turn; a turn with a pronoun is linked to the person
//! the resolver picks from the conversation so far. A question about that
//! person then finds the turn through the index.
//!   cargo run --release -p modgrad-lm-memory-bench --bin e14_coref
//!
//! PRE-REGISTERED (written 2026-10-18, before the first run):
//! - Reader SmolLM2-360M bf16 (frozen); agent with `LexicalMentions`,
//!   conversation boundaries explicit (`begin_conversation`).
//! - Sets: E10's pronoun questions (worlds 0–7; the pronoun always refers to
//!   the last-named person) and E10b (`contextual_gendered`, worlds 0–7; two
//!   people of different genders named together, referent first half the
//!   time).
//! - Resolvers: NONE, RECENCY (last name), LM-360M and LM-3B (`LmCoref`,
//!   window 4 turns, candidates the last 4 names, scored "In the last
//!   sentence, "<pronoun>" refers to <name>").
//! - EVIDENCE: the turn stating the person's fact is among
//!   `recall_about(question)`. ANSWER: 4-way calibrated with the recalled
//!   turns as stamped notes. ORACLE: the fact turn as the only note.
//! - COREF WORKS if LM-3B EVIDENCE ≥ 90 on both sets and its ANSWER is
//!   within 10 of ORACLE.
//! - Predictions: NONE ≈ 0 evidence; RECENCY 100 on E10, ≈ 50 on E10b;
//!   LM-360M ≈ 75 on E10b; LM-3B ≥ 90 on both.
//!
//! RESULT (2026-10-18): COREF WORKS: NO. Evidence / answer — E10: NONE 0 /
//! 31, RECENCY 100 / 100, LM-360M 88 / 88, LM-3B 73 / 67; E10b: NONE 0 / 21,
//! RECENCY 58 / 69, LM-360M 56 / 69, LM-3B 83 / 85; ORACLE answer 100 on
//! both. Linking works when the resolver is right; 3B uses gender (E10b)
//! but on E10 picks the first-named person for the second "she" more often
//! than recency does.
//!
//! PRE-REGISTERED v2 (written 2026-10-18 after P2, before any v2 run on these
//! worlds): adds LM-3B-FEWSHOT (`LmCoref { few_shot: true }`, the four worked
//! examples chosen on calibration worlds 100–104 by bin/p2_coref_probe:
//! 87 / 100 there). Same bar: COREF WORKS if LM-3B-FEWSHOT evidence ≥ 90 on
//! both sets and its answer within 10 of ORACLE. Prediction: passes on E10b,
//! borderline on E10 (calibration 87 on 15 turns).
//!
//! RESULT v2 (2026-10-18): COREF WORKS: NO, by one question. LM-3B-FEWSHOT
//! evidence / answer E10 89.6 / 87.5 (bar 90 / within 10 of 100), E10b
//! 95.8 / 95.8. Earlier resolvers reproduced exactly. As predicted: E10b
//! passes, E10 borderline. Write-time resolution reaches 90–96% of pronoun
//! turns vs 50–54% for any read-side approach (E11, E13).

use std::path::PathBuf;

use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family_bf16};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory_bench::bench::CALIBRATION;
use modgrad_lm_memory_bench::contextual::{contextual, contextual_gendered, CKind, CWorld};
use modgrad_lm_memory::coref::{LmCoref, RecencyCoref};
use modgrad_lm_memory::mentions::LexicalMentions;
use modgrad_lm_memory_bench::timeline::{DAYS, PLACES};
use modgrad_lm_memory::{Agent, AgentConfig, FrozenLm, LmInputs, ReadPath, Recalled, TextRead};
use modgrad_memory::entity::Coref;
use modgrad_memory::episode::Stamp;

fn load(name: &str) -> FrozenLm {
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    FrozenLm { model: load_hf_llama_family_bf16(&snap, 2048, None).unwrap(), tok, name: name.into() }
}

fn scores(lm: &FrozenLm, inp: &LmInputs, q: &str, cands: &[String]) -> Vec<f32> {
    let prompt = lm.encode(&format!("Q: {q}\nA:"));
    let conts: Vec<Vec<u32>> = cands.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
    lm.score(&prompt, &conts, inp)
}
fn argmax(s: &[f32]) -> usize { (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() }
fn stamped(c: &CWorld, i: usize) -> String { let t = &c.turns[i]; format!("On {}, {}: {}", DAYS[t.day], PLACES[t.place], t.text) }

fn main() {
    let lm = load("HuggingFaceTB/SmolLM2-360M");
    let big = load("HuggingFaceTB/SmolLM3-3B");
    let none = LmInputs::default();
    println!("E14 write-time coreference, reader SmolLM2-360M bf16; % evidence / % answer (calibrated)");
    for (set, make) in [("E10", contextual as fn(usize) -> CWorld), ("E10b", contextual_gendered)] {
        let worlds: Vec<CWorld> = (0..8).map(make).collect();
        // The person's own fact turn: the fact turn holding the gold value.
        let own = |c: &CWorld, qi: usize| -> usize {
            let q = &c.questions[qi];
            *q.fact_turns.iter().find(|&&i| c.turns[i].text.contains(&q.candidates[0])).unwrap()
        };
        let qs: Vec<(usize, usize)> = worlds.iter().enumerate()
            .flat_map(|(w, c)| c.questions.iter().enumerate().filter(|(_, q)| q.kind == CKind::Pronoun).map(move |(qi, _)| (w, qi))).collect();
        let priors: Vec<Vec<f32>> = qs.iter().map(|&(w, qi)| { let q = &worlds[w].questions[qi]; scores(&lm, &none, &q.text, &q.candidates) }).collect();
        let answer = |notes: Vec<String>, j: usize, w: usize, qi: usize| -> bool {
            let q = &worlds[w].questions[qi];
            let s = scores(&lm, &TextRead.inputs(&lm, &Recalled { texts: notes, ..Default::default() }), &q.text, &q.candidates);
            let cal: Vec<f32> = s.iter().zip(&priors[j]).map(|(a, b)| a - b).collect();
            argmax(&cal) == 0
        };
        let oracle = qs.iter().enumerate().filter(|&(j, &(w, qi))| answer(vec![stamped(&worlds[w], own(&worlds[w], qi))], j, w, qi)).count();
        println!("{set} ({} questions): ORACLE answer {:.1}", qs.len(), 100.0 * oracle as f32 / qs.len() as f32);
        let resolvers: Vec<(&str, Option<Box<dyn Coref + '_>>)> = vec![
            ("NONE", None),
            ("RECENCY", Some(Box::new(RecencyCoref))),
            ("LM-360M", Some(Box::new(LmCoref { lm: &lm, window: 4, max_candidates: 4, few_shot: false }))),
            ("LM-3B", Some(Box::new(LmCoref { lm: &big, window: 4, max_candidates: 4, few_shot: false }))),
            ("LM-3B-FEWSHOT", Some(Box::new(LmCoref { lm: &big, window: 4, max_candidates: 4, few_shot: true }))),
        ];
        for (rname, coref) in resolvers {
            let coref: Option<std::rc::Rc<Box<dyn Coref + '_>>> = coref.map(std::rc::Rc::new);
            let (mut ev, mut ans) = (0usize, 0usize);
            for (w, c) in worlds.iter().enumerate() {
                let dir = PathBuf::from(format!("/tmp/claude-1000/e14-{set}-{rname}-w{w}"));
                let _ = std::fs::remove_dir_all(&dir);
                let cfg = AgentConfig { key_layer: lm.model.blocks.len() - 2, kv_layers: Vec::new(),
                    calibration: CALIBRATION.iter().map(|s| s.to_string()).collect(), capacity: 256 };
                let mut agent = Agent::open(&dir, &lm, cfg).unwrap().with_mentions(Box::new(LexicalMentions));
                if let Some(r) = &coref { agent = agent.with_coref(Box::new(Shared(r.clone()))); }
                let mut ids = Vec::new();
                let mut last_session = usize::MAX;
                for t in &c.turns {
                    if t.session != last_session { agent.begin_conversation(); last_session = t.session; }
                    ids.push(agent.observe_at(&t.text, Stamp { time: t.session as u64, place: PLACES[t.place].into() }));
                }
                for (j, &(qw, qi)) in qs.iter().enumerate() {
                    if qw != w { continue; }
                    let got = agent.recall_about(&c.questions[qi].text);
                    ev += got.contains(&ids[own(c, qi)]) as usize;
                    let notes: Vec<String> = got.iter().filter_map(|e| ids.iter().position(|x| x == e)).map(|i| stamped(c, i)).collect();
                    ans += answer(notes, j, w, qi) as usize;
                }
            }
            println!("  {rname:13} evidence {:5.1} | answer {:5.1}", 100.0 * ev as f32 / qs.len() as f32, 100.0 * ans as f32 / qs.len() as f32);
        }
    }
}

/// Lets one resolver serve several agents in turn.
struct Shared<'a>(std::rc::Rc<Box<dyn Coref + 'a>>);
impl Coref for Shared<'_> {
    fn resolve(&self, h: &[String], t: &str, n: &[String]) -> Vec<String> { self.0.resolve(h, t, n) }
}

//! Night step 2 (ctm-lm.md §9.3): the frozen model writes its own rehearsal
//! material about an episode: several paraphrases in different styles and
//! several questions with self-checked answers. Every filter uses only the
//! episode's own text (oracle-free). Held-out items become the night's probe
//! set; the rest are training material.
//!
//! Measured on SmolLM2-360M (bin/night_rehearsal_probe, 30 held-out facts):
//! paraphrase usable 28/30, question usable 30/30, self-consistent 25/30.
//! Greedy decoding gives only ~1.1 distinct usable paraphrases per fact over 3
//! styles, so [`rehearse_with`] adds sampled ones. Sampling brings false
//! paraphrases that keep both anchors ("Dmitri's cat is a dog called Tofu",
//! "Beatriz's sister is allergic to strawberries"); the only oracle-free
//! signal that separates them at 360M is the paraphrase's own likelihood
//! under its prompt (bin/rehearsal_filter_probe, 239 hand-labelled
//! candidates, benchmarks/rehearsal_filter_v1):
//!
//! | kept                          | true/fact | precision | harmful |
//! |-------------------------------|-----------|-----------|---------|
//! | greedy only                   | 0.93      | 85%       | 0%      |
//! | + 8 samples/style, anchors    | 4.37      | 55%       | 14%     |
//! | + own likelihood > −0.5       | 2.87      | 83%       | 4%      |
//! | + own likelihood > −0.4       | 2.27      | 91%       | 1%      |
//!
//! (harmful = would teach a wrong answer to the recall question.) At 360M a
//! yes/no same-meaning prompt (AUROC 0.49), round-trip answers from the
//! paraphrase, and reconstruction likelihood of the episode (AUROC 0.70)
//! don't separate them. The thresholds were picked on that same pool.
//!
//! A bigger judge does: the same yes/no prompt scored by SmolLM3-3B has AUROC
//! 0.91; P(yes) > P(no) keeps 3.87 true/fact at 82% precision, 2% harmful;
//! with a margin > 3, 1.93/fact at 95%, 0% harmful. Not wired in: a judge
//! other than the model being trained is a design choice (ctm-lm.md §9.3).

use crate::lm::{FrozenLm, LmInputs};

/// Few-shot styles for paraphrases. Varied on purpose: one pattern copied 30
/// times doesn't make a fact recallable from other phrasings.
const PARA_STYLES: &[&str] = &[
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

const QUESTION: &str = "Write a question that asks for the last fact in the sentence.
Sentence: Kalin plays the cello.
Question: Which instrument does Kalin play?
Sentence: Vemar lives by the Danube river.
Question: Which river does Vemar live by?
Sentence: Tisro's favourite dessert is baklava.
Question: What is Tisro's favourite dessert?
Sentence: {F}
Question:";

/// A self-checked question about an episode and the answer the model gave
/// with the episode in context.
#[derive(Debug, Clone, PartialEq)]
pub struct Qa { pub question: String, pub answer: String }

/// Rehearsal material for one episode.
#[derive(Debug, Clone, Default)]
pub struct Rehearsal { pub paraphrases: Vec<String>, pub qas: Vec<Qa> }

/// Content words of `text` (lowercase, ≥ 3 letters) that a paraphrase must keep.
fn anchors(text: &str) -> Vec<String> {
    const STOP: &[&str] = &["the", "and", "his", "her", "its", "who", "was", "are", "is", "has", "for", "with", "that", "this", "from"];
    text.split(|c: char| !c.is_alphanumeric()).map(|w| w.to_lowercase())
        .filter(|w| w.len() >= 3 && !STOP.contains(&w.as_str())).collect()
}

/// The episode cut before its last content word ("Erik is allergic to"):
/// a cue whose continuation is the episode's "what". Oracle-free.
pub fn prefix_cue(episode: &str) -> Option<String> {
    let last = anchors(episode).pop()?;
    let low = episode.to_lowercase();
    let at = low.rfind(&last)?;
    let cue = episode[..at].trim_end();
    (!cue.is_empty()).then(|| cue.to_string())
}

/// Generate rehearsal material for `episode`, with the oracle-free filters:
/// - a paraphrase keeps the episode's first and last content words (who and
///   what) and differs from the episode;
/// - a question ends with '?' and doesn't contain the last content word;
/// - its answer, generated greedily with the episode in context, is a
///   non-empty substring of the episode.
pub fn rehearse(lm: &FrozenLm, episode: &str) -> Rehearsal {
    rehearse_with(lm, episode, &Sampling { per_temp: 0, ..Sampling::default() })
}

/// Sampled paraphrases for [`rehearse_with`].
#[derive(Debug, Clone)]
pub struct Sampling {
    /// Draws per style at each temperature (top-p 0.95).
    pub per_temp: usize,
    pub temps: Vec<f32>,
    /// Keep a paraphrase only if its mean token log-probability under its
    /// own prompt exceeds this (applies to the greedy one too).
    pub min_own_logprob: f32,
    pub seed: u64,
}

impl Default for Sampling {
    fn default() -> Self { Sampling { per_temp: 4, temps: vec![0.6, 0.9], min_own_logprob: -0.5, seed: 0 } }
}

fn norm(s: &str) -> String {
    s.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).collect::<Vec<_>>().join(" ")
}

/// [`rehearse`] plus sampled paraphrases, filtered by their own likelihood
/// (see the module docs for what that buys).
pub fn rehearse_with(lm: &FrozenLm, episode: &str, cfg: &Sampling) -> Rehearsal {
    let none = LmInputs::default();
    let low = episode.to_lowercase();
    let a = anchors(episode);
    let (first, last) = match (a.first(), a.last()) { (Some(f), Some(l)) => (f.clone(), l.clone()), _ => return Rehearsal::default() };
    let mut out = Rehearsal::default();
    let mut seen = vec![norm(episode)];
    for (si, style) in PARA_STYLES.iter().enumerate() {
        let prompt = lm.encode(&style.replace("{F}", episode));
        let mut cands = vec![lm.generate(&prompt, &none, 40, &[])];
        for (ti, &t) in cfg.temps.iter().enumerate() {
            for k in 0..cfg.per_temp {
                let seed = cfg.seed ^ ((si * 10_000 + ti * 100 + k) as u64);
                cands.push(lm.generate_sampled(&prompt, &none, 40, &[], t, 0.95, seed));
            }
        }
        for p in cands {
            let n = norm(&p);
            let words: Vec<&str> = n.split(' ').collect();
            if !words.contains(&first.as_str()) || !words.contains(&last.as_str()) || seen.contains(&n) { continue; }
            seen.push(n);
            if lm.score(&prompt, &[lm.encode(&format!(" {p}"))], &none)[0] <= cfg.min_own_logprob { continue; }
            out.paraphrases.push(p);
        }
    }
    let q = lm.generate(&lm.encode(&QUESTION.replace("{F}", episode)), &none, 32, &[]);
    if q.trim_end().ends_with('?') && !q.to_lowercase().contains(&last) {
        let ans = lm.generate(&lm.encode(&format!("{episode}\nQ: {q}\nA:")), &none, 12, &[]);
        let al = ans.trim().trim_end_matches('.').to_lowercase();
        if !al.is_empty() && low.contains(&al) {
            out.qas.push(Qa { question: q, answer: ans.trim().to_string() });
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Prefix cues (training input) never equal or contain the evaluation
    /// question or the answer.
    #[test]
    fn prefix_cues_are_disjoint_from_evaluation() {
        for rot in 0..3 {
            for f in crate::bench::fact_set_large(rot) {
                let c = prefix_cue(&f.statement).expect("cue");
                assert!(f.statement.starts_with(&c));
                assert!(!c.to_lowercase().contains(&f.answer.to_lowercase()), "{c}");
                assert_ne!(c.to_lowercase(), f.question.to_lowercase());
            }
        }
        assert_eq!(prefix_cue("Erik is allergic to strawberries.").as_deref(), Some("Erik is allergic to"));
    }

    #[test]
    fn anchors_are_who_and_what() {
        let a = anchors("Kira drives a Saab.");
        assert_eq!(a.first().unwrap(), "kira");
        assert_eq!(a.last().unwrap(), "saab");
    }
}

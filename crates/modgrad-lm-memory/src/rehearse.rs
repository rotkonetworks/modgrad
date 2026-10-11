//! Night step 2 (ctm-lm.md §9.3): the frozen model writes its own rehearsal
//! material about an episode: several paraphrases in different styles and
//! several questions with self-checked answers. Every filter uses only the
//! episode's own text (oracle-free). Held-out items become the night's probe
//! set; the rest are training material.
//!
//! Measured on SmolLM2-360M (bin/night_rehearsal_probe, 30 held-out facts):
//! paraphrase usable 28/30, question usable 30/30, self-consistent 25/30.
//! Greedy decoding gives only ~1.1 distinct usable paraphrases per fact over 3
//! styles; varied phrasings need sampled decoding (TODO).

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

/// Generate rehearsal material for `episode`, with the oracle-free filters:
/// - a paraphrase keeps the episode's first and last content words (who and
///   what) and differs from the episode;
/// - a question ends with '?' and doesn't contain the last content word;
/// - its answer, generated greedily with the episode in context, is a
///   non-empty substring of the episode.
pub fn rehearse(lm: &FrozenLm, episode: &str) -> Rehearsal {
    let none = LmInputs::default();
    let low = episode.to_lowercase();
    let a = anchors(episode);
    let (first, last) = match (a.first(), a.last()) { (Some(f), Some(l)) => (f.clone(), l.clone()), _ => return Rehearsal::default() };
    let mut out = Rehearsal::default();
    for style in PARA_STYLES {
        let p = lm.generate(&lm.encode(&style.replace("{F}", episode)), &none, 40, &[]);
        let pl = p.to_lowercase();
        if pl.contains(&first) && pl.contains(&last) && pl.trim_end_matches('.') != low.trim_end_matches('.') && !out.paraphrases.contains(&p) {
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

    #[test]
    fn anchors_are_who_and_what() {
        let a = anchors("Kira drives a Saab.");
        assert_eq!(a.first().unwrap(), "kira");
        assert_eq!(a.last().unwrap(), "saab");
    }
}

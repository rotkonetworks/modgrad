//! Does a new statement update an earlier one (the same fact, a new
//! value)? Asked of the frozen model as a yes/no question at write time,
//! for pairs about the same entity (ctm-lm.md §12). Similarity of the two
//! texts can't tell this: for one person, "lives in Bergen" / "has moved
//! to Quito" and "cat is called Pepper" / "plays the harp" are equally
//! alike in the model's states.

use modgrad_memory::entity::UpdateJudge;

use crate::lm::{FrozenLm, LmInputs};

/// Generic worked examples (no benchmark vocabulary).
const SHOTS: &str = "Statement 1: Mara's phone is black.\nStatement 2: Mara bought a new red phone.\nDoes statement 2 change the fact in statement 1? Yes\n\n\
Statement 1: Mara's phone is black.\nStatement 2: Mara works at a bank.\nDoes statement 2 change the fact in statement 1? No\n\n\
Statement 1: Theo studies law.\nStatement 2: Theo switched to studying medicine.\nDoes statement 2 change the fact in statement 1? Yes\n\n\
Statement 1: Theo studies law.\nStatement 2: Theo has two brothers.\nDoes statement 2 change the fact in statement 1? No\n\n";

/// log P(Yes) − log P(No) that `new` updates `old`; > 0 means it does.
pub fn update_margin(lm: &FrozenLm, old: &str, new: &str) -> f32 {
    let prompt = lm.encode(&format!("{SHOTS}Statement 1: {old}\nStatement 2: {new}\nDoes statement 2 change the fact in statement 1?"));
    let s = lm.score(&prompt, &[lm.encode(" Yes"), lm.encode(" No")], &LmInputs::default());
    s[0] - s[1]
}

/// [`UpdateJudge`] by the frozen model's yes/no margin. The threshold is
/// fitted on calibration data (E8: SmolLM3-3B, 2.0; 360M can't judge).
pub struct LmUpdateJudge<'a> { pub lm: &'a FrozenLm, pub threshold: f32 }

impl UpdateJudge for LmUpdateJudge<'_> {
    fn updates(&self, older: &str, newer: &str) -> bool { update_margin(self.lm, older, newer) > self.threshold }
}

/// Lexical "asks about the past" (English, v1): the question wants the
/// value an update replaced.
pub fn asks_past(query: &str) -> bool {
    const CUES: &[&str] = &["before", "previously", "used to", "formerly", "originally", "earlier", "former", "prior to"];
    let q = query.to_lowercase();
    CUES.iter().any(|c| q.split(|ch: char| !ch.is_alphanumeric() && ch != ' ').any(|part| part.contains(c)))
}

/// Lexical "asks when or where" (English, v1): the question wants the
/// environment's stamp of the episode, not its content.
pub fn asks_when_where(query: &str) -> bool {
    let q = query.to_lowercase();
    let words: Vec<&str> = q.split(|c: char| !c.is_alphanumeric()).collect();
    words.iter().any(|w| matches!(*w, "when" | "where" | "day" | "date" | "time" | "place"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn when_where_cues() {
        assert!(super::asks_when_where("On which day did you hear that Vera moved?"));
        assert!(super::asks_when_where("Where were you when you heard that?"));
        assert!(!super::asks_when_where("What is Farid's cat called now?"));
    }

    #[test]
    fn past_cues() {
        assert!(super::asks_past("What did Emil do for a living before?"));
        assert!(super::asks_past("Which city did Kira live in before moving?"));
        assert!(!super::asks_past("Which city does Kira live in now?"));
    }
}

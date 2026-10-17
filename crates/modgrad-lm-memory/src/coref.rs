//! Write-time coreference (ctm-lm.md §14, after E13): who a turn's pronoun
//! stands for is resolved when the turn is stored, so the index links the
//! turn to that person; the read can't recover it later (E13).
//!
//! Two resolvers behind `modgrad_memory::entity::Coref`: the most recently
//! named person (a baseline), and the frozen model scoring each candidate.
//! Pronoun detection is English and lexical (v1).

use modgrad_memory::entity::Coref;

use crate::lm::{FrozenLm, LmInputs};

const PRONOUNS: &[&str] = &["she", "he", "her", "him", "his", "hers", "they", "them", "their"];

/// The first pronoun in `turn`, if any (lower-case).
pub fn pronoun(turn: &str) -> Option<String> {
    turn.split(|c: char| !c.is_alphabetic()).map(str::to_lowercase).find(|w| PRONOUNS.contains(&w.as_str()))
}

/// The most recently mentioned name.
pub struct RecencyCoref;

impl Coref for RecencyCoref {
    fn resolve(&self, _history: &[String], turn: &str, names: &[String]) -> Vec<String> {
        if pronoun(turn).is_none() { return Vec::new(); }
        names.last().cloned().into_iter().collect()
    }
}

/// Worked examples (generic names and activities, none from any benchmark):
/// the last-named referent, a first-named referent decided by gender, both
/// pronouns. Chosen on calibration worlds (bin/p2_coref_probe: zero-shot
/// 60 / 77, these 87 / 100 on E10 / E10b calibration turns).
const SHOTS: &str = "I saw Harriet at the station. Later Victor arrived.\nHe bought a newspaper.\nIn the last sentence, \"he\" refers to Victor\n\n\
I had lunch with Gloria and Desmond.\nShe ordered the soup.\nIn the last sentence, \"she\" refers to Gloria\n\n\
Walter called me, and then Agnes texted.\nHe sounded tired.\nIn the last sentence, \"he\" refers to Walter\n\n\
I met Rupert at the library. Later Edith joined us.\nShe was reading a novel.\nIn the last sentence, \"she\" refers to Edith\n\n";

/// The frozen model reads the recent conversation and scores "the pronoun
/// refers to <name>" for each recently mentioned name, after `SHOTS`.
pub struct LmCoref<'a> { pub lm: &'a FrozenLm, pub window: usize, pub max_candidates: usize, pub few_shot: bool }

impl Coref for LmCoref<'_> {
    fn resolve(&self, history: &[String], turn: &str, names: &[String]) -> Vec<String> {
        let Some(p) = pronoun(turn) else { return Vec::new() };
        let cands: Vec<&String> = names.iter().rev().take(self.max_candidates).collect();
        if cands.is_empty() { return Vec::new(); }
        if cands.len() == 1 { return vec![cands[0].clone()]; }
        let recent = &history[history.len().saturating_sub(self.window)..];
        let shots = if self.few_shot { SHOTS } else { "" };
        let prompt = self.lm.encode(&format!("{shots}{}\n{turn}\nIn the last sentence, \"{p}\" refers to", recent.join("\n")));
        let conts: Vec<Vec<u32>> = cands.iter().map(|n| self.lm.encode(&format!(" {n}"))).collect();
        let s = self.lm.score(&prompt, &conts, &LmInputs::default());
        let best = (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap();
        vec![cands[best].clone()]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recency_resolves_only_turns_with_pronouns() {
        let names = vec!["Ansel".to_string(), "Corin".to_string()];
        assert_eq!(RecencyCoref.resolve(&[], "She has taken up judo.", &names), vec!["Corin".to_string()]);
        assert!(RecencyCoref.resolve(&[], "The tram was late.", &names).is_empty());
        assert!(RecencyCoref.resolve(&[], "She left.", &[]).is_empty());
        assert_eq!(pronoun("I gave him the lamp."), Some("him".into()));
        assert_eq!(pronoun("Shelby left."), None);
    }
}

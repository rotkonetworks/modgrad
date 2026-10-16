//! Recall as typed stages (ctm-lm.md §12–13 review): resolve the query's
//! entities into candidate episodes, then narrow them, one rule per stage.
//! Each stage is a pure function over candidates, testable without a model,
//! and swappable without touching the agent.
//!
//! The stages here are v1 heuristics written against E8 (lexical, English);
//! they are separate so a learned stage can replace any one of them.

use modgrad_memory::entity::EntityIndex;
use modgrad_memory::episode::{EpisodeId, Stamp};

/// A recalled episode, with what the stages may look at.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate { pub id: EpisodeId, pub text: String, pub stamp: Option<Stamp> }

/// What is being asked.
#[derive(Debug, Clone, Copy)]
pub struct Query<'q> { pub text: &'q str, pub past: bool }

/// One narrowing rule. Candidates arrive and leave in time order.
pub trait Narrow {
    fn name(&self) -> &'static str;
    fn narrow(&self, q: &Query, cands: Vec<Candidate>, entities: &EntityIndex) -> Vec<Candidate>;
}

pub fn run(stages: &[&dyn Narrow], q: &Query, mut cands: Vec<Candidate>, entities: &EntityIndex) -> Vec<Candidate> {
    for s in stages { cands = s.narrow(q, cands, entities); }
    cands
}

/// If the query names a place some candidates were stamped with, keep only
/// those (namesakes met at different places).
pub struct AtNamedPlace;

impl Narrow for AtNamedPlace {
    fn name(&self) -> &'static str { "at-named-place" }
    fn narrow(&self, q: &Query, cands: Vec<Candidate>, _: &EntityIndex) -> Vec<Candidate> {
        let t = q.text.to_lowercase();
        let here: Vec<Candidate> = cands.iter()
            .filter(|c| c.stamp.as_ref().is_some_and(|s| !s.place.is_empty() && t.contains(&s.place.to_lowercase()))).cloned().collect();
        if here.is_empty() { cands } else { here }
    }
}

fn words(t: &str) -> Vec<String> {
    t.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(str::to_lowercase).collect()
}

/// If the query quotes exactly one candidate (at least `min_share` of its
/// words appear in the query), keep only that one.
pub struct Quoted { pub min_share: f32 }

impl Narrow for Quoted {
    fn name(&self) -> &'static str { "quoted" }
    fn narrow(&self, q: &Query, cands: Vec<Candidate>, _: &EntityIndex) -> Vec<Candidate> {
        let qw = words(q.text);
        let quoted: Vec<Candidate> = cands.iter().filter(|c| {
            let w = words(&c.text);
            !w.is_empty() && w.iter().filter(|x| qw.contains(x)).count() as f32 >= self.min_share * w.len() as f32
        }).cloned().collect();
        if quoted.len() == 1 { quoted } else { cands }
    }
}

/// Keep what is current: candidates no other candidate updates. For a
/// query about the past, keep instead the ones that were updated. If that
/// leaves nothing, keep everything.
pub struct Current;

impl Narrow for Current {
    fn name(&self) -> &'static str { "current" }
    fn narrow(&self, q: &Query, cands: Vec<Candidate>, entities: &EntityIndex) -> Vec<Candidate> {
        if cands.len() <= 1 { return cands; }
        let ids: Vec<EpisodeId> = cands.iter().map(|c| c.id).collect();
        let updated = |c: &Candidate| entities.superseded_by(c.id).is_some_and(|n| ids.contains(&n));
        let keep: Vec<Candidate> = cands.iter().filter(|c| updated(c) == q.past).cloned().collect();
        if keep.is_empty() { cands } else { keep }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(slot: u32, text: &str, time: u64, place: &str) -> Candidate {
        Candidate { id: EpisodeId { slot, generation: 0 }, text: text.into(), stamp: Some(Stamp { time, place: place.into() }) }
    }
    fn q(text: &str, past: bool) -> Query<'_> { Query { text, past } }

    #[test]
    fn named_place_picks_the_namesake_met_there() {
        let ix = EntityIndex::new();
        let cs = vec![c(0, "Tea was born in Porto.", 1, "at the gym"), c(1, "Tea was born in Quito.", 5, "at home")];
        let got = AtNamedPlace.narrow(&q("Think of the Tea you see at home. Where was Tea born?", false), cs.clone(), &ix);
        assert_eq!(got, vec![cs[1].clone()]);
        assert_eq!(AtNamedPlace.narrow(&q("Where was Tea born?", false), cs.clone(), &ix), cs);
    }

    #[test]
    fn quoted_keeps_only_a_unique_quote() {
        let ix = EntityIndex::new();
        let cs = vec![c(0, "Vera works as a librarian.", 1, "x"), c(1, "Vera has started a new job as a nurse.", 5, "y")];
        let got = Quoted { min_share: 0.9 }.narrow(&q("On which day did you hear that Vera has started a new job as a nurse?", false), cs.clone(), &ix);
        assert_eq!(got, vec![cs[1].clone()]);
        assert_eq!(Quoted { min_share: 0.9 }.narrow(&q("What does Vera do now?", false), cs.clone(), &ix), cs);
    }

    #[test]
    fn current_and_past_split_on_supersession() {
        let mut ix = EntityIndex::new();
        let cs = vec![c(0, "Farid's cat is called Tofu.", 1, "x"), c(1, "Farid adopted a new cat called Luna.", 5, "y")];
        ix.supersede(cs[0].id, cs[1].id);
        assert_eq!(Current.narrow(&q("now?", false), cs.clone(), &ix), vec![cs[1].clone()]);
        assert_eq!(Current.narrow(&q("before?", true), cs.clone(), &ix), vec![cs[0].clone()]);
        // Nothing superseded: a past question keeps everything.
        assert_eq!(Current.narrow(&q("before?", true), cs.clone(), &EntityIndex::new()), cs);
    }
}

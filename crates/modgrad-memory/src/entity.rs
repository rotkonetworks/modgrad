//! Entities: who (or what) episodes are about, kept across contexts.
//!
//! Spec: docs/design/ctm-lm.md §12. An entity is a stable id, the names it
//! goes by (a proper name, and aliases bound to it such as a role), and the
//! episodes that mention it. Episodes stay in the [`EpisodeStore`]; this
//! index only links them.
//!
//! - Mentions come from a [`Mentions`] extractor (language-specific, behind
//!   the trait). A mention may bind an alias to a name ("my sister, Aino").
//! - Names are matched after [`normalise`]; an alias bound to a name is a
//!   second name of the same entity, so a later mention of the alias alone
//!   links to it.
//! - Namesakes are not split at write: two people with one name share an
//!   entity until something tells them apart. The read narrows by context
//!   (e.g. the place stamp) or reports the ambiguity.
//!
//! [`EpisodeStore`]: crate::episode::EpisodeStore

use serde::{Deserialize, Serialize};

use crate::episode::EpisodeId;

/// One mention in a text. `alias_of` is set when the text binds this
/// surface form to a name ("my sister, Aino" → `my sister` alias of `Aino`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mention { pub surface: String, pub alias_of: Option<String> }

/// Finds mentions in a text. Implementations are language- and
/// domain-specific; the index is not.
pub trait Mentions {
    fn extract(&self, text: &str) -> Vec<Mention>;
}

/// Resolves who a turn refers to by pronoun, at write time: given the
/// conversation so far and the names already mentioned in it (most recent
/// last), the names the new turn's pronouns stand for (empty if none).
/// Implementations may be rules or a model.
pub trait Coref {
    fn resolve(&self, history: &[String], turn: &str, names: &[String]) -> Vec<String>;
}

/// Decides whether a newer statement updates an older one (the same fact,
/// a new value). Implementations may ask a model.
pub trait UpdateJudge {
    fn updates(&self, older: &str, newer: &str) -> bool;
}

/// A time expression in a text, resolved against the environment's date:
/// bytes `start..end` of the text say `resolved` ("yesterday" → "7 May
/// 2023"). The resolved form is as precise as the expression (a month for
/// "last month", never a day).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TimeRef { pub start: usize, pub end: usize, pub resolved: String }

/// Resolves relative time expressions at write time, when the date they
/// are relative to is known. `day` is the turn's stamp time read as days
/// since 1970-01-01 (civil calendar); a store whose stamps count something
/// else (sessions, ticks) must not plug one in. Implementations may be
/// rules or a model; spans are in text order and don't overlap.
pub trait TimeResolver {
    fn resolve(&self, text: &str, day: u64) -> Vec<TimeRef>;
}

/// `text` with each resolved expression followed by its resolution in
/// parentheses: "a choir rehearsal yesterday (7 May 2023)". The original
/// words are kept.
pub fn annotate(text: &str, refs: &[TimeRef]) -> String {
    let mut out = String::with_capacity(text.len() + 16 * refs.len());
    let mut at = 0;
    for r in refs {
        out.push_str(&text[at..r.end]);
        out.push_str(&format!(" ({})", r.resolved));
        at = r.end;
    }
    out.push_str(&text[at..]);
    out
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct EntityId(pub u32);

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Entity {
    /// Normalised names, the first one it was met under first.
    pub names: Vec<String>,
    /// Episodes that mention it, in the order they were linked.
    pub episodes: Vec<EpisodeId>,
}

/// Case-folded, whitespace-collapsed surface form.
pub fn normalise(s: &str) -> String {
    s.split_whitespace().map(|w| w.to_lowercase()).collect::<Vec<_>>().join(" ")
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EntityIndex {
    entities: Vec<Entity>,
    /// `(older, newer)`: `newer` updates `older`.
    superseded: Vec<(EpisodeId, EpisodeId)>,
}

impl EntityIndex {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.entities.len() }
    pub fn is_empty(&self) -> bool { self.entities.is_empty() }
    pub fn get(&self, id: EntityId) -> Option<&Entity> { self.entities.get(id.0 as usize) }
    /// Every entity, in the order first met.
    pub fn iter(&self) -> impl Iterator<Item = &Entity> { self.entities.iter() }

    /// The entity known by `surface`, if any.
    pub fn find(&self, surface: &str) -> Option<EntityId> {
        let n = normalise(surface);
        self.entities.iter().position(|e| e.names.contains(&n)).map(|i| EntityId(i as u32))
    }

    fn find_or_add(&mut self, surface: &str) -> EntityId {
        self.find(surface).unwrap_or_else(|| {
            self.entities.push(Entity { names: vec![normalise(surface)], episodes: Vec::new() });
            EntityId(self.entities.len() as u32 - 1)
        })
    }

    /// Link `episode` to the entities its mentions name, creating entities
    /// for new names and binding aliases. An alias already bound elsewhere is
    /// re-bound (a new boss); the old entity keeps its past episodes.
    /// Returns the linked entities, without duplicates.
    pub fn observe(&mut self, episode: EpisodeId, mentions: &[Mention]) -> Vec<EntityId> {
        let mut linked = Vec::new();
        for m in mentions {
            let id = match &m.alias_of {
                Some(name) => {
                    let id = self.find_or_add(name);
                    let alias = normalise(&m.surface);
                    for e in &mut self.entities { e.names.retain(|n| *n != alias); }
                    self.entities[id.0 as usize].names.push(alias);
                    id
                }
                None => self.find_or_add(&m.surface),
            };
            if !linked.contains(&id) { linked.push(id); }
        }
        for id in &linked {
            let eps = &mut self.entities[id.0 as usize].episodes;
            if !eps.contains(&episode) { eps.push(episode); }
        }
        linked
    }

    /// Record that `newer` updates `older`.
    pub fn supersede(&mut self, older: EpisodeId, newer: EpisodeId) {
        if older != newer && !self.superseded.contains(&(older, newer)) { self.superseded.push((older, newer)); }
    }

    /// The episode that updates `ep`, if any (the latest such).
    pub fn superseded_by(&self, ep: EpisodeId) -> Option<EpisodeId> {
        self.superseded.iter().rev().find(|(o, _)| *o == ep).map(|(_, n)| *n)
    }

    /// Entities named in `mentions` that are already known (aliases
    /// resolve to their entity); unknown names are skipped.
    pub fn resolve(&self, mentions: &[Mention]) -> Vec<EntityId> {
        let mut out = Vec::new();
        for m in mentions {
            let target = m.alias_of.as_deref().unwrap_or(&m.surface);
            if let Some(id) = self.find(target) && !out.contains(&id) { out.push(id); }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ep(i: u32) -> EpisodeId { EpisodeId { slot: i, generation: 0 } }
    fn name(s: &str) -> Mention { Mention { surface: s.into(), alias_of: None } }
    fn alias(s: &str, of: &str) -> Mention { Mention { surface: s.into(), alias_of: Some(of.into()) } }

    #[test]
    fn same_name_across_contexts_is_one_entity() {
        let mut ix = EntityIndex::new();
        let a = ix.observe(ep(0), &[name("Aino")]);
        let b = ix.observe(ep(7), &[name("aino")]);
        assert_eq!(a, b);
        assert_eq!(ix.get(a[0]).unwrap().episodes, vec![ep(0), ep(7)]);
    }

    #[test]
    fn alias_binds_then_resolves_alone() {
        let mut ix = EntityIndex::new();
        let aino = ix.observe(ep(0), &[alias("my boss", "Aino"), name("Aino")])[0];
        // Later, only the alias is used.
        assert_eq!(ix.observe(ep(5), &[name("My boss")]), vec![aino]);
        assert_eq!(ix.resolve(&[name("Aino")]), vec![aino]);
        assert_eq!(ix.get(aino).unwrap().episodes, vec![ep(0), ep(5)]);
    }

    #[test]
    fn rebinding_an_alias_moves_it_but_keeps_history() {
        let mut ix = EntityIndex::new();
        let aino = ix.observe(ep(0), &[alias("my boss", "Aino")])[0];
        ix.observe(ep(1), &[name("my boss")]);
        let lars = ix.observe(ep(2), &[alias("my boss", "Lars")])[0];
        assert_ne!(aino, lars);
        assert_eq!(ix.resolve(&[name("my boss")]), vec![lars]);
        assert_eq!(ix.get(aino).unwrap().episodes, vec![ep(0), ep(1)]);
    }

    #[test]
    fn supersession_is_recorded() {
        let mut ix = EntityIndex::new();
        ix.supersede(ep(0), ep(3));
        ix.supersede(ep(0), ep(3));
        assert_eq!(ix.superseded_by(ep(0)), Some(ep(3)));
        assert_eq!(ix.superseded_by(ep(3)), None);
    }

    #[test]
    fn annotate_keeps_the_words_and_adds_the_resolution() {
        let t = "I went yesterday and will go next month.";
        let refs = [TimeRef { start: 7, end: 16, resolved: "7 May 2023".into() }, TimeRef { start: 29, end: 39, resolved: "June 2023".into() }];
        assert_eq!(annotate(t, &refs), "I went yesterday (7 May 2023) and will go next month (June 2023).");
        assert_eq!(annotate(t, &[]), t);
    }

    #[test]
    fn unknown_names_resolve_to_nothing() {
        let ix = EntityIndex::new();
        assert!(ix.resolve(&[name("Nobody")]).is_empty());
    }
}

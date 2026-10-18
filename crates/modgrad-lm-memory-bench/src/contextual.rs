//! Context-dependent episodes (E10, ctm-lm.md §13): turns whose meaning
//! is in their conversation, not in their words. "She has taken up judo"
//! means something only after "I ran into Ansel"; "I took the second one"
//! only after what was offered. A turn's moment is taken in that context;
//! its text is not. This is the test of whether moments carry anything a
//! note can't.
//!
//! Vocabulary (names, values, filler) shares nothing with E8's evaluation
//! worlds or the moment-read training worlds (tested).

use modgrad_compute::neuron::SimpleRng;

use crate::timeline::{Turn, DAYS, PLACES};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CKind {
    /// Two people, the same pronoun fact about each ("She has taken up …").
    Pronoun,
    /// A choice resolved by position ("I took the second one").
    Ellipsis,
}

pub const CKINDS: [CKind; 2] = [CKind::Pronoun, CKind::Ellipsis];

#[derive(Debug, Clone)]
pub struct CQuestion {
    pub kind: CKind,
    pub text: String,
    /// Gold first, then 3 others.
    pub candidates: Vec<String>,
    /// The turns that state the answer (the context-dependent ones).
    pub fact_turns: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct CWorld { pub turns: Vec<Turn>, pub questions: Vec<CQuestion> }

pub const CNAMES: &[&str] = &[
    "Ansel", "Bettina", "Corin", "Delphine", "Esko", "Fiona", "Gideon", "Hilde", "Ivo", "Johanna", "Kaspar", "Liesel",
    "Magnus", "Nora", "Orvar", "Pia", "Ruben", "Selma", "Tuomas", "Ulrike", "Valter", "Wilma", "Xaver", "Ylva",
];
const HOBBIES: &[&str] = &["judo", "chess", "pottery", "rowing", "archery", "fencing", "knitting", "climbing", "sailing", "juggling"];
const ITEMS: &[&str] = &["lantern", "ladle", "poster", "mirror", "blanket", "teapot", "vase", "rug", "basket", "candle"];
const CFILLER: &[&str] = &[
    "The queue at the bank was long.", "My shoes got soaked on the walk.", "The radiator makes a ticking noise.",
    "A pigeon landed on the windowsill.", "The ice cream van parked outside.", "We found an old map in the drawer.",
    "The hedge across the lane got trimmed.", "The elevator was painfully slow.",
];

fn shuffle<T>(rng: &mut SimpleRng, v: &mut [T]) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

fn choices(rng: &mut SimpleRng, gold: &str, must: &[&str], pool: &[&str]) -> Vec<String> {
    let mut out = vec![gold.to_string()];
    out.extend(must.iter().map(|s| s.to_string()));
    let mut rest: Vec<&str> = pool.iter().copied().filter(|v| !out.iter().any(|o| o == v)).collect();
    shuffle(rng, &mut rest);
    out.extend(rest.iter().take(4 - out.len()).map(|s| s.to_string()));
    out
}

const PAIRS: usize = 3;
const CHOICES: usize = 4;

struct CVocab { hobbies: &'static [&'static str], items: &'static [&'static str], filler: &'static [&'static str] }

// Training vocabulary for context-dependent turns: synthetic names, and
// hobbies / items / filler disjoint from E10's (tested).
const TRAIN_HOBBIES: &[&str] = &["surfing", "cycling", "boxing", "dancing", "golf", "hiking", "skating", "bowling", "origami", "kayaking"];
const TRAIN_ITEMS: &[&str] = &["stool", "pillow", "jacket", "kettlebell", "bucket", "notebook", "spoon", "towel", "hammock", "globe"];

/// World `w`: 3 pronoun pairs (6 questions) and 4 choices (4 questions),
/// each in its own conversation with a filler turn, on its own day/place.
pub fn contextual(w: usize) -> CWorld {
    let mut rng = SimpleRng::new(0xC0_7E_0000 + w as u64);
    let mut names: Vec<String> = CNAMES.iter().map(|s| s.to_string()).collect();
    shuffle(&mut rng, &mut names);
    build(rng, names, &CVocab { hobbies: HOBBIES, items: ITEMS, filler: CFILLER })
}

/// A training world with E10's structure and none of its vocabulary.
pub fn contextual_training(w: usize) -> CWorld {
    let mut rng = SimpleRng::new(0x7C_7E_0000 + w as u64);
    let mut names: Vec<String> = Vec::new();
    while names.len() < PAIRS * 2 + CHOICES {
        let n = crate::bench::synthetic_name(&mut rng);
        if !names.contains(&n) { names.push(n); }
    }
    build(rng, names, &CVocab { hobbies: TRAIN_HOBBIES, items: TRAIN_ITEMS, filler: crate::bench::TRAIN_FILLER })
}

fn build(mut rng: SimpleRng, names: Vec<String>, v: &CVocab) -> CWorld {
    let mut names = names.into_iter();
    let mut turns: Vec<Turn> = Vec::new();
    let mut questions = Vec::new();
    let mut session = 0;
    let mut open = |rng: &mut SimpleRng| { let s = session; session += 1; (s, (s / 2).min(DAYS.len() - 1), rng.below(PLACES.len())) };
    let say = |turns: &mut Vec<Turn>, (s, day, place): (usize, usize, usize), text: String| {
        turns.push(Turn { session: s, day, place, text });
        turns.len() - 1
    };
    for _ in 0..PAIRS {
        let (p, q) = (names.next().unwrap(), names.next().unwrap());
        let (p, q) = (p.as_str(), q.as_str());
        let mut h = v.hobbies.to_vec();
        shuffle(&mut rng, &mut h);
        let ctx = open(&mut rng);
        say(&mut turns, ctx, format!("I ran into {p} at the market."));
        let a = say(&mut turns, ctx, format!("She has taken up {}.", h[0]));
        say(&mut turns, ctx, v.filler[rng.below(v.filler.len())].to_string());
        say(&mut turns, ctx, format!("Later {q} came over."));
        let b = say(&mut turns, ctx, format!("She has taken up {}.", h[1]));
        for (who, gold, other) in [(p, h[0], h[1]), (q, h[1], h[0])] {
            questions.push(CQuestion { kind: CKind::Pronoun, text: format!("Which hobby has {who} taken up?"),
                candidates: choices(&mut rng, gold, &[other], v.hobbies), fact_turns: vec![a, b] });
        }
    }
    for _ in 0..CHOICES {
        let p = names.next().unwrap();
        let p = p.as_str();
        let mut it = v.items.to_vec();
        shuffle(&mut rng, &mut it);
        let ctx = open(&mut rng);
        say(&mut turns, ctx, format!("{p} offered me the {} or the {}.", it[0], it[1]));
        say(&mut turns, ctx, v.filler[rng.below(v.filler.len())].to_string());
        let f = say(&mut turns, ctx, "I took the second one.".to_string());
        questions.push(CQuestion { kind: CKind::Ellipsis, text: format!("Which item did I take from {p}?"),
            candidates: choices(&mut rng, it[1], &[it[0]], v.items), fact_turns: vec![f] });
    }
    CWorld { turns, questions }
}

const FEMALE: &[&str] = &["Matilda", "Rosalind", "Beatrix", "Henrietta", "Ophelia", "Philippa", "Winifred", "Gwendolyn", "Clementine", "Imogen", "Lavinia", "Marigold"];
const MALE: &[&str] = &["Bartholomew", "Cornelius", "Ignatius", "Lysander", "Montgomery", "Reginald", "Thaddeus", "Ambrose", "Barnaby", "Cuthbert", "Ferdinand", "Horatio"];

/// E10b (pre-registered in `bin/e14_coref`): two people named together,
/// one woman and one man, then a pronoun for one of them. The referent is
/// the first-named person half the time, so "the last name" is right only
/// half the time; gender decides. One fact turn per conversation.
pub fn contextual_gendered(w: usize) -> CWorld {
    let mut rng = SimpleRng::new(0x6E_7E_0000 + w as u64);
    let (mut f, mut m) = (FEMALE.to_vec(), MALE.to_vec());
    shuffle(&mut rng, &mut f);
    shuffle(&mut rng, &mut m);
    let mut turns: Vec<Turn> = Vec::new();
    let mut questions = Vec::new();
    for i in 0..6 {
        let (woman, man) = (f[i], m[i]);
        let she = rng.below(2) == 0;
        let first_is_referent = rng.below(2) == 0;
        let (referent, other) = if she { (woman, man) } else { (man, woman) };
        let (a, b) = if first_is_referent { (referent, other) } else { (other, referent) };
        let mut hb = HOBBIES.to_vec();
        shuffle(&mut rng, &mut hb);
        let (s, day, place) = (i, (i / 2).min(DAYS.len() - 1), rng.below(PLACES.len()));
        turns.push(Turn { session: s, day, place, text: format!("I ran into {a} and {b} at the market.") });
        let fact = turns.len();
        turns.push(Turn { session: s, day, place, text: format!("{} has taken up {}.", if she { "She" } else { "He" }, hb[0]) });
        turns.push(Turn { session: s, day, place, text: CFILLER[rng.below(CFILLER.len())].to_string() });
        questions.push(CQuestion { kind: CKind::Pronoun, text: format!("Which hobby has {referent} taken up?"),
            candidates: choices(&mut rng, hb[0], &[], HOBBIES), fact_turns: vec![fact] });
    }
    CWorld { turns, questions }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::timeline::{timeline, training_timeline};

    #[test]
    fn gendered_worlds_defeat_recency_half_the_time() {
        let mut last_is_referent = 0;
        let mut n = 0;
        for w in 0..20 {
            let c = contextual_gendered(w);
            for q in &c.questions {
                let intro = &c.turns[q.fact_turns[0] - 1].text;
                let referent = q.text.split_whitespace().nth(3).unwrap();
                let last = intro.split_whitespace().nth(5).unwrap();
                last_is_referent += (last == referent) as usize;
                n += 1;
            }
        }
        let share = last_is_referent as f32 / n as f32;
        assert!((0.35..=0.65).contains(&share), "recency would be right {share:.2} of the time");
    }

    #[test]
    fn contextual_training_shares_no_content_with_e10() {
        let words = |c: &CWorld| -> std::collections::BTreeSet<String> {
            c.turns.iter().map(|t| t.text.clone()).chain(c.questions.iter().flat_map(|q| q.candidates.clone()))
                .flat_map(|s| s.split(|ch: char| !ch.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>()).filter(|w| w.len() > 3).collect()
        };
        let eval: std::collections::BTreeSet<String> = (0..40).flat_map(|w| words(&contextual(w))).collect();
        let allowed = ["came", "over", "offered", "took", "second", "later", "market", "into", "taken", "which", "item", "from", "hobby", "with"];
        for w in 0..50 {
            let t = contextual_training(w);
            assert_eq!(t.questions.len(), PAIRS * 2 + CHOICES);
            let shared: Vec<String> = words(&t).intersection(&eval).filter(|x| !allowed.contains(&x.as_str())).cloned().collect();
            assert!(shared.is_empty(), "training world {w} shares {shared:?}");
        }
    }

    #[test]
    fn contextual_worlds_are_well_formed_and_disjoint() {
        let words = |it: &mut dyn Iterator<Item = String>| -> std::collections::BTreeSet<String> {
            it.flat_map(|s| s.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>()).filter(|w| w.len() > 3).collect()
        };
        let others: std::collections::BTreeSet<String> = (0..8).map(timeline).chain((0..160).map(training_timeline))
            .flat_map(|t| t.turns.into_iter().map(|x| x.text).chain(t.questions.into_iter().flat_map(|q| q.candidates)).collect::<Vec<_>>())
            .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>()).collect();
        let allowed = ["came", "over", "offered", "took", "second", "later", "market", "into", "taken", "which", "item", "from", "hobby", "with"];
        for w in 0..8 {
            let c = contextual(w);
            assert_eq!(c.questions.len(), PAIRS * 2 + CHOICES);
            assert!(c.turns.windows(2).all(|p| p[0].session <= p[1].session));
            for q in &c.questions {
                let mut cs = q.candidates.clone();
                cs.sort();
                cs.dedup();
                assert_eq!(cs.len(), 4, "{q:?}");
                // The fact turns never name the answer's owner: the point.
                let who = q.text.split_whitespace().find(|t| CNAMES.contains(&t.trim_end_matches('?'))).unwrap().trim_end_matches('?');
                assert!(q.fact_turns.iter().all(|&i| !c.turns[i].text.contains(who)), "{q:?}");
            }
            let mine = words(&mut c.turns.iter().map(|t| t.text.clone()).chain(c.questions.iter().flat_map(|q| q.candidates.clone())));
            let shared: Vec<&String> = mine.iter().filter(|x| others.contains(*x) && !allowed.contains(&x.as_str())).collect();
            assert!(shared.is_empty(), "world {w} shares {shared:?}");
        }
    }
}

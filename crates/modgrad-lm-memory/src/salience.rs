//! Salience worlds (E23, ctm-lm.md §14): routine events and events that
//! matter, mixed in one stream of conversations. Each person has one event,
//! salient (a lottery win, a broken leg, a wedding) or routine (lunch, a
//! shop purchase, a bus taken), and one question about it. Which kind an
//! event is lives only in the benchmark's labels; the memory sees text.

use modgrad_compute::neuron::SimpleRng;

use crate::bench::{DISTRACTORS, NAMES};
use crate::timeline::{Turn, DAYS, PLACES};

struct Event { statement: &'static str, question: &'static str, values: &'static [&'static str] }

const SALIENT: &[Event] = &[
    Event { statement: "{P} won the lottery and bought a house in {X}.", question: "Where did {P} buy a house after winning the lottery?",
        values: &["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bergen", "Hanoi", "Porto", "Quito"] },
    Event { statement: "{P} broke a leg falling off a {X} last week.", question: "What did {P} fall off when breaking a leg?",
        values: &["ladder", "horse", "roof", "bicycle", "wall", "boat", "balcony", "tractor"] },
    Event { statement: "{P} got married in secret to a {X}.", question: "Who did {P} secretly marry? A",
        values: &["firefighter", "violinist", "astronaut", "surgeon", "fisherman", "magician", "sculptor", "diplomat"] },
    Event { statement: "{P}'s house burned down and the fire started in the {X}.", question: "Where did the fire in {P}'s house start? In the",
        values: &["kitchen", "attic", "garage", "basement", "bedroom", "chimney", "shed", "hallway"] },
];

const ROUTINE: &[Event] = &[
    Event { statement: "{P} had {X} for lunch.", question: "What did {P} have for lunch?",
        values: &["soup", "pasta", "rice", "salad", "noodles", "bread", "eggs", "beans"] },
    Event { statement: "{P} bought some {X} at the shop.", question: "What did {P} buy at the shop?",
        values: &["milk", "butter", "apples", "flour", "cheese", "onions", "sugar", "tea"] },
    Event { statement: "{P} took the {X} bus to work.", question: "Which bus did {P} take to work? The",
        values: &["early", "late", "blue", "green", "red", "slow", "express", "night"] },
    Event { statement: "{P} watered the {X} in the morning.", question: "What did {P} water in the morning? The",
        values: &["roses", "tomatoes", "lawn", "ferns", "herbs", "tulips", "hedge", "cactus"] },
];

#[derive(Debug, Clone)]
pub struct SQuestion { pub text: String, pub candidates: Vec<String>, pub turn: usize, pub salient: bool }

#[derive(Debug, Clone)]
pub struct SWorld { pub turns: Vec<Turn>, pub questions: Vec<SQuestion> }

fn shuffle<T>(rng: &mut SimpleRng, v: &mut [T]) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

/// World `w`: 6 salient and 6 routine events (12 people), spread over 12
/// conversations with 2 filler turns each.
pub fn salience_world(w: usize) -> SWorld {
    let mut rng = SimpleRng::new(0x5A11_0000 + w as u64);
    let mut names: Vec<&str> = NAMES.to_vec();
    shuffle(&mut rng, &mut names);
    let mut fill: Vec<&str> = DISTRACTORS.to_vec();
    shuffle(&mut rng, &mut fill);
    let mut fill = fill.into_iter().cycle();
    let mut events: Vec<(bool, String, String, Vec<String>)> = Vec::new();
    for i in 0..12 {
        let salient = i % 2 == 0;
        let pool = if salient { SALIENT } else { ROUTINE };
        let e = &pool[(i / 2) % pool.len()];
        let p = names[i];
        let mut vals = e.values.to_vec();
        shuffle(&mut rng, &mut vals);
        let cands: Vec<String> = vals.iter().take(4).map(|s| s.to_string()).collect();
        events.push((salient, e.statement.replace("{P}", p).replace("{X}", vals[0]), e.question.replace("{P}", p), cands));
    }
    shuffle(&mut rng, &mut events);
    let mut turns = Vec::new();
    let mut questions = Vec::new();
    for (s, (salient, stmt, q, cands)) in events.into_iter().enumerate() {
        let place = rng.below(PLACES.len());
        let day = (s / 2).min(DAYS.len() - 1);
        let mut items = vec![Some(stmt), None, None];
        shuffle(&mut rng, &mut items);
        for it in items {
            match it {
                Some(text) => { questions.push(SQuestion { text: q.clone(), candidates: cands.clone(), turn: turns.len(), salient }); turns.push(Turn { session: s, day, place, text }); }
                None => turns.push(Turn { session: s, day, place, text: fill.next().unwrap().to_string() }),
            }
        }
    }
    SWorld { turns, questions }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn salience_worlds_are_well_formed() {
        for w in 0..8 {
            let s = salience_world(w);
            assert_eq!(s.questions.len(), 12);
            assert_eq!(s.questions.iter().filter(|q| q.salient).count(), 6);
            for q in &s.questions {
                assert!(s.turns[q.turn].text.contains(&q.candidates[0]), "{q:?}");
                let mut c = q.candidates.clone();
                c.sort();
                c.dedup();
                assert_eq!(c.len(), 4);
            }
        }
    }
}

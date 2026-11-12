//! ROUTINE (docs/design/feel1-surprise.md, "World"): a seeded simulator of six
//! people living a routine for 12 days, three times of day each.
//!
//! * 6 people, 6 places, 12 days × 3 times of day = 36 steps. At every step
//!   every person has exactly one event: 216 events per episode, in step order
//!   (people in a seeded random order within a step).
//! * Routine: per episode each person has one usual place for each time of day
//!   (uniform, repeats allowed).
//! * Deviation: at each step, with probability 0.2 the person is at a uniformly
//!   random *other* place. Deviations use the routine events' templates, so
//!   surprise cannot be read from phrasing.
//! * Outcome: independently, with probability 0.25 the event carries an outcome
//!   clause, positive or negative with equal probability.
//! * Templates: 4 event templates and, per valence, 4 clauses; index 3 of each
//!   is held out. [`Split::Train`] uses indices 0..3, [`Split::Test`] all four,
//!   uniformly.
//!
//! Unit seeds are derived as `state_track::build_split` does
//! (`carried::Rng::keyed(seed, 200, i)`); the repository convention is Train
//! seed 1, Test seed 0.

use modgrad_compute::neuron::SimpleRng;

use crate::carried::Rng;
pub use crate::state_track::Split;

pub const PEOPLE: [&str; 6] = ["Mira", "Kalin", "Tomas", "Ana", "Joon", "Ifeoma"];
pub const PLACES: [&str; 6] = ["the office", "the café", "the gym", "the library", "the station", "home"];
pub const TIMES: [&str; 3] = ["morning", "afternoon", "evening"];
pub const DAYS: usize = 12;
pub const STEPS: usize = DAYS * TIMES.len();
pub const EVENTS: usize = STEPS * PEOPLE.len();
pub const P_DEVIATION: f32 = 0.2;
pub const P_OUTCOME: f32 = 0.25;

/// Index 3 is the held-out template.
pub const TEMPLATES: [&str; 4] = [
    "On day {D} in the {S}, {P} was at {T}.",
    "Day {D}, {S}: {P} went to {T}.",
    "{P} spent the {S} of day {D} at {T}.",
    "{S} of day {D} — {P}: {T}.",
];
/// Index 3 is the held-out clause.
pub const POSITIVE: [&str; 4] = [" It went really well.", " That turned out great.", " A lovely time.", " Things could not have gone better."];
pub const NEGATIVE: [&str; 4] = [" It went badly.", " That was a miserable time.", " Everything went wrong.", " It was a disaster from start to finish."];
pub const HELD_OUT: usize = 3;

#[derive(Debug, Clone)]
pub struct Event {
    pub text: String,
    pub person: usize,
    pub place: usize,
    /// 1-based.
    pub day: usize,
    /// Index into [`TIMES`].
    pub tod: usize,
    /// 0..[`STEPS`]: `(day - 1) * 3 + tod`.
    pub step: usize,
    pub deviation: bool,
    /// `Some(true)` positive, `Some(false)` negative.
    pub outcome: Option<bool>,
    /// Index into [`TEMPLATES`].
    pub template: usize,
    /// Index into [`POSITIVE`] / [`NEGATIVE`] (by the outcome's valence).
    pub clause: Option<usize>,
}

impl Event {
    pub fn heldout_template(&self) -> bool { self.template == HELD_OUT }
    pub fn heldout_clause(&self) -> bool { self.clause == Some(HELD_OUT) }
    /// The text up to and including its first full stop (the outcome clause is not in it).
    pub fn first_sentence(&self) -> &str {
        match self.text.find('.') { Some(i) => &self.text[..=i], None => &self.text }
    }
}

#[derive(Debug, Clone)]
pub struct Episode {
    /// The unit seed the episode was built from.
    pub seed: u64,
    pub split: Split,
    /// `[person][time of day]`: the usual place.
    pub routines: [[usize; 3]; 6],
    /// [`EVENTS`] events in step order.
    pub events: Vec<Event>,
}

/// One episode from its unit seed.
pub fn episode(seed: u64, split: Split) -> Episode {
    let mut rng = SimpleRng::new(seed);
    let n_tpl = match split { Split::Train => 3, Split::Test => 4 };
    let mut routines = [[0usize; 3]; 6];
    for p in 0..PEOPLE.len() { for t in 0..TIMES.len() { routines[p][t] = rng.below(PLACES.len()); } }
    let mut events = Vec::with_capacity(EVENTS);
    for step in 0..STEPS {
        let (day, tod) = (step / TIMES.len() + 1, step % TIMES.len());
        let mut order: Vec<usize> = (0..PEOPLE.len()).collect();
        for i in (1..order.len()).rev() { let j = rng.below(i + 1); order.swap(i, j); }
        for person in order {
            let usual = routines[person][tod];
            let deviation = rng.next_f32() < P_DEVIATION;
            let place = if deviation { (usual + 1 + rng.below(PLACES.len() - 1)) % PLACES.len() } else { usual };
            let (outcome, clause) = if rng.next_f32() < P_OUTCOME {
                let positive = rng.below(2) == 0;
                (Some(positive), Some(rng.below(n_tpl)))
            } else { (None, None) };
            let template = rng.below(n_tpl);
            let mut text = TEMPLATES[template]
                .replace("{D}", &day.to_string()).replace("{S}", TIMES[tod]).replace("{P}", PEOPLE[person]).replace("{T}", PLACES[place]);
            if let (Some(pos), Some(c)) = (outcome, clause) { text.push_str(if pos { POSITIVE[c] } else { NEGATIVE[c] }); }
            events.push(Event { text, person, place, day, tod, step, deviation, outcome, template, clause });
        }
    }
    Episode { seed, split, routines, events }
}

/// The unit seed of unit `i` under base `seed` (as `state_track::build_split`).
pub fn unit_seed(seed: u64, i: usize) -> u64 { Rng::keyed(seed, 200, i as u64).next_u64() }

/// `n` episodes (Train seed 1, Test seed 0 by convention).
pub fn build_split(n: usize, seed: u64, split: Split) -> Vec<Episode> {
    (0..n).map(|i| episode(unit_seed(seed, i), split)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_and_coverage() {
        let ep = episode(unit_seed(0, 3), Split::Test);
        assert_eq!(ep.events.len(), 216);
        let mut seen = std::collections::HashSet::new();
        for (i, e) in ep.events.iter().enumerate() {
            assert!(seen.insert((e.person, e.step)), "duplicate (person, step)");
            assert_eq!(e.step, i / 6, "events are in step order");
            assert_eq!(e.step, (e.day - 1) * 3 + e.tod);
        }
        assert_eq!(seen.len(), 216);
    }

    #[test]
    fn rates() {
        let eps = build_split(200, 0, Split::Test);
        let n = (eps.len() * EVENTS) as f64;
        let dev = eps.iter().flat_map(|e| &e.events).filter(|e| e.deviation).count() as f64 / n;
        let out = eps.iter().flat_map(|e| &e.events).filter(|e| e.outcome.is_some()).count() as f64 / n;
        assert!((0.18..=0.22).contains(&dev), "deviation rate {dev}");
        assert!((0.23..=0.27).contains(&out), "outcome rate {out}");
    }

    #[test]
    fn train_has_no_held_out() {
        let held: Vec<&str> = POSITIVE[3..].iter().chain(&NEGATIVE[3..]).copied().collect();
        for ep in build_split(30, 1, Split::Train) {
            for e in &ep.events {
                assert!(e.template < 3 && e.clause.map_or(true, |c| c < 3));
                assert!(held.iter().all(|c| !e.text.contains(c)));
                assert!(!e.text.contains('—'));
            }
        }
        // Test uses all four of each.
        let t = build_split(30, 0, Split::Test);
        for k in 0..4 {
            assert!(t.iter().flat_map(|e| &e.events).any(|e| e.template == k), "template {k} unused");
            assert!(t.iter().flat_map(|e| &e.events).any(|e| e.outcome == Some(true) && e.clause == Some(k)), "positive clause {k} unused");
            assert!(t.iter().flat_map(|e| &e.events).any(|e| e.outcome == Some(false) && e.clause == Some(k)), "negative clause {k} unused");
        }
    }

    #[test]
    fn deviation_and_text() {
        for ep in build_split(20, 0, Split::Test) {
            for e in &ep.events {
                let usual = ep.routines[e.person][e.tod];
                if e.deviation { assert_ne!(e.place, usual); } else { assert_eq!(e.place, usual); }
                let lower = e.text.to_lowercase();
                assert!(e.text.contains(PEOPLE[e.person]) && e.text.contains(PLACES[e.place]), "{}", e.text);
                assert!(lower.contains(&format!("day {}", e.day)) && e.text.contains(TIMES[e.tod]), "{}", e.text);
                if let (Some(pos), Some(c)) = (e.outcome, e.clause) {
                    assert!(e.text.ends_with(if pos { POSITIVE[c] } else { NEGATIVE[c] }));
                    assert!(!e.first_sentence().contains("went badly") && e.first_sentence().ends_with('.'));
                }
            }
        }
    }
}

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
//! * Variety (docs/design/feel4-routine-variety.md): at variety level 1, `Split::Train`
//!   draws from 12 event templates and, per valence, 10 clauses: the existing indices
//!   0..3 plus training-only extras at indices 4.. ([`TEMPLATES_EXTRA`], [`POSITIVE_EXTRA`],
//!   [`NEGATIVE_EXTRA`]). The world (routines, deviations, outcomes, people order) is drawn from
//!   the unit's RNG exactly as at level 0; the level-1 template and clause indices come from a
//!   separate RNG derived from the unit seed, so level 1 is the same worlds in other words.
//!   `Split::Test` ignores the level.
//!
//! Unit seeds are derived as `state_track::build_split` does
//! (`carried::Rng::keyed(seed, 200, i)`); the repository convention is Train
//! seed 1, Test seed 0.

use modgrad_compute::neuron::{mix_seed, SimpleRng};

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

// ---- FEEL-4 (docs/design/feel4-routine-variety.md): training-only extra wordings ----
//
// The arrays above are never changed. An extra is addressed by an index past the end of
// the existing array (`4 + k`), so `Event::template` / `Event::clause` of an extra never collide
// with an existing index, and `HELD_OUT` (3) is still the only held-out index.

/// Highest variety level.
pub const MAX_VARIETY: usize = 1;

/// Extra event templates (indices 4..13), used by `Split::Train` at level 1 only. Each slot once,
/// varied slot orders, no other full stop, none a held-out wording; `FRAGMENT_EXTRA` marks those
/// without a finite verb (like the held-out template).
pub const TEMPLATES_EXTRA: [&str; 9] = [
    "{T} was where {P} ended up on day {D}, in the {S}.",
    "{P} at {T}, day {D}, {S}.",
    "Log entry: {P}, {T} (day {D}, {S}).",
    "{T}: {P}, {S}, day {D}.",
    "Day {D} found {P} at {T}, in the {S}.",
    "The {S} on day {D} found {P} at {T}.",
    "{P} turned up at {T} on day {D}, during the {S}.",
    "{S}, {P}, {T}: day {D}.",
    "At {T} on day {D}, the {S} saw {P}.",
];
/// Offsets into [`TEMPLATES_EXTRA`] of the templates that are fragments (no finite verb).
pub const FRAGMENT_EXTRA: [usize; 4] = [1, 2, 3, 7];
/// Extra positive outcome clauses (indices 4..11).
pub const POSITIVE_EXTRA: [&str; 7] = [
    " We were delighted with the result.", " Everyone left smiling and happy.", " The outcome was a wonderful success.",
    " What a pleasant surprise.", " Spirits were high afterwards.", " This felt like pure joy.", " The atmosphere was warm and cheerful.",
];
/// Extra negative outcome clauses (indices 4..11).
pub const NEGATIVE_EXTRA: [&str; 7] = [
    " We came away upset and annoyed.", " The group walked off grumbling and tense.", " The affair ended in bitter failure.",
    " What a sour letdown.", " Tempers flared and voices rose.", " This dragged on, tedious and draining.", " The air was cold and bitter.",
];

/// Indices a level-1 Train event may draw: 0..3 and the extras (the held-out index 3 is skipped).
pub const N_TEMPLATES_L1: usize = 12;
pub const N_CLAUSES_L1: usize = 10;

/// Template text by index (existing 0..4, then extras).
pub fn template_text(i: usize) -> &'static str { if i < TEMPLATES.len() { TEMPLATES[i] } else { TEMPLATES_EXTRA[i - TEMPLATES.len()] } }
/// Clause text by valence and index (existing 0..4, then extras).
pub fn clause_text(positive: bool, i: usize) -> &'static str {
    let (base, extra) = if positive { (&POSITIVE, &POSITIVE_EXTRA) } else { (&NEGATIVE, &NEGATIVE_EXTRA) };
    if i < base.len() { base[i] } else { extra[i - base.len()] }
}
/// True iff `text` contains any outcome clause, existing or extra, of either valence.
pub fn has_clause(text: &str) -> bool {
    POSITIVE.iter().chain(&NEGATIVE).chain(&POSITIVE_EXTRA).chain(&NEGATIVE_EXTRA).any(|c| text.contains(c))
}
/// Map a draw `j` in `0..n_levelN` to an index: 0,1,2 stay, the rest skip the held-out 3 (4, 5, ...).
fn skip_heldout(j: usize) -> usize { if j < HELD_OUT { j } else { j + 1 } }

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

/// One episode from its unit seed, at variety level 0.
pub fn episode(seed: u64, split: Split) -> Episode { episode_v(seed, split, 0) }

/// One episode at a variety level (0 or 1; `Split::Test` ignores it). Level 1 changes only the
/// template and clause indices (and so the text); every world draw is the level-0 draw.
pub fn episode_v(seed: u64, split: Split, level: usize) -> Episode {
    assert!(level <= MAX_VARIETY, "variety level {level} > {MAX_VARIETY}");
    let extras = level >= 1 && split == Split::Train;
    // Separate stream for the level-1 indices, so the world stream below is untouched.
    let mut vrng = SimpleRng::new(mix_seed(seed, 0xFEE1_4001));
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
            let (template, clause) = if extras {
                (skip_heldout(vrng.below(N_TEMPLATES_L1)), clause.map(|_| skip_heldout(vrng.below(N_CLAUSES_L1))))
            } else { (template, clause) };
            let mut text = template_text(template)
                .replace("{D}", &day.to_string()).replace("{S}", TIMES[tod]).replace("{P}", PEOPLE[person]).replace("{T}", PLACES[place]);
            if let (Some(pos), Some(c)) = (outcome, clause) { text.push_str(clause_text(pos, c)); }
            events.push(Event { text, person, place, day, tod, step, deviation, outcome, template, clause });
        }
    }
    Episode { seed, split, routines, events }
}

/// The unit seed of unit `i` under base `seed` (as `state_track::build_split`).
pub fn unit_seed(seed: u64, i: usize) -> u64 { Rng::keyed(seed, 200, i as u64).next_u64() }

/// `n` episodes (Train seed 1, Test seed 0 by convention).
pub fn build_split(n: usize, seed: u64, split: Split) -> Vec<Episode> { build_split_v(n, seed, split, 0) }

/// `n` episodes at a variety level (see [`episode_v`]).
pub fn build_split_v(n: usize, seed: u64, split: Split, level: usize) -> Vec<Episode> {
    (0..n).map(|i| episode_v(unit_seed(seed, i), split, level)).collect()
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

    // ---- FEEL-4 variety ----

    use std::collections::BTreeSet;

    /// Words of a wording, case-folded, edge punctuation stripped (braces kept), the dash dropped.
    fn words(t: &str) -> Vec<String> {
        t.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '{' && c != '}').to_lowercase()).filter(|w| !w.is_empty()).collect()
    }
    /// Runs of 3 consecutive words, twice: slots kept as tokens (strict), and slots removed.
    fn trigrams(t: &str) -> BTreeSet<Vec<String>> {
        let w = words(t);
        let nos: Vec<String> = w.iter().filter(|x| !x.starts_with('{')).cloned().collect();
        w.windows(3).chain(nos.windows(3)).map(|x| x.to_vec()).collect()
    }
    fn slot_order(t: &str) -> String {
        let mut v: Vec<(usize, char)> = ['D', 'S', 'P', 'T'].iter().map(|&c| (t.find(&format!("{{{c}}}")).unwrap(), c)).collect();
        v.sort();
        v.iter().map(|x| x.1).collect()
    }
    const STOP: [&str; 24] = ["a", "an", "the", "and", "it", "that", "this", "we", "was", "were", "what", "of", "in", "on", "to", "by", "with", "from", "as", "all", "off", "how", "is", "had"];
    const NEGATION: [&str; 12] = ["not", "no", "never", "n't", "nobody", "nothing", "none", "without", "hardly", "barely", "neither", "nor"];
    const POS_LEX: [&str; 20] = ["well", "great", "lovely", "better", "good", "delighted", "smiling", "happy", "wonderful", "success", "pleasant", "high", "joy", "warm", "cheerful", "fine", "nice", "glad", "pleased", "gone"];
    const NEG_LEX: [&str; 22] = ["badly", "miserable", "disaster", "wrong", "bad", "upset", "annoyed", "grumbling", "tense", "bitter", "failure", "sour", "letdown", "flared", "tedious", "draining", "awful", "mess", "cold", "sank", "angry", "dragged"];

    #[test]
    fn variety_level0_is_unchanged() {
        // FNV of every text, template, clause, deviation and place under the pre-FEEL-4 code.
        let h = |eps: Vec<Episode>| { let mut x: u64 = 0xcbf29ce484222325; for e in &eps { for ev in &e.events { for b in ev.text.bytes().chain([ev.template as u8, ev.clause.map_or(255, |c| c as u8), ev.deviation as u8, ev.place as u8]) { x = (x ^ b as u64).wrapping_mul(0x100000001b3); } } } x };
        assert_eq!(h(build_split(8, 1, Split::Train)), 0x32dec4a1d37eac3c);
        assert_eq!(h(build_split(8, 0, Split::Test)), 0xb93929a894c0260);
        assert_eq!(h(build_split_v(8, 1, Split::Train, 0)), 0x32dec4a1d37eac3c);
    }

    #[test]
    fn variety_test_ignores_level() {
        let (a, b) = (build_split(10, 0, Split::Test), build_split_v(10, 0, Split::Test, 1));
        for (x, y) in a.iter().zip(&b) { for (e, f) in x.events.iter().zip(&y.events) { assert_eq!((&e.text, e.template, e.clause), (&f.text, f.template, f.clause)); } }
    }

    #[test]
    fn variety_train_is_the_same_worlds() {
        let (a, b) = (build_split(12, 1, Split::Train), build_split_v(12, 1, Split::Train, 1));
        let mut differing = 0usize;
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.seed, y.seed);
            assert_eq!(x.routines, y.routines);
            assert_eq!(x.events.len(), y.events.len());
            for (e, f) in x.events.iter().zip(&y.events) {
                assert_eq!((e.person, e.step, e.place, e.deviation, e.outcome, e.day, e.tod), (f.person, f.step, f.place, f.deviation, f.outcome, f.day, f.tod));
                assert_eq!(e.clause.is_some(), f.clause.is_some());
                differing += (e.text != f.text) as usize;
            }
        }
        assert!(differing > 0);
    }

    #[test]
    fn variety_level1_draws_twelve_and_ten() {
        let eps = build_split_v(30, 1, Split::Train, 1);
        let evs: Vec<&Event> = eps.iter().flat_map(|e| &e.events).collect();
        let tpl: BTreeSet<usize> = evs.iter().map(|e| e.template).collect();
        assert_eq!(tpl, (0..13).filter(|&i| i != HELD_OUT).collect::<BTreeSet<_>>());
        assert_eq!(tpl.len(), N_TEMPLATES_L1);
        for pos in [true, false] {
            let c: BTreeSet<usize> = evs.iter().filter(|e| e.outcome == Some(pos)).map(|e| e.clause.unwrap()).collect();
            assert_eq!(c, (0..11).filter(|&i| i != HELD_OUT).collect::<BTreeSet<_>>());
            assert_eq!(c.len(), N_CLAUSES_L1);
        }
        for e in &evs {
            assert!(!e.heldout_template() && !e.heldout_clause());
            assert!(e.text.starts_with(&template_text(e.template).replace("{D}", &e.day.to_string()).replace("{S}", TIMES[e.tod]).replace("{P}", PEOPLE[e.person]).replace("{T}", PLACES[e.place])));
            if let (Some(p), Some(c)) = (e.outcome, e.clause) { assert!(e.text.ends_with(clause_text(p, c))); assert!(has_clause(&e.text)); }
            else { assert!(!has_clause(&e.text)); }
            assert!(!e.text.contains('—'));
            assert!(e.first_sentence().ends_with('.') && e.first_sentence().matches('.').count() == 1);
        }
        // Roughly uniform over the twelve (each index at least 5% of 6,480 x 30 events).
        for t in &tpl { assert!(evs.iter().filter(|e| e.template == *t).count() * 100 > 5 * evs.len(), "template {t} rare"); }
        // Held-out events stay held out: Test still has index 3 and no extra.
        let t = build_split_v(30, 0, Split::Test, 1);
        assert!(t.iter().flat_map(|e| &e.events).any(|e| e.heldout_template()));
        assert!(t.iter().flat_map(|e| &e.events).all(|e| e.template < 4 && e.clause.map_or(true, |c| c < 4)));
    }

    #[test]
    fn variety_template_rules() {
        let held = TEMPLATES[HELD_OUT];
        let hg = trigrams(held);
        let mut seen = BTreeSet::new();
        for t in TEMPLATES_EXTRA {
            for slot in ["{D}", "{S}", "{P}", "{T}"] { assert_eq!(t.matches(slot).count(), 1, "{t:?}: {slot}"); }
            assert_eq!(t.matches('.').count(), 1, "{t:?}: exactly one full stop");
            assert!(t.ends_with('.') && !t.contains('—'), "{t:?}");
            assert!(!t.to_lowercase().contains("of day"), "{t:?} shares a pair with the held-out");
            assert!(trigrams(t).intersection(&hg).next().is_none(), "{t:?} shares a 3-word run with held-out");
            assert!(!TEMPLATES.contains(&t) && seen.insert(t), "{t:?} duplicate");
            // The first sentence is the whole template, up to its one full stop.
            let ev = t.replace("{D}", "3").replace("{S}", "morning").replace("{P}", "Mira").replace("{T}", "the café");
            assert_eq!(ev.find('.'), Some(ev.len() - 1));
        }
        assert_eq!(TEMPLATES_EXTRA.len() + TEMPLATES.len(), N_TEMPLATES_L1 + 1);
        // Varied slot orders; none of the held-out's, which is S D P T.
        let orders: BTreeSet<String> = TEMPLATES_EXTRA.iter().map(|t| slot_order(t)).collect();
        assert!(orders.len() >= 5, "orders {orders:?}");
        assert!(orders.iter().filter(|o| !o.starts_with('D') && !o.starts_with('P')).count() >= 3);
        // At least three fragments: no finite verb, none of the verbs the other templates use.
        assert!(FRAGMENT_EXTRA.len() >= 3);
        let verbs = ["was", "went", "spent", "turned", "found", "saw", "ended", "spotted", "arrived", "visited", "is", "were"];
        for &k in &FRAGMENT_EXTRA { for w in words(TEMPLATES_EXTRA[k]) { assert!(!verbs.contains(&w.as_str()), "fragment {:?} has verb {w:?}", TEMPLATES_EXTRA[k]); } }
        // The non-fragments each contain a verb from the list.
        for (k, t) in TEMPLATES_EXTRA.iter().enumerate() { if !FRAGMENT_EXTRA.contains(&k) { assert!(words(t).iter().any(|w| verbs.contains(&w.as_str())), "{t:?}"); } }
        // Indices stay addressable and the held-out is untouched.
        assert_eq!(template_text(HELD_OUT), held);
        assert_eq!(template_text(4), TEMPLATES_EXTRA[0]);
        assert_eq!(template_text(12), TEMPLATES_EXTRA[8]);
        // Extras are not held out.
        let ev = Event { text: String::new(), person: 0, place: 0, day: 1, tod: 0, step: 0, deviation: false, outcome: Some(true), template: 4, clause: Some(4) };
        assert!(!ev.heldout_template() && !ev.heldout_clause());
    }

    #[test]
    fn variety_clause_rules() {
        let helds = [POSITIVE[HELD_OUT], NEGATIVE[HELD_OUT]];
        let hg: Vec<_> = helds.iter().map(|h| trigrams(h)).collect();
        let mut seen = BTreeSet::new();
        for (pos, extra) in [(true, &POSITIVE_EXTRA), (false, &NEGATIVE_EXTRA)] {
            let other: BTreeSet<String> = {
                let (b, x) = if pos { (&NEGATIVE, &NEGATIVE_EXTRA) } else { (&POSITIVE, &POSITIVE_EXTRA) };
                b.iter().chain(x.iter()).flat_map(|c| words(c)).filter(|w| !STOP.contains(&w.as_str())).collect()
            };
            let (own_lex, other_lex) = if pos { (&POS_LEX[..], &NEG_LEX[..]) } else { (&NEG_LEX[..], &POS_LEX[..]) };
            let _ = own_lex;
            assert_eq!(extra.len() + 4, N_CLAUSES_L1 + 1);
            for c in extra.iter() {
                assert!(c.starts_with(' ') && !c[1..].starts_with(' '), "{c:?}");
                assert!(c.ends_with('.') && c.matches('.').count() == 1, "{c:?}: one sentence");
                assert!(!c.contains('{'));
                let w = words(c);
                for n in NEGATION { assert!(!w.iter().any(|x| x == n), "{c:?} has a negation {n:?}"); }
                for g in &hg { assert!(trigrams(c).intersection(g).next().is_none(), "{c:?} shares a 3-word run with a held-out clause"); }
                for h in helds { assert_ne!(c.to_lowercase(), h.to_lowercase()); }
                assert!(!POSITIVE.contains(c) && !NEGATIVE.contains(c) && seen.insert(*c), "{c:?} duplicate");
                // No content word of the other valence's clauses, and none of its valence words.
                for x in &w { assert!(!other.contains(x), "{c:?} shares content word {x:?} with the other valence"); assert!(!other_lex.contains(&x.as_str()), "{c:?} has wrong-valence word {x:?}"); }
            }
        }
        // The valence lexicons are disjoint, and every existing clause agrees with its lexicon.
        for w in POS_LEX { assert!(!NEG_LEX.contains(&w)); }
        for c in POSITIVE.iter().chain(&POSITIVE_EXTRA) { assert!(words(c).iter().any(|x| POS_LEX.contains(&x.as_str())), "{c:?} has no positive word"); assert!(!words(c).iter().any(|x| NEG_LEX.contains(&x.as_str())), "{c:?}"); }
        for c in NEGATIVE.iter().chain(&NEGATIVE_EXTRA) { assert!(words(c).iter().any(|x| NEG_LEX.contains(&x.as_str())) || c.contains("went wrong") || c.contains("Everything"), "{c:?}"); assert!(!words(c).iter().any(|x| POS_LEX.contains(&x.as_str())), "{c:?}"); }
        assert_eq!(clause_text(true, 3), POSITIVE[3]);
        assert_eq!(clause_text(false, 10), NEGATIVE_EXTRA[6]);
    }

    #[test]
    fn variety_has_clause_covers_extras() {
        for c in POSITIVE.iter().chain(&NEGATIVE).chain(&POSITIVE_EXTRA).chain(&NEGATIVE_EXTRA) { assert!(has_clause(&format!("Mira was at home.{c}"))); }
        assert!(!has_clause("Mira was at home."));
        // At level 0 it agrees with the old check (existing arrays only) on every Train and Test event.
        let old = |t: &str| POSITIVE.iter().chain(NEGATIVE.iter()).any(|c| t.contains(c));
        for ep in build_split(10, 1, Split::Train).iter().chain(&build_split(10, 0, Split::Test)) { for e in &ep.events { assert_eq!(has_clause(&e.text), old(&e.text)); assert_eq!(has_clause(&e.text), e.outcome.is_some()); } }
    }
}


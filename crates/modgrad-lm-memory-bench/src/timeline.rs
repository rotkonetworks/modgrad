//! Who / when / where benchmark (E8, ctm-lm.md §12): a scripted run of
//! conversations over six simulated days at four places. People recur
//! across conversations; some change (a new cat, a move), some are referred
//! to by an alias ("my sister"), and two pairs share a name but are met at
//! different places. The day and place of each conversation are supplied by
//! the environment, not inferred from the text.
//!
//! Questions are multiple choice (gold first), scored by the model's own
//! log-probabilities, as in `bench`.

use modgrad_compute::neuron::SimpleRng;

use crate::bench::{synthetic_name, DISTRACTORS, NAMES, TRAIN_FILLER};

pub const DAYS: [&str; 6] = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
pub const PLACES: [&str; 4] = ["at the office", "at the gym", "at the café", "at home"];
const SESSIONS_PER_DAY: usize = 2;
const DISTRACTORS_PER_SESSION: usize = 2;

/// One thing the agent is told, with the environment's stamp.
#[derive(Debug, Clone)]
pub struct Turn {
    /// Conversation index (time order; `day = session / 2`).
    pub session: usize,
    pub day: usize,
    pub place: usize,
    pub text: String,
}

impl Turn {
    /// The turn with its stamp written into the text.
    pub fn stamped(&self) -> String { format!("On {}, {}: {}", DAYS[self.day], PLACES[self.place], self.text) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// The latest value of something that changed.
    Current,
    /// The value it had before the change.
    Previous,
    /// The day a change was heard.
    When,
    /// The place the original value was heard.
    Where,
    /// A fact told under an alias, asked by name.
    Alias,
    /// One of two same-name people, picked out by where they are met.
    Lure,
}

pub const KINDS: [Kind; 6] = [Kind::Current, Kind::Previous, Kind::When, Kind::Where, Kind::Alias, Kind::Lure];

#[derive(Debug, Clone)]
pub struct Question {
    pub kind: Kind,
    pub text: String,
    /// The correct answer first, then 3 distractors.
    pub candidates: Vec<String>,
    /// Indices into `Timeline::turns` that together answer it.
    pub evidence: Vec<usize>,
    /// The subset a memory that resolves updates and identities before the
    /// read would hand over: the latest value for Current, the earlier one
    /// for Previous, the matching person for Lure (ORACLE-1).
    pub resolved: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct Timeline { pub turns: Vec<Turn>, pub questions: Vec<Question> }

struct Relation {
    state: &'static str,
    update: &'static str,
    plain: &'static str,
    now: &'static str,
    before: &'static str,
    values: &'static [&'static str],
}

const RELATIONS: &[Relation] = &[
    Relation { state: "{P}'s cat is called {X}.", update: "{P} adopted a new cat called {X}.",
        plain: "What is {P}'s cat called?", now: "What is {P}'s cat called now?", before: "What was {P}'s cat called before the new one?",
        values: &["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"] },
    Relation { state: "{P} works as a {X}.", update: "{P} has started a new job as a {X}.",
        plain: "What does {P} do for a living?", now: "What does {P} do for a living now?", before: "What did {P} do for a living before?",
        values: &["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"] },
    Relation { state: "{P} lives in {X}.", update: "{P} has moved to {X}.",
        plain: "Which city does {P} live in?", now: "Which city does {P} live in now?", before: "Which city did {P} live in before moving?",
        values: &["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Relation { state: "{P} drives a {X}.", update: "{P} sold the old car and bought a {X}.",
        plain: "What make of car does {P} drive?", now: "What make of car does {P} drive now?", before: "What make of car did {P} drive before?",
        values: &["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"] },
    Relation { state: "{P} plays the {X}.", update: "{P} has switched to playing the {X}.",
        plain: "Which instrument does {P} play?", now: "Which instrument does {P} play now?", before: "Which instrument did {P} play before?",
        values: &["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
];

/// Facts that can't change, so two of them about one name mean two people.
struct Fixed { state: &'static str, plain: &'static str, values: &'static [&'static str] }

const FIXED: &[Fixed] = &[
    Fixed { state: "{P} was born in {X}.", plain: "Which city was {P} born in?",
        values: &["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Fixed { state: "{P} is allergic to {X}.", plain: "Which food is {P} allergic to?",
        values: &["peanuts", "shellfish", "strawberries", "sesame", "kiwi", "mustard", "celery", "eggs", "soy", "almonds"] },
];

const ALIASES: &[&str] = &["sister", "neighbour", "cousin", "landlord", "boss", "flatmate"];

// Training vocabulary: relations, roles, names and filler disjoint from the
// evaluation's (no relation, value word, role or filler sentence shared).
const TRAIN_RELATIONS: &[Relation] = &[
    Relation { state: "{P} rides a {X} bike.", update: "{P} bought a new {X} bike.",
        plain: "What colour is {P}'s bike?", now: "What colour is {P}'s bike now?", before: "What colour was {P}'s bike before?",
        values: &["red", "blue", "green", "yellow", "black", "white", "purple", "silver", "pink", "brown"] },
    Relation { state: "{P} studies {X}.", update: "{P} switched to studying {X}.",
        plain: "What does {P} study?", now: "What does {P} study now?", before: "What did {P} study before?",
        values: &["law", "physics", "history", "music", "biology", "economics", "painting", "geology", "medicine", "drama"] },
    Relation { state: "{P} supports the {X}.", update: "{P} now supports the {X}.",
        plain: "Which team does {P} support?", now: "Which team does {P} support now?", before: "Which team did {P} support before?",
        values: &["Hawks", "Tigers", "Wolves", "Bears", "Lions", "Eagles", "Sharks", "Falcons", "Rams", "Owls"] },
    Relation { state: "{P} is learning {X}.", update: "{P} has switched to learning {X}.",
        plain: "Which language is {P} learning?", now: "Which language is {P} learning now?", before: "Which language was {P} learning before?",
        values: &["Spanish", "Japanese", "Greek", "Polish", "Arabic", "Korean", "Dutch", "Turkish", "Swahili", "Hindi"] },
    Relation { state: "{P}'s favourite drink is {X}.", update: "{P} has a new favourite drink, {X}.",
        plain: "What is {P}'s favourite drink?", now: "What is {P}'s favourite drink now?", before: "What was {P}'s favourite drink before?",
        values: &["tea", "mocha", "cocoa", "lemonade", "cider", "milk", "kefir", "juice", "kombucha", "soda"] },
];

const TRAIN_FIXED: &[Fixed] = &[
    Fixed { state: "{P}'s mother is called {X}.", plain: "What is {P}'s mother called?",
        values: &["Anna", "Maria", "Elena", "Sofia", "Irene", "Clara", "Marta", "Lucia", "Agnes", "Olivia"] },
    Fixed { state: "{P} has {X} brothers.", plain: "How many brothers does {P} have?",
        values: &["two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven"] },
];

const TRAIN_ALIASES: &[&str] = &["uncle", "aunt", "coach", "teacher", "barber", "doctor"];

// Held-out vocabulary (2026-10-17): written before any further tuning,
// disjoint from the evaluation, training and E10 vocabularies (tested). E8
// is a dev set now; this set is run once per frozen memory version.
const HELDOUT_RELATIONS: &[Relation] = &[
    Relation { state: "{P}'s boat is named {X}.", update: "{P} renamed the boat {X}.",
        plain: "What is {P}'s boat named?", now: "What is {P}'s boat named now?", before: "What was {P}'s boat named before?",
        values: &["Albatross", "Seagull", "Pelican", "Heron", "Puffin", "Gannet", "Kestrel", "Osprey", "Plover", "Tern"] },
    Relation { state: "{P} grows {X} in the garden.", update: "{P} grows {X} in the garden instead.",
        plain: "What does {P} grow in the garden?", now: "What does {P} grow in the garden now?", before: "What did {P} grow in the garden before?",
        values: &["beans", "carrots", "radishes", "onions", "leeks", "cabbages", "lettuce", "potatoes", "turnips", "beets"] },
    Relation { state: "{P} is on the {X} shift.", update: "{P} changed to the {X} shift.",
        plain: "Which shift is {P} on?", now: "Which shift is {P} on now?", before: "Which shift was {P} on before?",
        values: &["dawn", "dusk", "overnight", "graveyard", "split", "swing", "relief", "rotating", "double", "afternoon"] },
    Relation { state: "{P}'s phone is a {X}.", update: "{P} replaced the phone with a {X}.",
        plain: "Which phone does {P} have?", now: "Which phone does {P} have now?", before: "Which phone did {P} have before?",
        values: &["Nokia", "Pixel", "Xperia", "Moto", "Galaxy", "Lumia", "OnePlus", "Fairphone", "Razr", "Blackberry"] },
    Relation { state: "{P} reads mostly {X}.", update: "{P} has gone over to reading {X}.",
        plain: "What does {P} mostly read?", now: "What does {P} mostly read now?", before: "What did {P} mostly read before?",
        values: &["poetry", "thrillers", "westerns", "comics", "biographies", "romances", "essays", "fantasy", "mysteries", "memoirs"] },
];

const HELDOUT_FIXED: &[Fixed] = &[
    Fixed { state: "{P}'s birthday is in {X}.", plain: "In which month is {P}'s birthday?",
        values: &["January", "February", "March", "April", "June", "July", "August", "September", "October", "November"] },
    Fixed { state: "{P} speaks with a {X} accent.", plain: "What accent does {P} have?",
        values: &["Scottish", "Welsh", "Irish", "Texan", "Cornish", "Bavarian", "Flemish", "Sicilian", "Breton", "Yorkshire"] },
];

const HELDOUT_ALIASES: &[&str] = &["niece", "nephew", "godmother", "mentor", "landlady", "stepbrother"];

const HELDOUT_NAMES: &[&str] = &[
    "Aurelio", "Brigid", "Cormac", "Dagny", "Edvin", "Flavia", "Gunnar", "Henrike", "Isolde", "Jarl", "Katarina", "Leopold",
    "Marit", "Nikolai", "Oda", "Percival", "Quinn", "Rune", "Solveig", "Torvald", "Una", "Vilma", "Waldo", "Xenia",
];

const HELDOUT_FILLER: &[&str] = &[
    "The gutters overflowed during the storm.", "A moth kept circling the porch bulb.", "The vending machine ate my coins.",
    "Someone painted a mural under the overpass.", "The pizzeria's oven broke down.", "Fog rolled in over the harbour.",
    "The crossword was too hard today.", "Our doorbell stopped working.", "The cinema showed an old silent film.",
    "Frost melted off the rooftops by noon.", "The parking meter only accepts cards.", "A busker played accordion outside.",
    "The swimming pool closed for repairs.", "Acorns piled up against the fence.",
];

/// Every string of the held-out vocabulary, by construction: relation and
/// fixed-fact templates (questions included), their values, alias roles,
/// names and filler. For gates that must refuse held-out content (WSP-1
/// probe); the generic words it shares with training are the caller's to
/// subtract.
pub fn heldout_vocabulary() -> Vec<String> {
    let mut v: Vec<&str> = Vec::new();
    for r in HELDOUT_RELATIONS { v.extend([r.state, r.update, r.plain, r.now, r.before]); v.extend(r.values); }
    for f in HELDOUT_FIXED { v.extend([f.state, f.plain]); v.extend(f.values); }
    v.extend(HELDOUT_ALIASES);
    v.extend(HELDOUT_NAMES);
    v.extend(HELDOUT_FILLER);
    v.into_iter().map(str::to_string).collect()
}

struct Vocab { relations:&'static [Relation], fixed: &'static [Fixed], aliases: &'static [&'static str], filler: &'static [&'static str] }

const N_CHANGED: usize = 6;
const N_ALIAS: usize = 4;
const N_LURE: usize = 2;

fn shuffle<T>(rng: &mut SimpleRng, v: &mut [T]) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

/// Gold first, then 3 others drawn from `pool` (never `exclude`).
fn choices(rng: &mut SimpleRng, gold: &str, must: &[&str], pool: &[&str]) -> Vec<String> {
    let mut out = vec![gold.to_string()];
    out.extend(must.iter().map(|s| s.to_string()));
    let mut rest: Vec<&str> = pool.iter().copied().filter(|v| !out.iter().any(|o| o == v)).collect();
    shuffle(rng, &mut rest);
    out.extend(rest.iter().take(4 - out.len()).map(|s| s.to_string()));
    out
}

/// A session on a strictly later day than `s`, if one exists.
fn later_session(rng: &mut SimpleRng, s: usize, n_sessions: usize) -> usize {
    let first = (s / SESSIONS_PER_DAY + 1) * SESSIONS_PER_DAY;
    first + rng.below(n_sessions - first)
}

/// World `w`: 12 people drawn from `NAMES`, 32 questions. Worlds are
/// independent runs (separate agents), so they may reuse names.
pub fn timeline(w: usize) -> Timeline {
    let rng = SimpleRng::new(0x7E11_0000 + w as u64);
    // Names are drawn after the place schedule, as in the original
    // generator: every E8 number was measured on these exact worlds.
    let mut names = |rng: &mut SimpleRng| {
        let mut n: Vec<String> = NAMES.iter().map(|s| s.to_string()).collect();
        shuffle(rng, &mut n);
        n
    };
    build(rng, &mut names, &Vocab { relations: RELATIONS, fixed: FIXED, aliases: ALIASES, filler: DISTRACTORS })
}

/// A training world: the same structure as [`timeline`] with none of its
/// relations, value words, roles, names or filler (synthetic names).
pub fn training_timeline(w: usize) -> Timeline {
    let mut rng = SimpleRng::new(0x7A1A_0000 + w as u64);
    let mut names: Vec<String> = Vec::new();
    while names.len() < N_CHANGED + N_ALIAS + N_LURE {
        let n = synthetic_name(&mut rng);
        if !names.contains(&n) { names.push(n); }
    }
    build(rng, &mut |_| names.clone(), &Vocab { relations: TRAIN_RELATIONS, fixed: TRAIN_FIXED, aliases: TRAIN_ALIASES, filler: TRAIN_FILLER })
}

/// A held-out world: E8's structure, none of its (or training's, or E10's)
/// vocabulary. Run once per frozen memory version.
pub fn heldout_timeline(w: usize) -> Timeline {
    let mut rng = SimpleRng::new(0x4E1D_0000 + w as u64);
    let mut names: Vec<String> = HELDOUT_NAMES.iter().map(|s| s.to_string()).collect();
    shuffle(&mut rng, &mut names);
    build(rng, &mut |_| names.clone(), &Vocab { relations: HELDOUT_RELATIONS, fixed: HELDOUT_FIXED, aliases: HELDOUT_ALIASES, filler: HELDOUT_FILLER })
}

/// `names` is called once, after the place schedule is drawn.
fn build(mut rng: SimpleRng, names: &mut dyn FnMut(&mut SimpleRng) -> Vec<String>, v: &Vocab) -> Timeline {
    let n_sessions = DAYS.len() * SESSIONS_PER_DAY;
    // Every place hosts the same number of conversations, and a day's two
    // conversations are at two different places.
    let places: Vec<usize> = loop {
        let mut p: Vec<usize> = (0..n_sessions).map(|i| i % PLACES.len()).collect();
        shuffle(&mut rng, &mut p);
        if p.chunks(SESSIONS_PER_DAY).all(|d| d.iter().enumerate().all(|(i, x)| !d[..i].contains(x))) { break p; }
    };
    let mut names = names(&mut rng).into_iter();

    // (session, text) events; questions refer to events by index until the
    // turns are laid out.
    let mut events: Vec<(usize, String)> = Vec::new();
    // (kind, question, candidates, evidence, resolved) with event indices.
    let mut pending: Vec<(Kind, String, Vec<String>, Vec<usize>, Vec<usize>)> = Vec::new();
    let push = |events: &mut Vec<(usize, String)>, s: usize, t: String| { events.push((s, t)); events.len() - 1 };

    for i in 0..N_CHANGED {
        let r = &v.relations[i % v.relations.len()];
        let p = &names.next().unwrap();
        let mut vals = r.values.to_vec();
        shuffle(&mut rng, &mut vals);
        let (old, new) = (vals[0], vals[1]);
        let a = rng.below(n_sessions / 2);
        let b = later_session(&mut rng, a, n_sessions);
        let ea = push(&mut events, a, r.state.replace("{P}", p).replace("{X}", old));
        let eb = push(&mut events, b, r.update.replace("{P}", p).replace("{X}", new));
        pending.push((Kind::Current, r.now.replace("{P}", p), choices(&mut rng, new, &[old], r.values), vec![ea, eb], vec![eb]));
        pending.push((Kind::Previous, r.before.replace("{P}", p), choices(&mut rng, old, &[new], r.values), vec![ea, eb], vec![ea]));
        let heard = r.update.replace("{P}", p).replace("{X}", new);
        let heard = heard.trim_end_matches('.');
        pending.push((Kind::When, format!("On which day did you hear that {heard}?"),
            choices(&mut rng, DAYS[b / SESSIONS_PER_DAY], &[], &DAYS), vec![eb], vec![eb]));
        let heard = r.state.replace("{P}", p).replace("{X}", old);
        let heard = heard.trim_end_matches('.');
        pending.push((Kind::Where, format!("Where were you when you heard that {heard}?"),
            choices(&mut rng, PLACES[places[a]], &[], &PLACES), vec![ea], vec![ea]));
    }

    let mut aliases = v.aliases.to_vec();
    shuffle(&mut rng, &mut aliases);
    for i in 0..N_ALIAS {
        let r = &v.relations[(i + 2) % v.relations.len()];
        let (p, rel) = (&names.next().unwrap(), aliases[i]);
        let x = r.values[rng.below(r.values.len())];
        let a = rng.below(n_sessions / 2);
        let b = later_session(&mut rng, a, n_sessions);
        let ea = push(&mut events, a, format!("My {rel}, {p}, came round for dinner."));
        let eb = push(&mut events, b, r.state.replace("{P}'s", &format!("My {rel}'s")).replace("{P}", &format!("My {rel}")).replace("{X}", x));
        pending.push((Kind::Alias, r.plain.replace("{P}", p), choices(&mut rng, x, &[], r.values), vec![ea, eb], vec![ea, eb]));
    }

    for i in 0..N_LURE {
        let r = &v.fixed[i % v.fixed.len()];
        let p = &names.next().unwrap();
        let mut vals = r.values.to_vec();
        shuffle(&mut rng, &mut vals);
        // Two people called `p`, each only ever met at their own place.
        let a = rng.below(n_sessions);
        let b = loop {
            let b = rng.below(n_sessions);
            if b / SESSIONS_PER_DAY != a / SESSIONS_PER_DAY && places[b] != places[a] { break b; }
        };
        let ea = push(&mut events, a, r.state.replace("{P}", p).replace("{X}", vals[0]));
        let eb = push(&mut events, b, r.state.replace("{P}", p).replace("{X}", vals[1]));
        // Ask about both, so answering with the more recent one scores 50%.
        for (s, e, x, other) in [(a, ea, vals[0], vals[1]), (b, eb, vals[1], vals[0])] {
            pending.push((Kind::Lure, format!("Think of the {p} you see {}. {}", PLACES[places[s]], r.plain.replace("{P}", p)),
                choices(&mut rng, x, &[other], r.values), vec![ea, eb], vec![e]));
        }
    }

    // Lay out the turns: each session gets its events plus distractors,
    // shuffled within the session.
    let mut d: Vec<&str> = v.filler.to_vec();
    shuffle(&mut rng, &mut d);
    let mut d = d.into_iter().cycle();
    let mut turns = Vec::new();
    let mut at = vec![0usize; events.len()];
    for s in 0..n_sessions {
        let mut items: Vec<(Option<usize>, String)> = events.iter().enumerate()
            .filter(|(_, e)| e.0 == s).map(|(i, e)| (Some(i), e.1.clone())).collect();
        for _ in 0..DISTRACTORS_PER_SESSION { items.push((None, d.next().unwrap().to_string())); }
        shuffle(&mut rng, &mut items);
        for (e, text) in items {
            if let Some(e) = e { at[e] = turns.len(); }
            turns.push(Turn { session: s, day: s / SESSIONS_PER_DAY, place: places[s], text });
        }
    }
    let turn = |ev: Vec<usize>| { let mut t: Vec<usize> = ev.into_iter().map(|e| at[e]).collect(); t.sort_unstable(); t };
    let questions = pending.into_iter().map(|(kind, text, candidates, ev, res)|
        Question { kind, text, candidates, evidence: turn(ev), resolved: turn(res) }).collect();
    Timeline { turns, questions }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timelines_are_well_formed() {
        for w in 0..8 {
            let t = timeline(w);
            for p in 0..PLACES.len() {
                assert_eq!(t.turns.iter().filter(|x| x.place == p).map(|x| x.session).collect::<std::collections::BTreeSet<_>>().len(),
                    DAYS.len() * SESSIONS_PER_DAY / PLACES.len(), "balanced places");
            }
            assert_eq!(t.questions.len(), N_CHANGED * 4 + N_ALIAS + N_LURE * 2);
            assert!(t.turns.windows(2).all(|p| p[0].session <= p[1].session), "turns are in time order");
            for q in &t.questions {
                assert_eq!(q.candidates.len(), 4, "{q:?}");
                let mut c = q.candidates.clone();
                c.sort();
                c.dedup();
                assert_eq!(c.len(), 4, "distinct candidates: {q:?}");
                assert!(!q.evidence.is_empty());
                assert!(q.resolved.iter().all(|r| q.evidence.contains(r)));
            }
            // Updates and alias uses are heard on a strictly later day.
            for q in t.questions.iter().filter(|q| matches!(q.kind, Kind::Current | Kind::Alias)) {
                assert!(t.turns[q.evidence[0]].day < t.turns[q.evidence[1]].day, "{q:?}");
            }
            // The gold day / place really is the evidence's stamp.
            for q in &t.questions {
                let e = &t.turns[*q.evidence.last().unwrap()];
                match q.kind {
                    Kind::When => assert_eq!(q.candidates[0], DAYS[e.day]),
                    Kind::Where => assert_eq!(q.candidates[0], PLACES[t.turns[q.evidence[0]].place]),
                    _ => {}
                }
            }
            // Same-name pairs are met at different places.
            for q in t.questions.iter().filter(|q| q.kind == Kind::Lure) {
                let (a, b) = (&t.turns[q.evidence[0]], &t.turns[q.evidence[1]]);
                assert_ne!(a.place, b.place);
            }
        }
    }

    #[test]
    fn training_worlds_share_nothing_with_evaluation() {
        let words = |t: &Timeline| -> std::collections::BTreeSet<String> {
            t.turns.iter().map(|x| x.text.as_str()).chain(t.questions.iter().flat_map(|q| q.candidates.iter().map(String::as_str)))
                .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>())
                .filter(|w| w.len() > 3).collect()
        };
        let eval: std::collections::BTreeSet<String> = (0..8).flat_map(|w| words(&timeline(w))).collect();
        // What may be shared: function and filler words, the generic verbs of
        // stating and updating a fact, and the environment's day/place labels.
        let allowed = ["arrived", "corner", "door", "left", "more", "over", "someone", "bought", "called", "moved", "switched", "came", "round", "dinner", "with", "have", "does", "what", "which", "that", "from", "before", "now", "this", "were", "they", "there", "their", "your", "been", "about", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "office", "home", "café", "again"];
        for w in 0..20 {
            let t = training_timeline(w);
            assert_eq!(t.questions.len(), N_CHANGED * 4 + N_ALIAS + N_LURE * 2);
            let shared: Vec<String> = words(&t).intersection(&eval).filter(|x| !allowed.contains(&x.as_str())).cloned().collect();
            assert!(shared.is_empty(), "training world {w} shares {shared:?}");
        }
    }

    /// E8's dev worlds are pinned: the numbers in ctm-lm.md §12 were
    /// measured on exactly these (a refactor once reordered the draws).
    #[test]
    fn e8_world_0_is_pinned() {
        let t = timeline(0);
        assert_eq!(t.turns[39].text, "Ines has started a new job as a baker.");
        assert_eq!((DAYS[t.turns[39].day], PLACES[t.turns[39].place]), ("Saturday", "at the office"));
        let lure = t.questions.iter().find(|q| q.kind == Kind::Lure).unwrap();
        assert_eq!(lure.text, "Think of the Dario you see at the gym. Which city was Dario born in?");
        assert_eq!(lure.candidates, ["Porto", "Quito", "Bishkek", "Lisbon"]);
    }

    #[test]
    fn heldout_worlds_share_nothing() {
        let words = |t: &Timeline| -> std::collections::BTreeSet<String> {
            t.turns.iter().map(|x| x.text.as_str()).chain(t.questions.iter().flat_map(|q| q.candidates.iter().map(String::as_str)))
                .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>())
                .filter(|w| w.len() > 3).collect()
        };
        let mut others: std::collections::BTreeSet<String> = (0..8).flat_map(|w| words(&timeline(w))).collect();
        others.extend((0..160).flat_map(|w| words(&training_timeline(w))));
        others.extend((0..8).flat_map(|w| { let c = crate::contextual::contextual(w); c.turns.into_iter().map(|t| t.text).collect::<Vec<_>>() })
            .flat_map(|s| s.split(|c: char| !c.is_alphanumeric()).map(str::to_lowercase).collect::<Vec<_>>()));
        let allowed = ["came", "round", "dinner", "with", "have", "does", "what", "which", "that", "from", "before", "this", "were", "they", "there", "their",
            "your", "been", "about", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "office", "home", "café", "again", "someone",
            "over", "during", "under", "today", "only", "stopped", "outside", "against", "closed", "played", "instead", "changed", "named", "garden", "harbour", "down", "kept"];
        let mut bad = std::collections::BTreeSet::new();
        for w in 0..8 {
            let t = heldout_timeline(w);
            assert_eq!(t.questions.len(), N_CHANGED * 4 + N_ALIAS + N_LURE * 2);
            bad.extend(words(&t).intersection(&others).filter(|x| !allowed.contains(&x.as_str())).cloned());
        }
        assert!(bad.is_empty(), "held-out set shares {bad:?}");
    }

    #[test]
    fn people_are_distinct_within_a_world() {
        for w in 0..8 {
            let t = timeline(w);
            // Each name is either one person or a same-name pair (two turns
            // at two places, never an update).
            for n in NAMES {
                let about: Vec<&Turn> = t.turns.iter().filter(|x| x.text.split(|c: char| !c.is_alphabetic()).any(|s| s == *n)).collect();
                assert!(about.len() <= 2, "{n}: {about:?}");
            }
        }
    }
}

//! Carried state outside chess (docs/design/state-tracking.md): seeded
//! simulators of three worlds whose state changes event by event, rendered as
//! text in chunks, with questions whose answers are the exact final state.
//!
//! * INVENTORY: items moving between containers (or thrown away).
//! * FILES: shell commands over a small directory tree.
//! * PEOPLE: who is where, who manages whom.
//!
//! Every episode is chunk 0 (the opening state) then chunks of 10 events. A
//! question's age is the number of chunks since the asked entity last
//! changed ([`Age`]); entities never changed after the opening are
//! [`Age::Untouched`]. Every question carries the indices of candidates that
//! were *earlier* values of the asked thing (`stale`), for the stale-value
//! rate. Templates: 4 per event type (RW-3c: plus training-only extras at a variety level); [`Split::Train`] renders with the first
//! 3, [`Split::Test`] with all 4 (the 4th only ever in test).

use modgrad_compute::neuron::{mix_seed, SimpleRng};

pub const EVENTS_PER_CHUNK: usize = 10;
pub const QUESTIONS_PER_EPISODE: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain { Inventory, Files, People }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split { Train, Test }

/// Chunks since the asked entity last changed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Age { Untouched, Chunks(usize) }

impl Age {
    /// Bin label: "untouched", "0", "1", "2", "3+".
    pub fn bin(self) -> &'static str {
        match self { Age::Untouched => "untouched", Age::Chunks(0) => "0", Age::Chunks(1) => "1", Age::Chunks(2) => "2", Age::Chunks(_) => "3+" }
    }
}

#[derive(Debug, Clone)]
pub struct Question {
    pub kind: &'static str,
    pub text: String,
    /// Answer options; `candidates[gold]` is right.
    pub candidates: Vec<String>,
    pub gold: usize,
    pub age: Age,
    /// Candidates that were earlier values of the asked thing.
    pub stale: Vec<usize>,
    /// How many times the asked entity changed after the opening.
    pub changes: usize,
    /// Flat event index (over chunks 1..) of the latest event that changed
    /// the asked key, for questions one event answers; `None` otherwise.
    pub last_event: Option<usize>,
    /// Flat indices of every event that set the asked key to its current
    /// value (`last_event` among them), for the same questions.
    pub value_events: Vec<usize>,
}

impl Question {
    fn answered_by(mut self, (last, same): (Option<usize>, Vec<usize>)) -> Self { self.last_event = last; self.value_events = same; self }
}

#[derive(Debug, Clone)]
pub struct Episode {
    pub domain: Domain,
    /// Chunk 0 is the opening state; then chunks of [`EVENTS_PER_CHUNK`] event lines.
    pub chunks: Vec<Vec<String>>,
    /// The true final state, compactly (the ORACLE-STATE condition and NOTES-ORACLE).
    pub state: String,
    pub questions: Vec<Question>,
    /// The simulator's change log, flat: (event index over chunks 1.., key) for
    /// every key an event changed, in event order. Keys are the ones questions
    /// ask about: an item or container (INVENTORY), `"{person}@"` (place) and
    /// `"{person}^"` (manager) for PEOPLE, a file or folder (FILES).
    pub changes: Vec<(usize, String)>,
    /// The value each change set, aligned index-for-index with `changes`
    /// (INVENTORY item: the container or "nowhere (thrown away)"; PEOPLE: the
    /// place or the manager's name; container/folder keys: "").
    pub change_values: Vec<String>,
}

fn pick<'a, T>(rng: &mut SimpleRng, v: &'a [T]) -> &'a T { &v[rng.below(v.len())] }

fn template(rng: &mut SimpleRng, split: Split, ts: &[&'static str; 4]) -> &'static str {
    ts[rng.below(match split { Split::Train => 3, Split::Test => 4 })]
}

// ---- RW-3c (docs/design/rw3c-write-variety.md): training-only extra wordings ----
//
// The `T_*` arrays are never changed. At variety level 1, `Split::Train` renders each PEOPLE and
// INVENTORY event from the 3 training templates plus 9 extras (uniform over the 12; 4x the level-0
// wordings); `Split::Test` ignores the level and the held-out template (index 3) is never drawn.
// The world RNG draws exactly as at level 0 (the level-0 template draw is still made and
// discarded); the level-1 indices come from a separate stream seeded from the unit seed.

/// Highest variety level (2: VAR-2, Train INVENTORY move / discard only, needs [`Wordings`]).
pub const MAX_VARIETY: usize = 2;
/// Training wordings per event type at level 1: 3 existing + 9 extras.
pub const N_TEMPLATES_L1: usize = 12;

/// INVENTORY move (slots `{A} {I} {F} {T}`), extras for level 1. Only the item is a named entity.
pub const X_MOVE: [&str; 9] = [
    "{T} now holds the {I}, which {A} carried over from {F}.",
    "From {F} to {T} went the {I}, carried by {A}.",
    "{A} shifted the {I} out of {F} and into {T}.",
    "The {I} was taken from {F} by {A} and left in {T}.",
    "Taking the {I} from {F}, {A} set it down in {T}.",
    "{A} transferred the {I}, so {F} lost it and {T} gained it.",
    "In {T} you will now find the {I}; {A} brought it there from {F}.",
    "{A} carried the {I} across from {F} to {T}.",
    "The {I} left {F} for {T}, moved by {A}.",
];
/// INVENTORY discard (`{A} {I}`).
pub const X_GONE: [&str; 9] = [
    "{A} binned the {I}; it is gone.",
    "The {I} ended up in the trash, thanks to {A}.",
    "Out went the {I}, tossed by {A}.",
    "{A} disposed of the {I} for good.",
    "{A} chucked the {I} in the garbage.",
    "The {I} is out of sight for good, since {A} threw it out.",
    "The {I} has been trashed by {A}.",
    "{A} decided the {I} had to go, and dumped it.",
    "Gone for good: the {I}, which {A} tossed out.",
];
/// PEOPLE move (`{P} {F} {T}`).
pub const X_GO: [&str; 9] = [
    "{T} is where {P} went after leaving {F}.",
    "{P} walked out of {F} and arrived at {T}.",
    "Leaving {F} behind, {P} made their way to {T}.",
    "{P} has moved from {F} to {T}.",
    "{P} set off from {F} and ended up at {T}.",
    "{P} swapped {F} for {T}.",
    "{T} now has {P}, who came over from {F}.",
    "Out of {F} and over to {T} went {P}.",
    "{P} travelled from {F} to {T} and stayed there.",
];
/// PEOPLE join (`{P} {Q} {T}`): P's place changes, Q's does not. Q is named first in `X_JOIN_Q_FIRST`.
pub const X_JOIN: [&str; 9] = [
    "{Q} was waiting at {T} when {P} turned up.",
    "{P} caught up with {Q} at {T}.",
    "At {T}, {P} met {Q}.",
    "{Q} stayed at {T} while {P} came over to join them.",
    "{P} made a trip to {T} to be with {Q}.",
    "With {Q} at {T}, {P} came by to see them.",
    "Over at {T}, {Q} had company: {P} arrived to sit with them.",
    "{P} dropped in on {Q} at {T}.",
    "{P} headed to {T}, where {Q} was.",
];
/// PEOPLE manager change (`{P} {Q}`): P's manager becomes Q.
pub const X_MGR: [&str; 9] = [
    "{Q} has taken over managing {P}.",
    "{P} now answers to {Q}.",
    "From now on {Q} will be the one {P} reports to.",
    "{P} has a new boss: {Q}.",
    "{Q} will supervise {P} from this point on.",
    "{P} was reassigned to {Q}'s team.",
    "Management of {P} passed to {Q}.",
    "As of now, {Q} is the person {P} reports to.",
    "{P} has switched bosses and now works under {Q}.",
];

/// Every PEOPLE / INVENTORY event type: (name, the 4 existing templates, extras, slots it fills).
pub fn event_types() -> [(&'static str, &'static [&'static str; 4], &'static [&'static str; 9], &'static [&'static str]); 5] {
    [("INVENTORY move", &T_MOVE, &X_MOVE, &["{A}", "{I}", "{F}", "{T}"]),
     ("INVENTORY discard", &T_GONE, &X_GONE, &["{A}", "{I}"]),
     ("PEOPLE move", &T_GO, &X_GO, &["{P}", "{F}", "{T}"]),
     ("PEOPLE join", &T_JOIN, &X_JOIN, &["{P}", "{Q}", "{T}"]),
     ("PEOPLE manager", &T_MGR, &X_MGR, &["{P}", "{Q}"])]
}

/// The template of one event: the world draw is always made (as [`template`]); at level 1 on Train
/// it is replaced by a draw from `vrng` over the 3 training templates and the 9 extras. With `gens`
/// (level 2, INVENTORY) the draw is uniform over those 12 plus the generated wordings.
fn template_v<'a>(rng: &mut SimpleRng, vrng: &mut Option<SimpleRng>, split: Split, ts: &[&'static str; 4], xs: &[&'static str; 9], gens: Option<&'a [String]>) -> &'a str {
    let t = template(rng, split, ts);
    match vrng {
        Some(v) if split == Split::Train => {
            let j = v.below(N_TEMPLATES_L1 + gens.map_or(0, |g| g.len()));
            if j < 3 { ts[j] } else if j < N_TEMPLATES_L1 { xs[j - 3] } else { gens.unwrap()[j - N_TEMPLATES_L1].as_str() }
        }
        _ => t,
    }
}

/// The level-1 stream, or `None` (level 0, or Test).
fn variety_rng(seed: u64, split: Split, level: usize) -> Option<SimpleRng> {
    assert!(level <= MAX_VARIETY, "variety level {level} > {MAX_VARIETY}");
    (level >= 1 && split == Split::Train).then(|| SimpleRng::new(mix_seed(seed, 0x2C3C_0001)))
}

/// The level-2 INVENTORY stream (VAR-2): a separate stream from the unit seed, distinct constant.
fn variety_rng_v2(seed: u64) -> SimpleRng { SimpleRng::new(mix_seed(seed, 0x2C3C_0002)) }

// ---- VAR-2 (docs/design/var2-generated-wordings.md): generated Train wordings, level 2 ----
//
// Level 2 (Train only; INVENTORY move and discard only) renders each INVENTORY event from the 12 level-1
// wordings plus the sealed generated ones, uniform, from [`variety_rng_v2`]. World draws are unchanged;
// PEOPLE (and FILES) render exactly as at level 1. The wordings are supplied by the caller (the lib
// reads no file); [`Wordings::validate`] re-checks the deterministic vetoes of the build.

/// Generated INVENTORY wordings: `mv` (slots `{A} {I} {F} {T}`) and `discard` (`{A} {I}`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Wordings { pub mv: Vec<String>, pub discard: Vec<String> }

/// True if an event line is in a held-out (index 3) form: `Log: ...` (INVENTORY), `{P}: {F} -> {T}.`,
/// `{P} -> {T} (with {Q}).` (PEOPLE move / join) or `Org change: ...` (manager). Train never renders these.
pub fn is_heldout_form(line: &str) -> bool { line.contains("->") || line.starts_with("Log:") || line.starts_with("Org change:") }

/// Lower-cased ASCII-alphanumeric words of a wording with its `{X}` slots removed.
pub fn wording_words(t: &str) -> Vec<String> {
    let mut plain = String::new();
    let mut in_slot = false;
    for c in t.chars() {
        match c { '{' => { in_slot = true; plain.push(' '); } '}' => { in_slot = false; plain.push(' '); } _ if in_slot => {} _ => plain.push(c.to_ascii_lowercase()) }
    }
    plain.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_string()).collect()
}

fn wording_trigrams(t: &str) -> std::collections::BTreeSet<Vec<String>> { wording_words(t).windows(3).map(|w| w.to_vec()).collect() }

/// Whitespace-collapsed lower case (the duplicate key).
pub fn wording_key(t: &str) -> String { t.split_whitespace().collect::<Vec<_>>().join(" ").to_lowercase() }

impl Wordings {
    /// The deterministic vetoes of `benchmarks/var2/build_wordings.py`: each required slot exactly once and
    /// no other `{`; 20..=160 characters after filling (Sam / widget / the tin / the crate); no shared word
    /// trigram (lower-cased, slots removed) with a Test template of the same event type; no duplicates
    /// (whitespace and case normalised); no `->`; no line starting `Log:`.
    pub fn validate(&self) -> Result<(), String> {
        for (name, list, test, slots) in [("move", &self.mv, &T_MOVE, &["{A}", "{I}", "{F}", "{T}"][..]), ("discard", &self.discard, &T_GONE, &["{A}", "{I}"][..])] {
            let held: std::collections::BTreeSet<Vec<String>> = test.iter().flat_map(|t| wording_trigrams(t)).collect();
            let mut seen = std::collections::BTreeSet::new();
            for t in list.iter() {
                for sl in slots { if t.matches(sl).count() != 1 { return Err(format!("{name}: {t:?} must fill {sl} exactly once")); } }
                if t.matches('{').count() != slots.len() || t.matches('}').count() != slots.len() { return Err(format!("{name}: {t:?} has a foreign slot")); }
                let filled = fill(t, &[("{A}", "Sam"), ("{I}", "widget"), ("{F}", "the tin"), ("{T}", "the crate")]);
                let n = filled.chars().count();
                if !(20..=160).contains(&n) { return Err(format!("{name}: {t:?} is {n} characters after filling")); }
                if wording_trigrams(t).intersection(&held).next().is_some() { return Err(format!("{name}: {t:?} shares a 3-word run with a Test template")); }
                if t.contains("->") { return Err(format!("{name}: {t:?} contains ->")); }
                if t.trim_start().to_lowercase().starts_with("log:") { return Err(format!("{name}: {t:?} starts with Log:")); }
                if !seen.insert(wording_key(t)) { return Err(format!("{name}: {t:?} is a duplicate")); }
            }
        }
        Ok(())
    }
}

fn fill(t: &str, kv: &[(&str, &str)]) -> String {
    let mut s = t.to_string();
    for (k, v) in kv { s = s.replace(k, v); }
    s
}

// ---- CO-1 (docs/design/co1-coreference.md): reference lines, behind an option (default off) ----
//
// With `refs = Some(p)` an event line whose entity (PEOPLE: the person; INVENTORY: the item) equals the entity of the
// immediately preceding event line of the unit is rendered, with probability `p`, from a reference template instead of the
// entity-naming one: a per-unit pronoun for a person (she / he / they) or "the same person"; "it" or "that one" for an item.
// Every world draw is unchanged (the template draw is still made and discarded); the reference decisions come from a
// separate stream seeded from the unit seed. The change log is unchanged. Reference templates start with a connective, so
// the reference expression `{R}` (subject) / `{O}` (object) is always mid-sentence and lower case; they are in the past
// tense and never use a possessive, so "they" / "the same person" agree. Train draws from 6 per event type, Test from 2
// different ones; none contains `->`, so none is a held-out *form* ([`is_heldout_form`]).

/// Reference templates per event type (order of [`event_types`]), Train. Slots as the type's, plus `{R}` / `{O}`.
pub const R_TRAIN: [[&str; 6]; 5] = [
    // INVENTORY move ({R} {A} {F} {T})
    ["Then {R} was moved to {T}.", "Later {R} was taken out of {F} and put in {T}.", "After that, {A} carried {R} over to {T}.",
     "Next, {R} went from {F} to {T}, carried by {A}.", "Soon after, {R} ended up in {T}.", "Afterwards {A} shifted {R} into {T}."],
    // INVENTORY discard ({R} {A})
    ["Then {R} was thrown away.", "Later {A} threw {R} out.", "After that, {R} was binned.",
     "Next, {A} dumped {R}.", "Soon after, {R} was gone for good.", "Afterwards {A} tossed {R} in the trash."],
    // PEOPLE move ({R} {F} {T})
    ["Then {R} moved to {T}.", "Later {R} left {F} and went to {T}.", "After that, {R} headed over to {T}.",
     "Next, {R} walked from {F} to {T}.", "Soon after, {R} was at {T}, having left {F}.", "Afterwards {R} travelled on to {T}."],
    // PEOPLE join ({R} {Q} {T})
    ["Then {R} went to meet {Q} at {T}.", "Later {R} dropped by {T} to see {Q}.", "After that, {R} caught up with {Q} at {T}.",
     "Next, {R} came along to {T}, where {Q} was.", "Soon after, {R} turned up at {T} beside {Q}.", "Afterwards {R} headed to {T} to be with {Q}."],
    // PEOPLE manager ({O} {R} {Q}): the person's manager becomes Q
    ["Then {Q} became the manager of {O}.", "Later {R} started reporting to {Q}.", "After that, {Q} took charge of {O}.",
     "Next, {R} moved under {Q}.", "Soon after, {Q} began supervising {O}.", "Afterwards {R} got {Q} as a new manager."],
];
/// Reference templates per event type, Test (2 each, wording distinct from [`R_TRAIN`]).
pub const R_TEST: [[&str; 2]; 5] = [
    ["Meanwhile {R} had been relocated to {T}.", "In the end {A} placed {R} in {T}, away from {F}."],
    ["Meanwhile {R} had been discarded.", "In the end {A} disposed of {R}."],
    ["Meanwhile {R} had relocated to {T}.", "In the end {R} settled at {T}."],
    ["Meanwhile {R} had gone across to {T} and sat with {Q}.", "In the end {R} arrived at {T} and found {Q} there."],
    ["Meanwhile {Q} had taken {O} onto their team.", "In the end {R} found a new boss in {Q}."],
];

/// One event line rendered as a reference: the entity it changes (index in [`slot_entities`]), the expression used and
/// whether it is a pronoun (she / he / they / it) or a description ("the same person" / "that one").
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefLine { pub entity: usize, pub expr: String, pub pronoun: bool }

/// The reference stream of one unit.
struct RefGen { rng: SimpleRng, prob: f32, split: Split, pron: Vec<usize>, prev: Option<usize>, lines: Vec<Option<RefLine>> }

struct RefDraw { tpl: &'static str, subj: String, obj: String }

const PRONOUNS: [(&str, &str); 3] = [("she", "her"), ("he", "him"), ("they", "them")];

impl RefGen {
    fn new(seed: u64, split: Split, prob: f32) -> Self {
        let mut rng = SimpleRng::new(mix_seed(seed, 0x2C3C_0003));
        let pron = (0..PEOPLE.len()).map(|_| rng.below(PRONOUNS.len())).collect();
        RefGen { rng, prob, split, pron, prev: None, lines: Vec::new() }
    }
    /// Called once per pushed event line with its entity and event type; records the line and returns the draw if it is a reference.
    fn decide(&mut self, domain: Domain, ent: usize, ty: usize) -> Option<RefDraw> {
        let hit = self.prev == Some(ent);
        self.prev = Some(ent);
        let (coin, ti, form) = if hit {
            (self.rng.next_f32(), self.rng.below(match self.split { Split::Train => 6, Split::Test => 2 }), self.rng.below(4))
        } else { (1.0, 0, 0) };
        if !(hit && coin < self.prob) { self.lines.push(None); return None; }
        let tpl = match self.split { Split::Train => R_TRAIN[ty][ti], Split::Test => R_TEST[ty][ti] };
        let (subj, obj, pronoun) = match (domain, form == 0) {
            (Domain::People, true) => ("the same person".to_string(), "the same person".to_string(), false),
            (Domain::People, false) => (PRONOUNS[self.pron[ent]].0.to_string(), PRONOUNS[self.pron[ent]].1.to_string(), true),
            (_, true) => ("that one".to_string(), "that one".to_string(), false),
            (_, false) => ("it".to_string(), "it".to_string(), true),
        };
        self.lines.push(Some(RefLine { entity: ent, expr: subj.clone(), pronoun }));
        Some(RefDraw { tpl, subj, obj })
    }
}

/// An event line: the reference rendering if the line is a reference, else `tpl` filled.
fn render_event(rg: &mut Option<RefGen>, domain: Domain, ent: usize, ty: usize, tpl: &str, kv: &[(&str, &str)]) -> String {
    match rg.as_mut().and_then(|g| g.decide(domain, ent, ty)) {
        Some(d) => fill(&d.tpl.replace("{R}", &d.subj).replace("{O}", &d.obj), kv),
        None => fill(tpl, kv),
    }
}

/// The last chunk in which each of `n` entities may change, uniform over
/// 0..=`n_chunks` (0: never, so untouched), so ages spread over the bins
/// instead of piling up at 0 (state-tracking.md, open item 3). `keep` of them,
/// chosen at random, stay active to the end so late chunks still have events.
fn active_until(rng: &mut SimpleRng, n: usize, n_chunks: usize, keep: usize) -> Vec<usize> {
    let mut v: Vec<usize> = (0..n).map(|_| rng.below(n_chunks + 1)).collect();
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() { let j = rng.below(i + 1); order.swap(i, j); }
    for &i in &order[..keep.min(n)] { v[i] = n_chunks; }
    v
}

/// Change log: per entity, the chunk of each change and the value it took.
#[derive(Default, Clone)]
struct Log {
    /// Per entity: (chunk, flat event index, value) of each change.
    changes: std::collections::BTreeMap<String, Vec<(usize, usize, String)>>,
    /// Event lines pushed so far (the next line's flat index).
    lines: usize,
}

impl Log {
    fn record(&mut self, entity: &str, chunk: usize, value: &str) {
        let line = self.lines.checked_sub(1).expect("a change is recorded after its event line");
        self.changes.entry(entity.to_string()).or_default().push((chunk, line, value.to_string()));
    }
    fn age(&self, entity: &str, last_chunk: usize) -> Age {
        match self.changes.get(entity).and_then(|v| v.last()) { Some((c, _, _)) => Age::Chunks(last_chunk - c), None => Age::Untouched }
    }
    /// Flat event index of the entity's latest change, and of every change
    /// that set it to `value` (its current one).
    fn last(&self, entity: &str, value: &str) -> (Option<usize>, Vec<usize>) {
        let v = self.changes.get(entity);
        (v.and_then(|v| v.last()).map(|(_, l, _)| *l), v.map_or(Vec::new(), |v| v.iter().filter(|(_, _, x)| x == value).map(|(_, l, _)| *l).collect()))
    }
    /// Every recorded change as (flat event index, key, value), in event order.
    fn flat3(&self) -> Vec<(usize, String, String)> {
        let mut v: Vec<(usize, String, String)> = self.changes.iter().flat_map(|(k, c)| c.iter().map(move |(_, l, x)| (*l, k.clone(), x.clone()))).collect();
        v.sort();
        v
    }
    /// Every recorded change as (flat event index, key), in event order.
    fn flat(&self) -> Vec<(usize, String)> { self.flat3().into_iter().map(|(l, k, _)| (l, k)).collect() }
    /// The values of [`Log::flat`], aligned with it.
    fn flat_values(&self) -> Vec<String> { self.flat3().into_iter().map(|(_, _, x)| x).collect() }
    fn count(&self, entity: &str) -> usize { self.changes.get(entity).map_or(0, |v| v.len()) }
    /// Values the entity held before its current one (opening value included).
    fn earlier(&self, entity: &str, opening: &str) -> Vec<String> {
        let mut out = vec![opening.to_string()];
        if let Some(v) = self.changes.get(entity) { for (_, _, x) in &v[..v.len().saturating_sub(1)] { out.push(x.clone()); } }
        out
    }
}

fn mcq(kind: &'static str, text: String, mut options: Vec<String>, gold_value: &str, earlier: &[String], age: Age, changes: usize, rng: &mut SimpleRng) -> Question {
    options.sort();
    options.dedup();
    // Deterministic shuffle so the gold isn't always first.
    for i in (1..options.len()).rev() { let j = rng.below(i + 1); options.swap(i, j); }
    let gold = options.iter().position(|o| o == gold_value).expect("gold among options");
    let stale = options.iter().enumerate().filter(|(i, o)| *i != gold && earlier.contains(o)).map(|(i, _)| i).collect();
    Question { kind, text, candidates: options, gold, age, stale, changes, last_event: None, value_events: Vec::new() }
}

fn yes_no(kind: &'static str, text: String, yes: bool, age: Age, changes: usize, stale_is_wrong_answer: bool) -> Question {
    let candidates = vec!["yes".to_string(), "no".to_string()];
    let gold = if yes { 0 } else { 1 };
    Question { kind, text, candidates, gold, age, stale: if stale_is_wrong_answer { vec![1 - gold] } else { vec![] }, changes, last_event: None, value_events: Vec::new() }
}

/// Keep [`QUESTIONS_PER_EPISODE`] questions, round-robin over age bins (so
/// bins fill evenly), preferring entities that changed ≥ 2 times for half of
/// them (the lures).
fn stratify(mut all: Vec<Question>, rng: &mut SimpleRng) -> Vec<Question> {
    for i in (1..all.len()).rev() { let j = rng.below(i + 1); all.swap(i, j); }
    let bins = ["untouched", "0", "1", "2", "3+"];
    let mut out: Vec<Question> = Vec::new();
    let mut want_lure = true;
    while out.len() < QUESTIONS_PER_EPISODE && !all.is_empty() {
        let before = out.len();
        for b in bins {
            if out.len() >= QUESTIONS_PER_EPISODE { break; }
            let pos = all.iter().position(|q| q.age.bin() == b && (!want_lure || q.changes >= 2))
                .or_else(|| all.iter().position(|q| q.age.bin() == b));
            if let Some(p) = pos { out.push(all.swap_remove(p)); want_lure = !want_lure; }
        }
        if out.len() == before { out.push(all.swap_remove(0)); }
    }
    out
}

// ─── INVENTORY ──────────────────────────────────────────────

const ITEMS: [&str; 12] = ["lamp", "key", "cup", "book", "scarf", "phone", "torch", "map", "ring", "pen", "watch", "kettle"];
const CONTAINERS: [&str; 6] = ["the red box", "the shelf", "the drawer", "the blue bag", "the cupboard", "the basket"];
const GONE: &str = "nowhere (thrown away)";
const ACTORS: [&str; 4] = ["Ana", "Ben", "Chen", "Dora"];
const T_MOVE: [&str; 4] = ["{A} moves the {I} from {F} to {T}.", "{A} takes the {I} out of {F} and puts it in {T}.",
                           "The {I} goes from {F} to {T}; {A} did it.", "Log: {I} relocated, {F} -> {T} (by {A})."];
const T_GONE: [&str; 4] = ["{A} throws the {I} away.", "The {I} is thrown out by {A}.", "{A} gets rid of the {I} for good.", "Log: {I} discarded (by {A})."];

fn inventory(rng: &mut SimpleRng, vrng: &mut Option<SimpleRng>, n_events: usize, split: Split, gens: Option<&Wordings>, rg: &mut Option<RefGen>) -> Episode {
    let mut loc: Vec<Option<usize>> = (0..ITEMS.len()).map(|_| Some(rng.below(CONTAINERS.len()))).collect();
    let opening_loc = loc.clone();
    let opening: Vec<String> = ITEMS.iter().zip(&loc).map(|(i, c)| format!("The {i} is in {}.", CONTAINERS[c.unwrap()])).collect();
    let mut log = Log::default();
    let mut chunks = vec![opening];
    let until = active_until(rng, ITEMS.len(), n_events / EVENTS_PER_CHUNK, 3);
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let present = loc.iter().filter(|l| l.is_some()).count();
        let live: Vec<usize> = (0..ITEMS.len()).filter(|&i| loc[i].is_some() && until[i] >= chunk).collect();
        if live.is_empty() { continue; }
        let i = *pick(rng, &live);
        let a = *pick(rng, &ACTORS);
        let from = loc[i].unwrap();
        if present > 9 && rng.below(10) == 0 {
            loc[i] = None;
            let tpl = template_v(rng, vrng, split, &T_GONE, &X_GONE, gens.map(|g| g.discard.as_slice()));
            chunks[chunk].push(render_event(rg, Domain::Inventory, i, 1, tpl, &[("{A}", a), ("{I}", ITEMS[i])]));
            log.lines += 1;
            log.record(ITEMS[i], chunk, GONE);
            log.record(CONTAINERS[from], chunk, "");
        } else {
            let to = (from + 1 + rng.below(CONTAINERS.len() - 1)) % CONTAINERS.len();
            loc[i] = Some(to);
            let tpl = template_v(rng, vrng, split, &T_MOVE, &X_MOVE, gens.map(|g| g.mv.as_slice()));
            chunks[chunk].push(render_event(rg, Domain::Inventory, i, 0, tpl, &[("{A}", a), ("{I}", ITEMS[i]), ("{F}", CONTAINERS[from]), ("{T}", CONTAINERS[to])]));
            log.lines += 1;
            log.record(ITEMS[i], chunk, CONTAINERS[to]);
            log.record(CONTAINERS[from], chunk, "");
            log.record(CONTAINERS[to], chunk, "");
        }
    }
    let last = chunks.len() - 1;
    let place = |l: Option<usize>| l.map_or(GONE.to_string(), |c| CONTAINERS[c].to_string());
    let mut all = Vec::new();
    for (i, item) in ITEMS.iter().enumerate() {
        let gold = place(loc[i]);
        let earlier = log.earlier(item, &place(opening_loc[i]));
        let opts: Vec<String> = CONTAINERS.iter().map(|c| c.to_string()).chain([GONE.to_string()]).collect();
        all.push(mcq("where", format!("Where is the {item}?"), opts, &gold, &earlier, log.age(item, last), log.count(item), rng).answered_by(log.last(item, &place(loc[i]))));
        // Balanced yes/no, live items only (a gone item's answer is always no):
        // half ask the true container, half an earlier (or other) one.
        if loc[i].is_none() { continue; }
        let (c, yes) = match loc[i] {
            Some(c) if rng.next_f32() < 0.5 => (c, true),
            _ => {
                let prev: Vec<usize> = earlier.iter().filter_map(|e| CONTAINERS.iter().position(|c| c == e)).filter(|&c| Some(c) != loc[i]).collect();
                let c = if prev.is_empty() { (loc[i].unwrap_or(0) + 1 + rng.below(CONTAINERS.len() - 1)) % CONTAINERS.len() } else { *pick(rng, &prev) };
                (c, false)
            }
        };
        all.push(yes_no("in", format!("Is the {item} in {}?", CONTAINERS[c]), yes, log.age(item, last), log.count(item), !yes).answered_by(log.last(item, &place(loc[i]))));
    }
    for (c, name) in CONTAINERS.iter().enumerate() {
        let n = loc.iter().filter(|l| **l == Some(c)).count();
        let opts: Vec<String> = ["0", "1", "2", "3", "4", "5+"].iter().map(|s| s.to_string()).collect();
        let gold = if n >= 5 { "5+".to_string() } else { n.to_string() };
        all.push(mcq("count", format!("How many items are in {name}?"), opts, &gold, &[], log.age(name, last), log.count(name), rng));
    }
    let state = ITEMS.iter().zip(&loc).map(|(i, l)| format!("{i}: {}", l.map_or("gone", |c| CONTAINERS[c]))).collect::<Vec<_>>().join("; ");
    Episode { domain: Domain::Inventory, chunks, state, questions: stratify(all, rng), changes: log.flat(), change_values: log.flat_values() }
}

// ─── FILES ──────────────────────────────────────────────────

const FILES: [&str; 12] = ["notes.txt", "todo.md", "old.log", "x.md", "plan.pdf", "data.csv", "run.sh", "cv.doc", "a.png", "keys.txt", "draft.md", "song.mp3"];
const DIRS0: [&str; 3] = ["home", "work", "tmp"];
const SUBDIRS: [&str; 3] = ["home/docs", "work/old", "tmp/cache"];
const T_MV: [&str; 4] = ["$ mv {D}/{F} {T}/", "$ mv {D}/{F} {T}/{F}", "$ mv -v {D}/{F} {T}/", "$ mv --no-clobber {D}/{F} {T}/"];
const T_CP: [&str; 4] = ["$ cp {D}/{F} {T}/", "$ cp {D}/{F} {T}/{F}", "$ cp -v {D}/{F} {T}/", "$ cp -p {D}/{F} {T}/"];
const T_RM: [&str; 4] = ["$ rm {D}/{F}", "$ rm -f {D}/{F}", "$ rm -v {D}/{F}", "$ rm -- {D}/{F}"];
const T_MKDIR: [&str; 4] = ["$ mkdir {T}", "$ mkdir -p {T}", "$ mkdir -v {T}", "$ mkdir -m 755 {T}"];

fn files(rng: &mut SimpleRng, n_events: usize, split: Split) -> Episode {
    let mut dirs: Vec<String> = DIRS0.iter().map(|s| s.to_string()).collect();
    // (dir, file) pairs; a file name may sit in several dirs (copies).
    let mut fs: Vec<(String, String)> = FILES.iter().map(|f| (DIRS0[rng.below(3)].to_string(), f.to_string())).collect();
    fs.sort();
    let opening_fs = fs.clone();
    let opening = vec![format!("Folders: {}.", dirs.join(", ")), format!("Files: {}.", fs.iter().map(|(d, f)| format!("{d}/{f}")).collect::<Vec<_>>().join(", "))];
    let mut log = Log::default();
    let mut chunks = vec![opening];
    let mut next_sub = 0;
    let until = active_until(rng, FILES.len(), n_events / EVENTS_PER_CHUNK, 3);
    let active = |f: &str, chunk: usize| until[FILES.iter().position(|x| *x == f).unwrap()] >= chunk;
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let r = rng.below(10);
        if r == 0 && next_sub < SUBDIRS.len() {
            let t = SUBDIRS[next_sub];
            next_sub += 1;
            dirs.push(t.to_string());
            chunks[chunk].push(fill(template(rng, split, &T_MKDIR), &[("{T}", t)]));
            log.lines += 1;
            log.record(t, chunk, "");
            continue;
        }
        let ks: Vec<usize> = (0..fs.len()).filter(|&k| active(&fs[k].1, chunk)).collect();
        if ks.is_empty() { continue; }
        let k = *pick(rng, &ks);
        let (d, f) = fs[k].clone();
        let others: Vec<String> = dirs.iter().filter(|x| **x != d && !fs.contains(&((*x).clone(), f.clone()))).cloned().collect();
        if (r <= 2 && fs.len() > 8) || others.is_empty() {
            fs.remove(k);
            chunks[chunk].push(fill(template(rng, split, &T_RM), &[("{D}", &d), ("{F}", &f)]));
            log.lines += 1;
            log.record(&f, chunk, "");
            log.record(&d, chunk, "");
        } else {
            let t = pick(rng, &others).clone();
            let copy = r <= 4;
            if !copy { fs.remove(k); }
            fs.push((t.clone(), f.clone()));
            let ts = if copy { &T_CP } else { &T_MV };
            chunks[chunk].push(fill(template(rng, split, ts), &[("{D}", &d), ("{F}", &f), ("{T}", &t)]));
            log.lines += 1;
            log.record(&f, chunk, "");
            log.record(&d, chunk, "");
            log.record(&t, chunk, "");
        }
        fs.sort();
    }
    let last = chunks.len() - 1;
    let holders = |fs: &[(String, String)], f: &str| fs.iter().filter(|(_, x)| x == f).map(|(d, _)| d.clone()).collect::<Vec<_>>();
    let listing = |fs: &[(String, String)], d: &str| { let mut v: Vec<String> = fs.iter().filter(|(x, _)| x == d).map(|(_, f)| f.clone()).collect(); v.sort(); v };
    let mut all = Vec::new();
    let (mut yes_pool, mut no_pool) = (Vec::new(), Vec::new());
    for f in FILES {
        let h = holders(&fs, f);
        let earlier: Vec<String> = holders(&opening_fs, f);
        // exists: a yes for every current copy, a no for every dir that held it
        // at the opening but not now, plus one other dir; equal numbers of each
        // are kept (below), so the share is balanced by construction.
        for d in &h {
            yes_pool.push(yes_no("exists", format!("Does {d}/{f} exist?"), true, log.age(f, last), log.count(f), false));
        }
        // Every dir that held it at the opening but not now (the stale lures), plus one other.
        let mut nos: Vec<String> = earlier.iter().filter(|x| !h.contains(x)).cloned().collect();
        let rest: Vec<String> = dirs.iter().filter(|x| !h.contains(x) && !nos.contains(x)).cloned().collect();
        if !rest.is_empty() { nos.push(pick(rng, &rest).clone()); }
        for d in nos {
            let stale = earlier.contains(&d);
            no_pool.push(yes_no("exists", format!("Does {d}/{f} exist?"), false, log.age(f, last), log.count(f), stale));
        }
        if h.len() == 1 {
            all.push(mcq("folder", format!("Which folder holds {f}?"), dirs.clone(), &h[0], &earlier, log.age(f, last), log.count(f), rng));
        }
    }
    for p in [&mut yes_pool, &mut no_pool] { for i in (1..p.len()).rev() { let j = rng.below(i + 1); p.swap(i, j); } }
    let k = yes_pool.len().min(no_pool.len());
    all.extend(yes_pool.into_iter().take(k));
    all.extend(no_pool.into_iter().take(k));
    for d in &dirs {
        let truth = listing(&fs, d);
        let mut opts = vec![truth.clone()];
        for _ in 0..12 {
            if opts.len() == 4 { break; }
            let mut alt = truth.clone();
            match rng.below(3) {
                0 if !alt.is_empty() => { let i = rng.below(alt.len()); alt.remove(i); }
                1 => { let f = FILES[rng.below(FILES.len())].to_string(); if !alt.contains(&f) { alt.push(f); } }
                _ if !alt.is_empty() => { let i = rng.below(alt.len()); let f = FILES[rng.below(FILES.len())].to_string(); if !alt.contains(&f) { alt[i] = f; } }
                _ => {}
            }
            alt.sort();
            if !opts.contains(&alt) { opts.push(alt); }
        }
        if opts.len() < 4 { continue; }
        let show = |v: &Vec<String>| if v.is_empty() { "(empty)".to_string() } else { v.join(" ") };
        let gold = show(&truth);
        let earlier = vec![show(&listing(&opening_fs, d))];
        all.push(mcq("ls", format!("What does `ls {d}` show?"), opts.iter().map(show).collect(), &gold, &earlier, log.age(d, last), log.count(d), rng));
    }
    let state = dirs.iter().map(|d| format!("{d}: {}", listing(&fs, d).join(" "))).collect::<Vec<_>>().join("; ");
    Episode { domain: Domain::Files, chunks, state, questions: stratify(all, rng), changes: log.flat(), change_values: log.flat_values() }
}

// ─── PEOPLE ─────────────────────────────────────────────────

const PEOPLE: [&str; 8] = ["Mira", "Kalin", "Tomas", "Ana", "Joon", "Ifeoma", "Ravi", "Sanna"];
const PLACES: [&str; 6] = ["the office", "the café", "the gym", "the library", "the station", "home"];
const T_GO: [&str; 4] = ["{P} left {F} and went to {T}.", "{P} is at {T} now, having left {F}.", "From {F}, {P} headed over to {T}.", "{P}: {F} -> {T}."];
const T_JOIN: [&str; 4] = ["{P} joined {Q} at {T}.", "{P} went to meet {Q} at {T}.", "{Q} was at {T}, and {P} came along there.", "{P} -> {T} (with {Q})."];
const T_MGR: [&str; 4] = ["{Q} is now {P}'s manager.", "{P} reports to {Q} from today.", "{P}'s new manager is {Q}.", "Org change: {P} -> manager {Q}."];

fn people(rng: &mut SimpleRng, vrng: &mut Option<SimpleRng>, n_events: usize, split: Split, rg: &mut Option<RefGen>) -> Episode {
    let n = PEOPLE.len();
    let mut at: Vec<usize> = (0..n).map(|_| rng.below(PLACES.len())).collect();
    let mut mgr: Vec<usize> = (0..n).map(|i| (i + 1 + rng.below(n - 1)) % n).collect();
    let (open_at, open_mgr) = (at.clone(), mgr.clone());
    let mut opening: Vec<String> = (0..n).map(|i| format!("{} is at {}.", PEOPLE[i], PLACES[at[i]])).collect();
    opening.extend((0..n).map(|i| format!("{}'s manager is {}.", PEOPLE[i], PEOPLE[mgr[i]])));
    let mut log = Log::default();
    let mut chunks = vec![opening];
    let n_chunks = n_events / EVENTS_PER_CHUNK;
    let (until_at, until_mgr) = (active_until(rng, n, n_chunks, 2), active_until(rng, n, n_chunks, 2));
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let kind = rng.below(10);
        let until = if kind <= 1 { &until_mgr } else { &until_at };
        let ps: Vec<usize> = (0..n).filter(|&p| until[p] >= chunk).collect();
        if ps.is_empty() { continue; }
        let p = *pick(rng, &ps);
        let key_at = format!("{}@", PEOPLE[p]);
        let key_mgr = format!("{}^", PEOPLE[p]);
        match kind {
            0 | 1 => {
                let q = (p + 1 + rng.below(n - 1)) % n;
                if q == mgr[p] { continue; }
                mgr[p] = q;
                let tpl = template_v(rng, vrng, split, &T_MGR, &X_MGR, None);
                chunks[chunk].push(render_event(rg, Domain::People, p, 4, tpl, &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q])]));
                log.lines += 1;
                log.record(&key_mgr, chunk, PEOPLE[q]);
            }
            2 | 3 => {
                let q = (p + 1 + rng.below(n - 1)) % n;
                if at[q] == at[p] { continue; }
                at[p] = at[q];
                let tpl = template_v(rng, vrng, split, &T_JOIN, &X_JOIN, None);
                chunks[chunk].push(render_event(rg, Domain::People, p, 3, tpl, &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q]), ("{T}", PLACES[at[p]])]));
                log.lines += 1;
                log.record(&key_at, chunk, PLACES[at[p]]);
            }
            _ => {
                let from = at[p];
                let to = (from + 1 + rng.below(PLACES.len() - 1)) % PLACES.len();
                at[p] = to;
                let tpl = template_v(rng, vrng, split, &T_GO, &X_GO, None);
                chunks[chunk].push(render_event(rg, Domain::People, p, 2, tpl, &[("{P}", PEOPLE[p]), ("{F}", PLACES[from]), ("{T}", PLACES[to])]));
                log.lines += 1;
                log.record(&key_at, chunk, PLACES[to]);
            }
        }
    }
    let last = chunks.len() - 1;
    let mut all = Vec::new();
    let places: Vec<String> = PLACES.iter().map(|s| s.to_string()).collect();
    for i in 0..n {
        let (ka, km) = (format!("{}@", PEOPLE[i]), format!("{}^", PEOPLE[i]));
        let earlier_at = log.earlier(&ka, PLACES[open_at[i]]);
        all.push(mcq("where", format!("Where is {} now?", PEOPLE[i]), places.clone(), PLACES[at[i]], &earlier_at, log.age(&ka, last), log.count(&ka), rng).answered_by(log.last(&ka, PLACES[at[i]])));
        let others: Vec<String> = (0..n).filter(|&j| j != i).map(|j| PEOPLE[j].to_string()).collect();
        let earlier_m = log.earlier(&km, PEOPLE[open_mgr[i]]);
        all.push(mcq("manager", format!("Who manages {} now?", PEOPLE[i]), others, PEOPLE[mgr[i]], &earlier_m, log.age(&km, last), log.count(&km), rng).answered_by(log.last(&km, PEOPLE[mgr[i]])));
        // Previous place: the value before the current one (needs ≥ 1 change, and a different value).
        if let Some(prev) = earlier_at.last().filter(|p| log.count(&ka) >= 1 && p.as_str() != PLACES[at[i]]) {
            let prev = prev.clone();
            let mut q = mcq("previous", format!("Where was {} before {}?", PEOPLE[i], PLACES[at[i]]), places.clone(), &prev, &[], log.age(&ka, last), log.count(&ka), rng);
            // For "previous", the lure is the current value.
            q.stale = q.candidates.iter().position(|c| c == PLACES[at[i]]).into_iter().collect();
            all.push(q);
        }
    }
    let state = (0..n).map(|i| format!("{}: at {}, manager {}", PEOPLE[i], PLACES[at[i]], PEOPLE[mgr[i]])).collect::<Vec<_>>().join("; ");
    Episode { domain: Domain::People, chunks, state, questions: stratify(all, rng), changes: log.flat(), change_values: log.flat_values() }
}

/// The entities whose state a question can ask for, and the key suffix of each
/// of their attributes (see [`Episode::changes`]): INVENTORY items (one
/// attribute, the location), PEOPLE (place `@`, manager `^`).
pub fn slot_entities(domain: Domain) -> (&'static [&'static str], &'static [&'static str]) {
    match domain { Domain::Inventory => (&ITEMS, &[""]), Domain::People => (&PEOPLE, &["@", "^"]), Domain::Files => (&FILES, &[""]) }
}

/// One episode of `domain` with `n_events` events (40, 60 or 80 in the
/// registration), rendered for `split`.
pub fn episode(domain: Domain, seed: u64, n_events: usize, split: Split) -> Episode { episode_v(domain, seed, n_events, split, 0) }

/// [`episode`] at a variety level (0, 1 or 2; `Split::Test` and FILES ignore it). Level 1 changes only
/// which template renders each PEOPLE / INVENTORY event; every world draw is the level-0 draw.
/// Level 2 needs the generated wordings: use [`episode_w`].
pub fn episode_v(domain: Domain, seed: u64, n_events: usize, split: Split, level: usize) -> Episode { episode_w(domain, seed, n_events, split, level, None) }

/// [`episode_v`] with the VAR-2 generated INVENTORY wordings. At level 2 on `Split::Train` INVENTORY
/// draws uniformly from the 12 level-1 wordings plus `gens` (panics if `gens` is `None`); PEOPLE and
/// FILES render as at level 1; at levels 0 and 1, and on Test, `gens` is ignored.
pub fn episode_w(domain: Domain, seed: u64, n_events: usize, split: Split, level: usize, gens: Option<&Wordings>) -> Episode {
    episode_r(domain, seed, n_events, split, level, gens, None).0
}

/// [`episode_w`] with CO-1's reference lines: `refs = Some(p)` renders each event line whose entity is the previous event
/// line's with probability `p` as a reference (see the CO-1 section above); `None` is [`episode_w`] exactly. Returns the
/// episode and, per event line (flat over chunks 1.., aligned with [`Episode::changes`]' event indices), its [`RefLine`]
/// if it is a reference (empty when `refs` is `None`). FILES has no references.
pub fn episode_r(domain: Domain, seed: u64, n_events: usize, split: Split, level: usize, gens: Option<&Wordings>, refs: Option<f32>) -> (Episode, Vec<Option<RefLine>>) {
    let mut rng = SimpleRng::new(seed);
    let mut vrng = variety_rng(seed, split, level.min(1));
    let mut rg = match domain { Domain::Files => None, _ => refs.map(|p| RefGen::new(seed, split, p)) };
    let ep = match domain {
        Domain::Inventory if level == 2 && split == Split::Train => {
            let g = gens.expect("variety level 2 needs the generated wordings (episode_w / build_split_w)");
            let mut v2 = Some(variety_rng_v2(seed));
            inventory(&mut rng, &mut v2, n_events, split, Some(g), &mut rg)
        }
        Domain::Inventory => inventory(&mut rng, &mut vrng, n_events, split, None, &mut rg),
        Domain::Files => files(&mut rng, n_events, split),
        Domain::People => people(&mut rng, &mut vrng, n_events, split, &mut rg),
    };
    (ep, rg.map_or(Vec::new(), |g| g.lines))
}

// ─── READER CONTEXTS (bin/state_track) ──────────────────────
//
// The opening (chunk 0) plays the role of chess's start position: it is in
// every reader context and in every NOTES prompt, so the writer carries the
// changes and NONE (the opening alone) is "the same context with no events",
// the calibration base. Event chunks are chunks 1.. .

use crate::carried::{self, CondNames, Condition, Rng};

pub const DOMAINS: [Domain; 3] = [Domain::Inventory, Domain::Files, Domain::People];
/// The registration's event counts (one per episode, cycling).
pub const EVENT_COUNTS: [usize; 3] = [40, 60, 80];
/// The domain names of the oracle and wrong-unit conditions.
pub const NAMES: CondNames = CondNames { oracle: "ORACLE-STATE", wrong: "WRONG-EPISODE" };
/// The NOTES writing instruction.
pub const NOTES_INSTRUCTION: &str = "Write the current state compactly.";

impl Domain {
    pub fn label(self) -> &'static str { match self { Domain::Inventory => "INVENTORY", Domain::Files => "FILES", Domain::People => "PEOPLE" } }
    pub fn index(self) -> u64 { match self { Domain::Inventory => 0, Domain::Files => 1, Domain::People => 2 } }
    pub fn parse(s: &str) -> Option<Domain> { DOMAINS.iter().copied().find(|d| d.label().eq_ignore_ascii_case(s.trim())) }
    /// The fixed first line of every reader context and NOTES prompt.
    pub fn header(self) -> &'static str {
        match self {
            Domain::Inventory => "Things kept in containers.\n",
            Domain::Files => "A shell session.\n",
            Domain::People => "Where people are, and who manages whom.\n",
        }
    }
}

/// One benchmark episode with its place in the run.
#[derive(Debug, Clone)]
pub struct Unit { pub domain: Domain, pub index: usize, pub n_events: usize, pub seed: u64, pub ep: Episode,
    /// CO-1: per event line, `Some` if it is a reference line (empty unless built with [`build_split_r`] and `refs = Some`).
    pub refs: Vec<Option<RefLine>> }

impl Unit {
    /// The WRONG-EPISODE group: same domain, same event count.
    pub fn group(&self) -> u64 { self.n_events as u64 * 3 + self.domain.index() }
    pub fn events(&self) -> &[Vec<String>] { &self.ep.chunks[1..] }
}

/// `n` test-split episodes per domain; episode `i` has `events[i % len]`
/// events and seed `Rng::keyed(seed, 100 + domain, i)`.
pub fn build(domains: &[Domain], n: usize, events: &[usize], seed: u64) -> Vec<Unit> { build_split(domains, n, events, seed, Split::Test) }

/// [`build`] for either split (selection runs on Train with another seed).
pub fn build_split(domains: &[Domain], n: usize, events: &[usize], seed: u64, split: Split) -> Vec<Unit> { build_split_v(domains, n, events, seed, split, 0) }

/// [`build_split`] at a variety level (see [`episode_v`]).
pub fn build_split_v(domains: &[Domain], n: usize, events: &[usize], seed: u64, split: Split, level: usize) -> Vec<Unit> { build_split_w(domains, n, events, seed, split, level, None) }

/// [`build_split_v`] with the VAR-2 generated wordings (see [`episode_w`]).
pub fn build_split_w(domains: &[Domain], n: usize, events: &[usize], seed: u64, split: Split, level: usize, gens: Option<&Wordings>) -> Vec<Unit> {
    build_split_r(domains, n, events, seed, split, level, gens, None)
}

/// [`build_split_w`] with CO-1's reference lines (see [`episode_r`]).
pub fn build_split_r(domains: &[Domain], n: usize, events: &[usize], seed: u64, split: Split, level: usize, gens: Option<&Wordings>, refs: Option<f32>) -> Vec<Unit> {
    domains.iter().flat_map(|&d| (0..n).map(move |i| {
        let s = Rng::keyed(seed, 100 + d.index(), i as u64).next_u64();
        let ne = events[i % events.len()];
        let (ep, refs) = episode_r(d, s, ne, split, level, gens, refs);
        Unit { domain: d, index: i, n_events: ne, seed: s, ep, refs }
    })).collect()
}

/// One chunk's event lines as text.
pub fn events_text(lines: &[String]) -> String { lines.join("\n") }

/// Header plus the opening: the NONE context and the start of every other.
pub fn base_context(ep: &Episode) -> String { format!("{}At the start: {}\n", ep.domain.header(), ep.chunks[0].join(" ")) }

/// The reader's context (before the question) for a condition. `memory` is
/// the carried note (this episode's for MEMORY, the donor's for WRONG-EPISODE).
pub fn context(ep: &Episode, cond: Condition, memory: Option<&str>) -> String {
    let base = base_context(ep);
    match cond {
        Condition::None => base,
        Condition::Full => format!("{base}Events:\n{}\n", ep.chunks[1..].iter().map(|c| events_text(c)).collect::<Vec<_>>().join("\n")),
        Condition::LastChunk => format!("{base}Events:\n{}\n", events_text(ep.chunks.last().unwrap())),
        Condition::Oracle => format!("{base}Current state: {}\n", ep.state),
        Condition::Memory | Condition::Wrong => format!("{base}Notes: {}\n", memory.expect("memory condition without a note")),
    }
}

/// The question part of the reader's prompt; candidates follow as " {c}".
/// The question with its options listed, sorted (so their order says nothing about the answer):
/// every candidate then appears in both the scored context and the calibration base, which removes
/// the bias toward candidates absent from the opening (state-tracking.md, open item 1).
pub fn question_prompt(q: &Question) -> String { crate::carried::options_prompt(&q.text, &q.candidates) }

/// The NOTES writer's prompt for one event chunk, with the previous note.
pub fn notes_prompt(ep: &Episode, prev: &str, chunk: &str) -> String {
    carried::notes_prompt(&base_context(ep), prev, "New events", chunk, NOTES_INSTRUCTION)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DOMAINS: [Domain; 3] = [Domain::Inventory, Domain::Files, Domain::People];

    fn eps(split: Split) -> Vec<Episode> {
        DOMAINS.iter().flat_map(|&d| (0..30u64).map(move |s| episode(d, 1000 + s, [40, 60, 80][s as usize % 3], split))).collect()
    }

    #[test]
    fn chunks_and_counts() {
        for e in eps(Split::Test) {
            assert!(e.chunks.len() >= 5, "opening + ≥ 4 event chunks");
            assert!(e.chunks[1..].iter().all(|c| c.len() <= EVENTS_PER_CHUNK));
            assert_eq!(e.questions.len(), QUESTIONS_PER_EPISODE, "{:?}", e.domain);
        }
    }

    #[test]
    fn candidates_are_unique_and_gold_is_inside() {
        for e in eps(Split::Test) {
            for q in &e.questions {
                let mut c = q.candidates.clone();
                c.sort();
                c.dedup();
                assert_eq!(c.len(), q.candidates.len(), "duplicate options in {}", q.text);
                assert!(q.gold < q.candidates.len());
                assert!(!q.stale.contains(&q.gold), "the gold is never stale: {}", q.text);
            }
        }
    }

    /// The answer never appears in the question itself (it may appear in the
    /// moves, which NONE and MEMORY don't show at question time).
    #[test]
    fn question_does_not_leak_its_answer() {
        for e in eps(Split::Test) {
            for q in e.questions.iter().filter(|q| q.kind != "in" && q.kind != "exists" && q.kind != "count") {
                let g = &q.candidates[q.gold];
                assert!(!q.text.contains(g.as_str()), "{} leaks {g}", q.text);
            }
        }
    }

    #[test]
    fn heldout_templates_never_in_train() {
        let fourth: Vec<String> = [T_MOVE[3], T_GONE[3], T_MV[3], T_CP[3], T_RM[3], T_MKDIR[3], T_GO[3], T_JOIN[3], T_MGR[3]]
            .iter().map(|t| t.split('{').next().unwrap().to_string()).filter(|p| p.len() > 2).collect();
        for e in eps(Split::Train) {
            for line in e.chunks[1..].iter().flatten() {
                for p in &fourth { assert!(!line.starts_with(p.as_str()), "held-out template in train: {line}"); }
            }
        }
        // And the held-out templates do occur in test.
        let any = eps(Split::Test).iter().flat_map(|e| e.chunks[1..].iter().flatten().cloned().collect::<Vec<_>>())
            .any(|l| l.starts_with("Log:") || l.starts_with("$ mv --no-clobber") || l.starts_with("Org change"));
        assert!(any);
    }

    #[test]
    fn every_bin_and_lures_occur() {
        for d in DOMAINS {
            let qs: Vec<Question> = (0..60u64).flat_map(|s| episode(d, s, 80, Split::Test).questions).collect();
            for b in ["0", "1", "2", "3+"] { assert!(qs.iter().any(|q| q.age.bin() == b), "{d:?} lacks bin {b}"); }
            let lure_share = qs.iter().filter(|q| q.changes >= 2).count() as f32 / qs.len() as f32;
            if d != Domain::Files { assert!(lure_share >= 0.5, "{d:?}: only {lure_share:.2} of questions on entities changed ≥ 2 times"); }
            let yn: Vec<&Question> = qs.iter().filter(|q| q.candidates.len() == 2).collect();
            if !yn.is_empty() {
                let yes = yn.iter().filter(|q| q.gold == 0).count() as f32 / yn.len() as f32;
                assert!((0.3..=0.7).contains(&yes), "{d:?}: yes share {yes:.2} not balanced");
            }
        }
    }

    /// Replaying INVENTORY's event text with an independent parser of the
    /// train templates reproduces the `where` answers.
    #[test]
    fn inventory_truth_replays_from_text() {
        for s in 0..20u64 {
            let e = episode(Domain::Inventory, s, 60, Split::Train);
            let mut loc: std::collections::BTreeMap<String, String> = Default::default();
            for l in &e.chunks[0] {
                let (i, c) = l.trim_start_matches("The ").trim_end_matches('.').split_once(" is in ").unwrap();
                loc.insert(i.to_string(), c.to_string());
            }
            for l in e.chunks[1..].iter().flatten() {
                let item = ITEMS.iter().find(|i| l.contains(&format!("{i} ")) || l.contains(&format!("{i},")) || l.contains(&format!("{i} "))).unwrap();
                if l.contains("away") || l.contains("thrown out") || l.contains("rid of") {
                    loc.insert(item.to_string(), GONE.to_string());
                } else {
                    // The destination is the container named last.
                    let to = CONTAINERS.iter().max_by_key(|c| l.rfind(*c).map_or(-1, |p| p as i64)).unwrap();
                    loc.insert(item.to_string(), to.to_string());
                }
            }
            for q in e.questions.iter().filter(|q| q.kind == "where") {
                let item = q.text.trim_start_matches("Where is the ").trim_end_matches('?');
                assert_eq!(loc[item], q.candidates[q.gold], "seed {s}: {item}");
            }
        }
    }

    // ── reader contexts

    #[test]
    fn contexts_never_show_events_under_none_or_memory() {
        let words = |s: &str| -> Vec<String> { s.split(|c: char| !c.is_ascii_alphanumeric()).filter(|w| !w.is_empty()).map(|w| w.to_lowercase()).collect() };
        for u in build(&DOMAINS, 12, &EVENT_COUNTS, 0) {
            let ep = &u.ep;
            let none = context(ep, Condition::None, None);
            let mem = context(ep, Condition::Memory, Some("a note"));
            let empty = context(ep, Condition::Memory, Some(""));
            for line in u.events().iter().flatten() {
                for c in [&none, &mem, &empty] { assert!(!c.contains(line.as_str()), "event {line:?} in {c:?}"); }
            }
            // FULL and LAST-CHUNK do show them (the check above can fail).
            let full = context(ep, Condition::Full, None);
            assert!(u.events().iter().flatten().all(|l| full.contains(l.as_str())));
            for q in &ep.questions {
                let prompt = question_prompt(q);
                for line in u.events().iter().flatten() { assert!(!prompt.contains(line.as_str())); }
                // the options line lists every candidate (sorted, so it carries no information about the
                // gold); the question itself must not contain the answer
                assert!(q.candidates.iter().all(|c| prompt.contains(c.as_str())));
                let (aw, qw) = (words(&q.candidates[q.gold]), words(&q.text));
                assert!(!aw.iter().all(|a| qw.contains(a)), "{:?}: answer {:?} in {:?}", u.domain, q.candidates[q.gold], q.text);
            }
        }
    }

    /// Calibration base: NONE is a prefix of every condition's context (the
    /// same context with no events), and of every NOTES prompt.
    #[test]
    fn none_is_the_shared_prefix() {
        for u in build(&DOMAINS, 6, &EVENT_COUNTS, 1) {
            let none = context(&u.ep, Condition::None, None);
            for c in [Condition::LastChunk, Condition::Full, Condition::Oracle] { assert!(context(&u.ep, c, None).starts_with(&none)); }
            for c in [Condition::Memory, Condition::Wrong] { assert!(context(&u.ep, c, Some("x")).starts_with(&none)); }
            assert!(notes_prompt(&u.ep, "", "e").starts_with(&none));
        }
    }

    #[test]
    fn wrong_episode_donors_share_domain_and_length_never_self() {
        let units = build(&DOMAINS, 30, &EVENT_COUNTS, 0);
        let groups: Vec<u64> = units.iter().map(Unit::group).collect();
        let d = carried::derangements(&groups, 0);
        for (i, ds) in d.iter().enumerate() {
            assert_eq!(ds.len(), 3, "30 per domain = 10 per (domain, events): 3 donors each");
            for &j in ds {
                assert_ne!(i, j);
                assert_eq!((units[i].domain, units[i].n_events), (units[j].domain, units[j].n_events));
            }
        }
        // The smoke layout: 3 episodes per domain at one event count.
        let smoke: Vec<u64> = build(&DOMAINS, 3, &[40], 0).iter().map(Unit::group).collect();
        assert!(carried::derangements(&smoke, 0).iter().all(|d| d.len() == 2));
    }

    #[test]
    fn build_is_seeded_and_balanced() {
        let a = build(&DOMAINS, 9, &EVENT_COUNTS, 4);
        let b = build(&DOMAINS, 9, &EVENT_COUNTS, 4);
        assert!(a.iter().zip(&b).all(|(x, y)| x.ep.chunks == y.ep.chunks && x.ep.state == y.ep.state));
        for d in DOMAINS { for n in EVENT_COUNTS { assert_eq!(a.iter().filter(|u| u.domain == d && u.n_events == n).count(), 3); } }
        assert!(a.iter().all(|u| u.events().len() == u.n_events / EVENTS_PER_CHUNK));
    }

    /// Fingerprint of every episode's text, questions and bookkeeping across
    /// both splits; pins the episodes against changes to the simulators
    /// (DefaultHasher: recompute on a toolchain change, never on a code change).
    fn fingerprint() -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        for split in [Split::Train, Split::Test] { for d in DOMAINS { for n in EVENT_COUNTS { for seed in 0..20u64 {
            let ep = episode(d, seed * 7919 + 1, n, split);
            ep.chunks.hash(&mut h); ep.state.hash(&mut h);
            for q in &ep.questions { (q.kind, &q.text, &q.candidates, q.gold, q.age.bin(), &q.stale, q.changes).hash(&mut h); }
        } } } }
        h.finish()
    }

    #[test]
    fn episodes_are_pinned() { assert_eq!(fingerprint(), 0xef80195e03d46774, "fingerprint {:#x}", fingerprint()); }

    /// FNV-1a of every unit's full `Debug` (chunks, state, questions with `last_event` / `value_events`,
    /// change log and values), PEOPLE and INVENTORY.
    fn unit_hash(units: &[Unit]) -> u64 {
        let mut x: u64 = 0xcbf29ce484222325;
        for u in units { for b in format!("{:?}|{}|{}|{}", u.ep, u.index, u.n_events, u.seed).bytes() { x = (x ^ b as u64).wrapping_mul(0x100000001b3); } }
        x
    }

    #[test]
    fn variety_level0_is_unchanged() {
        let doms = [Domain::People, Domain::Inventory];
        assert_eq!(unit_hash(&build_split(&doms, 8, &[40, 60, 80], 1, Split::Train)), 0x495c533f1a05c408, "train");
        assert_eq!(unit_hash(&build_split(&doms, 8, &[40, 60, 80], 0, Split::Test)), 0x5136d7955b814cb2, "test");
    }

    #[test]
    fn variety_test_ignores_level() {
        let doms = [Domain::People, Domain::Inventory];
        assert_eq!(unit_hash(&build_split_v(&doms, 8, &[40, 60, 80], 0, Split::Test, 1)), 0x5136d7955b814cb2);
        assert_eq!(unit_hash(&build_split_v(&doms, 8, &[40, 60, 80], 1, Split::Train, 0)), 0x495c533f1a05c408);
        // FILES has no extras: any level is the level-0 episode.
        for seed in 0..10u64 { assert_eq!(format!("{:?}", episode_v(Domain::Files, seed, 60, Split::Train, 1)), format!("{:?}", episode(Domain::Files, seed, 60, Split::Train))); }
    }

    /// VAR-2: levels 0 and 1 (every domain, Train and Test, several seeds) are byte-identical to the
    /// episodes before level 2 existed (hashes taken on the pre-level-2 code).
    #[test]
    fn variety_levels_0_and_1_pinned_for_var2() {
        let h = |split: Split, level: usize| (0..3u64).fold(0u64, |a, seed| a.wrapping_mul(0x100000001b3) ^ unit_hash(&build_split_v(&DOMAINS, 8, &[40, 60, 80], seed, split, level)));
        assert_eq!(h(Split::Train, 0), PIN_TRAIN_0, "train level 0 {:#x}", h(Split::Train, 0));
        assert_eq!(h(Split::Train, 1), PIN_TRAIN_1, "train level 1 {:#x}", h(Split::Train, 1));
        assert_eq!(h(Split::Test, 0), PIN_TEST_0, "test level 0 {:#x}", h(Split::Test, 0));
        assert_eq!(h(Split::Test, 1), PIN_TEST_1, "test level 1 {:#x}", h(Split::Test, 1));
    }
    const PIN_TRAIN_0: u64 = 0x5919454a2328fa03;
    const PIN_TRAIN_1: u64 = 0x5b4adcff817a5c75;
    const PIN_TEST_0: u64 = 0x291b101e5bbc4311;
    const PIN_TEST_1: u64 = 0x291b101e5bbc4311;

    // ── CO-1 reference lines

    /// The entity an event changes, from the change log alone: the item (INVENTORY) or the person (PEOPLE).
    fn ent_of(d: Domain, ep: &Episode, e: usize) -> usize {
        let (names, suf) = slot_entities(d);
        let hits: Vec<usize> = ep.changes.iter().filter(|(ev, _)| *ev == e)
            .filter_map(|(_, k)| names.iter().position(|n| suf.iter().any(|s| format!("{n}{s}") == *k))).collect();
        assert_eq!(hits.len(), 1, "event {e}: one changing entity");
        hits[0]
    }

    fn co1_units(split: Split, level: usize, refs: Option<f32>) -> Vec<Unit> {
        build_split_r(&[Domain::People, Domain::Inventory], 500, &[40, 60, 80], 3, split, level, Some(&test_wordings()), refs)
    }

    /// With the option off (None, or probability 0) every level and split is byte-identical to the pinned pre-CO-1 episodes.
    #[test]
    fn co1_refs_off_is_byte_identical() {
        let h = |split: Split, level: usize, refs: Option<f32>| (0..3u64).fold(0u64, |a, seed| a.wrapping_mul(0x100000001b3) ^ unit_hash(&build_split_r(&DOMAINS, 8, &[40, 60, 80], seed, split, level, None, refs)));
        for refs in [None, Some(0.0)] {
            assert_eq!(h(Split::Train, 0, refs), PIN_TRAIN_0);
            assert_eq!(h(Split::Train, 1, refs), PIN_TRAIN_1);
            assert_eq!(h(Split::Test, 0, refs), PIN_TEST_0);
            assert_eq!(h(Split::Test, 1, refs), PIN_TEST_1);
        }
        let w = test_wordings();
        let doms = [Domain::People, Domain::Inventory];
        let base = unit_hash(&build_split_w(&doms, 8, &[40, 60, 80], 1, Split::Train, 2, Some(&w)));
        for refs in [None, Some(0.0)] { assert_eq!(unit_hash(&build_split_r(&doms, 8, &[40, 60, 80], 1, Split::Train, 2, Some(&w), refs)), base); }
        for u in build_split_r(&DOMAINS, 6, &[40, 60, 80], 1, Split::Train, 1, None, None) { assert!(u.refs.is_empty()); }
        for u in build_split_r(&DOMAINS, 6, &[40, 60, 80], 1, Split::Train, 1, None, Some(0.0)) {
            assert!(u.refs.iter().all(|r| r.is_none()));
            if u.domain != Domain::Files { assert_eq!(u.refs.len(), u.ep.chunks[1..].iter().map(|c| c.len()).sum::<usize>()); }
        }
    }

    #[test]
    fn co1_reference_lines() {
        let doms = [Domain::People, Domain::Inventory];
        let mut seen: std::collections::BTreeSet<(bool, usize, usize)> = Default::default();
        for (split, level) in [(Split::Train, 1), (Split::Train, 2), (Split::Test, 0)] {
            let (off, on) = (co1_units(split, level, None), co1_units(split, level, Some(0.3)));
            let (mut cand, mut hit, mut pron, mut desc) = (0usize, 0usize, 0usize, 0usize);
            for (a, b) in off.iter().zip(&on) {
                let (x, y) = (&a.ep, &b.ep);
                // the world is untouched
                assert_eq!((&x.changes, &x.change_values, &x.state, &x.chunks[0]), (&y.changes, &y.change_values, &y.state, &y.chunks[0]));
                assert_eq!(format!("{:?}", x.questions), format!("{:?}", y.questions));
                let (lo, ln): (Vec<&String>, Vec<&String>) = (x.chunks[1..].iter().flatten().collect(), y.chunks[1..].iter().flatten().collect());
                assert_eq!(lo.len(), ln.len());
                assert_eq!(b.refs.len(), ln.len());
                let (names, _) = slot_entities(b.domain);
                let mut pron_of: std::collections::BTreeMap<usize, String> = Default::default();
                for e in 0..ln.len() {
                    let is_cand = e > 0 && ent_of(b.domain, y, e) == ent_of(b.domain, y, e - 1);
                    cand += is_cand as usize;
                    match &b.refs[e] {
                        None => assert_eq!(lo[e], ln[e], "a non-reference line is the unchanged line"),
                        Some(r) => {
                            hit += 1;
                            assert!(is_cand, "a reference only after a line of the same entity");
                            assert_eq!(r.entity, ent_of(b.domain, y, e));
                            assert_ne!(lo[e], ln[e]);
                            assert!(find_word(ln[e], names[r.entity]).is_none(), "{}: still names its entity", ln[e]);
                            let obj = match r.expr.as_str() { "she" => "her", "he" => "him", "they" => "them", x => x };
                            assert!(ln[e].to_lowercase().contains(&r.expr) || ln[e].to_lowercase().contains(obj), "{}: lacks {}", ln[e], r.expr);
                            assert!(!is_heldout_form(ln[e]) && !ln[e].contains("->"));
                            // own split's templates only
                            let (own, other): (Vec<&str>, Vec<&str>) = match split {
                                Split::Train => (R_TRAIN.iter().flatten().copied().collect(), R_TEST.iter().flatten().copied().collect()),
                                Split::Test => (R_TEST.iter().flatten().copied().collect(), R_TRAIN.iter().flatten().copied().collect()),
                            };
                            assert!(own.iter().any(|t| matches(t, ln[e])), "{}", ln[e]);
                            assert!(!other.iter().any(|t| matches(t, ln[e])), "{} matches the other split's template", ln[e]);
                            for (ty, ts) in (match split { Split::Train => R_TRAIN.iter().map(|t| t.to_vec()).collect::<Vec<_>>(), Split::Test => R_TEST.iter().map(|t| t.to_vec()).collect() }).iter().enumerate() {
                                for (ti, t) in ts.iter().enumerate() { if matches(t, ln[e]) && (ty < 2) == (b.domain == Domain::Inventory) { seen.insert((split == Split::Train, ty, ti)); } }
                            }
                            if r.pronoun { pron += 1 } else { desc += 1 }
                            match b.domain {
                                Domain::People => {
                                    assert!(["she", "he", "they", "the same person"].contains(&r.expr.as_str()));
                                    if r.pronoun { assert_eq!(pron_of.entry(r.entity).or_insert(r.expr.clone()), &r.expr, "one pronoun per person per unit"); }
                                }
                                _ => assert!(["it", "that one"].contains(&r.expr.as_str())),
                            }
                        }
                    }
                }
            }
            let rate = hit as f32 / cand as f32;
            assert!((0.25..=0.35).contains(&rate), "{split:?}: {hit}/{cand} candidate lines are references");
            assert!(pron > desc && desc * 100 > 10 * (pron + desc), "pronoun {pron} description {desc}");
            for d in [Domain::People, Domain::Inventory] {
                let (mut p, mut q) = (0usize, 0usize);
                for u in on.iter().filter(|u| u.domain == d) { for r in u.refs.iter().flatten() { if r.pronoun { p += 1 } else { q += 1 } } }
                assert!(q * 100 > 15 * (p + q) && q * 100 < 35 * (p + q), "{split:?} {d:?}: description share {q}/{}", p + q);
            }
        }
        // all 6 Train and 2 Test templates of every one of the five event types occur
        for ty in 0..5 { for ti in 0..6 { assert!(seen.contains(&(true, ty, ti)), "Train ({ty}, {ti}) never drawn"); } for ti in 0..2 { assert!(seen.contains(&(false, ty, ti)), "Test ({ty}, {ti}) never drawn"); } }
    }

    #[test]
    fn co1_reference_templates_are_well_formed_and_distinct() {
        let tr: std::collections::BTreeSet<Vec<String>> = R_TRAIN.iter().flatten().flat_map(|t| trigrams(t)).collect();
        for (ty, (name, _, _, slots)) in event_types().iter().enumerate() {
            let mut all: Vec<&str> = R_TRAIN[ty].to_vec();
            all.extend(R_TEST[ty]);
            assert_eq!(all.iter().collect::<std::collections::BTreeSet<_>>().len(), 8, "{name}: duplicate reference template");
            for t in &all {
                assert!(t.matches("{R}").count() + t.matches("{O}").count() == 1, "{name}: {t:?} needs exactly one reference slot");
                for sl in ["{P}", "{I}"] { assert!(!t.contains(sl), "{name}: {t:?} names its entity"); }
                // only slots of the type (the entity slot is replaced by {R} / {O})
                let mut rest = t.to_string();
                for sl in slots.iter().copied().chain(["{R}", "{O}"]) { rest = rest.replace(sl, ""); }
                assert!(!rest.contains('{'), "{name}: {t:?} has a foreign slot");
                assert!(t.ends_with('.') && !t.contains("->") && !t.starts_with("Log:"));
                assert!(!t.starts_with("{R}") && !t.starts_with("{O}"), "{t:?}: reference at the start (capitalisation)");
                assert!(!t.contains("'s"), "{t:?}: possessive");
            }
            // Test wording is distinct: no 3-word run shared with any Train reference template
            for t in &R_TEST[ty] { assert!(trigrams(t).intersection(&tr).next().is_none(), "{name}: Test {t:?} shares {:?} with a Train reference template", trigrams(t).intersection(&tr).next()); }
        }
    }

    /// Reference-on episodes are pinned (hash taken at the first run on this code; recompute on a toolchain change only).
    #[test]
    fn co1_reference_episodes_are_pinned() {
        let doms = [Domain::People, Domain::Inventory];
        let w = test_wordings();
        let h = |split: Split, level: usize| (0..3u64).fold(0u64, |a, seed| a.wrapping_mul(0x100000001b3) ^ unit_hash(&build_split_r(&doms, 8, &[40, 60, 80], seed, split, level, Some(&w), Some(0.3))));
        let lines = |split: Split, level: usize| -> u64 {
            let mut x: u64 = 0xcbf29ce484222325;
            for seed in 0..3u64 { for u in build_split_r(&doms, 8, &[40, 60, 80], seed, split, level, Some(&w), Some(0.3)) { for b in format!("{:?}", u.refs).bytes() { x = (x ^ b as u64).wrapping_mul(0x100000001b3); } } }
            x
        };
        assert_eq!((h(Split::Train, 1), h(Split::Train, 2), h(Split::Test, 0)), PIN_CO1_EPISODES, "{:#x} {:#x} {:#x}", h(Split::Train, 1), h(Split::Train, 2), h(Split::Test, 0));
        assert_eq!((lines(Split::Train, 1), lines(Split::Train, 2), lines(Split::Test, 0)), PIN_CO1_REFS, "{:#x} {:#x} {:#x}", lines(Split::Train, 1), lines(Split::Train, 2), lines(Split::Test, 0));
    }
    const PIN_CO1_EPISODES: (u64, u64, u64) = (18255216371468333627, 2989116734138564814, 2589258553006387107);
    const PIN_CO1_REFS: (u64, u64, u64) = (9275033371702352230, 9275033371702352230, 9275033371702352230);

    // ── VAR-2 variety (level 2)

    /// 25 synthetic generated wordings per INVENTORY event type (distinct words per k, no Test trigram).
    fn test_wordings() -> Wordings {
        Wordings {
            mv: (0..25).map(|k| format!("{{A}} delivered the {{I}} from {{F}} into {{T}} during round {k}.")).collect(),
            discard: (0..25).map(|k| format!("{{A}} sent the {{I}} to the landfill during round {k}.")).collect(),
        }
    }

    #[test]
    fn var2_wordings_validate_and_vetoes_fire() {
        let w = test_wordings();
        w.validate().unwrap();
        let bad = |f: &dyn Fn(&mut Wordings)| { let mut x = w.clone(); f(&mut x); x.validate().is_err() };
        assert!(bad(&|x| x.mv[0] = "{A} moved the {I} from {F}.".into()), "missing slot");
        assert!(bad(&|x| x.mv[0] = "{A} delivered the {I} {I} from {F} into {T} please.".into()), "slot twice");
        assert!(bad(&|x| x.mv[0] = "{A} delivered the {I} from {F} into {T} {X} ok.".into()), "foreign slot");
        assert!(bad(&|x| x.discard[0] = "{A} bin {I}".into()), "too short");
        assert!(bad(&|x| x.discard[0] = format!("{{A}} sent the {{I}} to the landfill {}.", "far ".repeat(40))), "too long");
        assert!(bad(&|x| x.mv[0] = "{A} takes the {I} out of {F} and drops it in {T}.".into()), "Test trigram");
        assert!(bad(&|x| x.discard[0] = "{A}: gets rid of the {I} now and again.".into()), "Test trigram (gets rid of)");
        assert!(bad(&|x| x.mv[1] = x.mv[0].to_uppercase().replace("{A}", "{A}").replace("{I}", "{I}").replace("{F}", "{F}").replace("{T}", "{T}")), "duplicate after case");
        assert!(bad(&|x| x.discard[0] = "{A} sent the {I} -> landfill during round 99.".into()), "arrow");
        assert!(bad(&|x| x.discard[0] = "Log: {A} sent the {I} to a landfill during round 98.".into()), "Log: prefix");
    }

    #[test]
    fn var2_level2_same_worlds_people_as_level1_test_ignores() {
        let w = test_wordings();
        let doms = [Domain::People, Domain::Inventory];
        let l1 = build_split_v(&doms, 150, &[40, 60, 80], 1, Split::Train, 1);
        let l2 = build_split_w(&doms, 150, &[40, 60, 80], 1, Split::Train, 2, Some(&w));
        let (mut inv_lines, mut gen_lines) = (0usize, 0usize);
        let mut used = vec![false; 50];
        for (a, b) in l1.iter().zip(&l2) {
            assert_eq!((a.seed, a.n_events, a.index), (b.seed, b.n_events, b.index));
            assert_eq!((&a.ep.changes, &a.ep.change_values, &a.ep.state), (&b.ep.changes, &b.ep.change_values, &b.ep.state));
            assert_eq!(a.ep.chunks[0], b.ep.chunks[0]);
            for (p, q) in a.ep.questions.iter().zip(&b.ep.questions) { assert_eq!(format!("{p:?}"), format!("{q:?}")); }
            if a.domain == Domain::People { assert_eq!(format!("{:?}", a.ep), format!("{:?}", b.ep), "PEOPLE at level 2 renders as level 1"); continue; }
            for l in b.ep.chunks[1..].iter().flatten() {
                inv_lines += 1;
                assert!(!(l.contains("->") || l.starts_with("Log:")), "held-out cue in Train: {l}");
                let hit: Vec<usize> = w.mv.iter().chain(&w.discard).enumerate().filter(|(_, t)| matches(t, l)).map(|(i, _)| i).collect();
                if !hit.is_empty() { gen_lines += 1; for i in hit { used[i] = true; } }
                else { let (t, wi) = classify(l); assert!(t < 2 && wi != 3, "{l}"); }
            }
        }
        // 25 of 37 wordings per type are generated: about two thirds of the lines.
        assert!(gen_lines * 100 > 50 * inv_lines && gen_lines * 100 < 80 * inv_lines, "{gen_lines}/{inv_lines}");
        assert!(used.iter().all(|&u| u), "every generated wording is drawn");
        // Test ignores level 2, and levels 0 / 1 ignore the wordings.
        assert_eq!(unit_hash(&build_split_w(&doms, 8, &[40, 60, 80], 0, Split::Test, 2, Some(&w))), 0x5136d7955b814cb2);
        assert_eq!(unit_hash(&build_split_w(&doms, 8, &[40, 60, 80], 1, Split::Train, 1, Some(&w))), unit_hash(&build_split_v(&doms, 8, &[40, 60, 80], 1, Split::Train, 1)));
        // FILES is level 0 at any level.
        for seed in 0..5u64 { assert_eq!(format!("{:?}", episode_w(Domain::Files, seed, 60, Split::Train, 2, Some(&w))), format!("{:?}", episode(Domain::Files, seed, 60, Split::Train))); }
    }

    #[test]
    fn var2_heldout_form_is_template_index_3() {
        let doms = [Domain::People, Domain::Inventory];
        let (mut held, mut train) = (0, 0);
        for split in [Split::Train, Split::Test] { for u in build_split_v(&doms, 40, &[40, 60, 80], 0, split, 1) { for l in u.ep.chunks[1..].iter().flatten() {
            let (_, wi) = classify(l);
            assert_eq!(is_heldout_form(l), wi == 3, "{l}");
            if wi == 3 { held += 1 } else { train += 1 }
        } } }
        assert!(held > 100 && train > held);
    }

    #[test]
    #[should_panic(expected = "generated wordings")]
    fn var2_level2_without_wordings_panics() { let _ = build_split_v(&[Domain::Inventory], 2, &[40], 1, Split::Train, 2); }

    // ── RW-3c variety (level 1)

    use crate::slots::find_word;

    fn names_in(d: Domain) -> Vec<&'static str> {
        match d {
            Domain::People => PEOPLE.iter().chain(PLACES.iter()).copied().collect(),
            _ => ITEMS.iter().chain(ACTORS.iter()).chain(CONTAINERS.iter()).copied().collect(),
        }
    }
    fn mentions(d: Domain, line: &str) -> Vec<&'static str> {
        let mut v: Vec<&'static str> = names_in(d).into_iter().filter(|n| find_word(line, n).is_some()).collect();
        v.sort();
        v
    }
    fn train_pair(seed: u64, n: usize) -> Vec<(Unit, Unit)> {
        let doms = [Domain::People, Domain::Inventory];
        build_split(&doms, n, &[40, 60, 80], seed, Split::Train).into_iter().zip(build_split_v(&doms, n, &[40, 60, 80], seed, Split::Train, 1)).collect()
    }

    #[test]
    fn variety_train_is_the_same_worlds() {
        let (mut differing, mut events) = (0usize, 0usize);
        for (a, b) in train_pair(1, 30) {
            let (x, y) = (&a.ep, &b.ep);
            assert_eq!((a.seed, a.n_events, a.index), (b.seed, b.n_events, b.index));
            assert_eq!(x.changes, y.changes);
            assert_eq!(x.change_values, y.change_values);
            assert_eq!(x.state, y.state);
            assert_eq!(x.chunks[0], y.chunks[0], "the opening is not an event");
            assert_eq!(x.questions.len(), y.questions.len());
            for (p, q) in x.questions.iter().zip(&y.questions) {
                assert_eq!(format!("{p:?}"), format!("{q:?}"), "questions, answers, last_event, value_events");
            }
            assert_eq!(x.chunks.len(), y.chunks.len());
            for (c, d) in x.chunks.iter().zip(&y.chunks) {
                assert_eq!(c.len(), d.len(), "same events per chunk");
                for (l, m) in c.iter().zip(d) { assert_eq!(mentions(a.domain, l), mentions(a.domain, m), "{l:?} vs {m:?}"); events += 1; differing += (l != m) as usize; }
            }
        }
        // Level 1 draws a training template 3/12 of the time, so about 3/4 of the lines change wording.
        assert!(differing * 100 > 60 * events, "{differing}/{events} lines differ");
    }

    /// Fragments of a template between its slots.
    fn frags(t: &str) -> Vec<String> {
        let mut out = vec![String::new()];
        let mut rest = t;
        while let Some(i) = rest.find('{') { out.last_mut().unwrap().push_str(&rest[..i]); out.push(String::new()); rest = &rest[i + 3..]; }
        out.last_mut().unwrap().push_str(rest);
        out
    }
    fn matches(t: &str, line: &str) -> bool {
        let f = frags(t);
        if !line.starts_with(f[0].as_str()) || !line.ends_with(f.last().unwrap().as_str()) || line.len() < f[0].len() + f.last().unwrap().len() { return false; }
        let mut at = f[0].len();
        let end = line.len() - f.last().unwrap().len();
        for m in &f[1..f.len() - 1] {
            match line[at..end].find(m.as_str()) { Some(i) => at += i + m.len(), None => return false }
        }
        at <= end || f.len() == 1
    }
    /// (event type index, wording index 0..4 existing, 4.. extras) of a line; exactly one match.
    fn classify(line: &str) -> (usize, usize) {
        let mut hits = Vec::new();
        for (ti, (_, ts, xs, _)) in event_types().iter().enumerate() {
            for (wi, t) in ts.iter().chain(xs.iter()).enumerate() { if matches(t, line) { hits.push((ti, wi)); } }
        }
        // A template with fewer literals can match another's line ("{P}: {F} -> {T}." vs "Org change: ..."):
        // the most specific match (most literal text) must be unique.
        let lit = |h: &(usize, usize)| { let (_, ts, xs, _) = event_types()[h.0]; frags(if h.1 < 4 { ts[h.1] } else { xs[h.1 - 4] }).concat().len() };
        let best = hits.iter().map(lit).max().expect(line);
        let top: Vec<(usize, usize)> = hits.iter().copied().filter(|h| lit(h) == best).collect();
        assert_eq!(top.len(), 1, "{line:?} matches {hits:?}");
        top[0]
    }

    #[test]
    fn variety_level1_draws_twelve_per_event_type() {
        let mut count = [[0usize; 13]; 5];
        for (_, b) in train_pair(1, 100) { for l in b.ep.chunks[1..].iter().flatten() { let (t, w) = classify(l); count[t][w] += 1; } }
        for (t, c) in count.iter().enumerate() {
            let total: usize = c.iter().sum();
            assert_eq!(c[3], 0, "type {t}: the held-out template is never drawn in Train");
            for (w, &n) in c.iter().enumerate().filter(|(w, _)| *w != 3) { assert!(n * 100 > 4 * total, "type {t} wording {w}: {n}/{total}"); }
        }
        // Level 0 Train: the three existing templates only. Test (any level): the four, no extras.
        let doms = [Domain::People, Domain::Inventory];
        let mut c0 = [[0usize; 13]; 5];
        for u in build_split(&doms, 30, &[40, 60, 80], 1, Split::Train) { for l in u.ep.chunks[1..].iter().flatten() { let (t, w) = classify(l); c0[t][w] += 1; } }
        assert!(c0.iter().all(|c| c[3] == 0 && c[4..].iter().all(|&n| n == 0) && c[..3].iter().all(|&n| n > 0)));
        for level in [0, 1] {
            let mut ct = [[0usize; 13]; 5];
            for u in build_split_v(&doms, 30, &[40, 60, 80], 0, Split::Test, level) { for l in u.ep.chunks[1..].iter().flatten() { let (t, w) = classify(l); ct[t][w] += 1; } }
            assert!(ct.iter().all(|c| c[4..].iter().all(|&n| n == 0) && c[..4].iter().all(|&n| n > 0)));
        }
    }

    /// Words of a wording, case-folded, edge punctuation stripped (braces kept); "->" drops out.
    fn words(t: &str) -> Vec<String> {
        t.split_whitespace().map(|w| w.trim_matches(|c: char| !c.is_alphanumeric() && c != '{' && c != '}').to_lowercase()).filter(|w| !w.is_empty()).collect()
    }
    /// Runs of 3 consecutive words, twice: slots kept as tokens (strict), and slots removed.
    fn trigrams(t: &str) -> std::collections::BTreeSet<Vec<String>> {
        let w = words(t);
        let nos: Vec<String> = w.iter().filter(|x| !x.starts_with('{')).cloned().collect();
        w.windows(3).chain(nos.windows(3)).map(|x| x.to_vec()).collect()
    }
    /// Slot order of a wording, e.g. "QPT".
    fn slot_order(t: &str) -> String {
        let mut v: Vec<(usize, char)> = t.match_indices('{').map(|(i, _)| (i, t.as_bytes()[i + 1] as char)).collect();
        v.sort();
        v.iter().map(|x| x.1).collect()
    }
    const CHANGE_LEX: [&str; 40] = ["moves", "moved", "carried", "went", "go", "goes", "left", "leaving", "transferred", "shifted", "taken", "taking", "brought", "set", "binned", "trash", "tossed", "disposed", "chucked", "threw", "trashed", "dumped", "gone", "arrived", "made", "walked", "swapped", "came", "travelled", "turned", "caught", "met", "dropped", "headed", "joined", "answers", "reassigned", "passed", "switched", "boss"];
    const CHANGE_LEX2: [&str; 6] = ["managing", "reports", "supervise", "works", "management", "reporting"];

    #[test]
    fn variety_extra_wording_rules() {
        let mut seen = std::collections::BTreeSet::new();
        for (name, ts, xs, slots) in event_types() {
            assert!(xs.len() >= 3 * 3, "{name}: at least 3n extras for n = 3 training templates");
            let held = ts[3];
            let hg = trigrams(held);
            for x in xs.iter() {
                for slot in slots { assert_eq!(x.matches(slot).count(), 1, "{name}: {x:?} must fill {slot} exactly once"); }
                assert_eq!(x.matches('{').count(), slots.len(), "{name}: {x:?} has a foreign slot");
                assert_ne!(x.to_lowercase(), held.to_lowercase(), "{name}: {x:?} is the held-out wording");
                assert!(trigrams(x).intersection(&hg).next().is_none(), "{name}: {x:?} shares a 3-word run with the held-out wording");
                assert!(!x.contains("->") && !x.starts_with("Log:") && !x.starts_with("Org change:") && !x.contains("Log:"), "{x:?}: held-out surface cue");
                assert!(!ts.contains(x) && seen.insert(*x), "{x:?} duplicate");
                assert!(!x.contains('—') && x.ends_with('.'));
                // Every PEOPLE / INVENTORY event type changes state, so every extra must assert a change.
                let w = words(x);
                assert!(w.iter().any(|a| CHANGE_LEX.contains(&a.as_str()) || CHANGE_LEX2.contains(&a.as_str())), "{name}: {x:?} asserts no change");
                // And none denies one.
                for n in ["not", "no", "never", "nobody", "n't", "without", "nor", "neither"] { assert!(!w.iter().any(|a| a == n), "{x:?}: {n}"); }
            }
            // Entity order varies across extras (and the existing templates).
            if slots.len() >= 2 {
                let orders: std::collections::BTreeSet<String> = xs.iter().map(|x| slot_order(x)).collect();
                assert!(orders.len() >= if slots.len() == 2 { 2 } else { 4 }, "{name}: orders {orders:?}");
            }
        }
        // Multi-entity PEOPLE events: the changing entity P is first in some extras, second in others (RULE-FIRST).
        for xs in [&X_JOIN, &X_MGR] {
            let first_q = xs.iter().filter(|x| x.find("{Q}") < x.find("{P}")).count();
            assert!((3..=6).contains(&first_q), "Q first in {first_q} of 9");
        }
        // The mention-only entity of a join (Q) is never the subject of a movement verb.
        let moves = ["moved", "went", "left", "came", "arrived", "headed", "walked", "turned", "travelled", "joined"];
        for x in X_JOIN.iter() {
            let after = &x[x.find("{Q}").unwrap() + 3..];
            let end = after.find('{').unwrap_or(after.len());
            assert!(!words(&after[..end]).iter().any(|w| moves.contains(&w.as_str())), "join extra {x:?} moves Q");
        }
        // Held-out wordings are untouched and the four-per-type layout stays.
        assert_eq!(T_GO[3], "{P}: {F} -> {T}.");
        assert_eq!(event_types().iter().map(|e| e.2.len()).sum::<usize>(), 45);
    }

    #[test]
    fn variety_level1_keeps_change_coverage_and_no_heldout_cues() {
        let (mut tot, mut hit) = (0usize, 0usize);
        for (a, b) in train_pair(1, 30) {
            let (names, suf) = slot_entities(b.domain);
            let lines: Vec<&String> = b.ep.chunks[1..].iter().flatten().collect();
            for l in &lines { assert!(!(l.contains("->") || l.starts_with("Log:") || l.starts_with("Org change:")), "heldout-template cue in a Train line: {l:?}"); }
            // every event logs at least one change (no event type of PEOPLE / INVENTORY is change-free)
            for e in 0..lines.len() { assert!(b.ep.changes.iter().any(|(ev, _)| *ev == e), "{:?} event {e} changes nothing", lines[e]); }
            // the entity-mention extraction of slots::extract (find_word over the entity list) finds every changing entity
            for (ev, key) in &b.ep.changes {
                let Some(ent) = names.iter().position(|n| suf.iter().any(|s| format!("{n}{s}") == *key)) else { continue };
                tot += 1;
                hit += find_word(lines[*ev], names[ent]).is_some() as usize;
            }
            // join: exactly one key changes (the mention-only entity Q does not)
            for (e, l) in lines.iter().enumerate() {
                if a.domain == Domain::People && matches(T_JOIN[0], l) | X_JOIN.iter().any(|x| matches(x, l)) | matches(T_JOIN[1], l) | matches(T_JOIN[2], l) { assert_eq!(b.ep.changes.iter().filter(|(ev, _)| *ev == e).count(), 1, "{l:?}"); }
            }
        }
        assert!(tot > 1000);
        assert_eq!(hit, tot, "change coverage at level 1");
    }

    #[test]
    fn last_event_names_the_asked_entity() {
        for split in [Split::Train, Split::Test] { for d in [Domain::People, Domain::Inventory] { for seed in 0..20u64 {
            let ep = episode(d, seed, 60, split);
            let events: Vec<&String> = ep.chunks[1..].iter().flatten().collect();
            for q in &ep.questions {
                let Some(e) = q.last_event else {
                    assert!(matches!(q.age, Age::Untouched) || !matches!(q.kind, "where" | "manager" | "in"), "{q:?}");
                    continue;
                };
                assert!(!matches!(q.age, Age::Untouched));
                // The entity is the question's subject: a person's name, or "the {item}".
                let subject = match d {
                    Domain::People => PEOPLE.iter().find(|p| q.text.contains(*p)).unwrap().to_string(),
                    _ => ITEMS.iter().filter_map(|i| q.text.find(&format!("the {i}")).map(|at| (at, i))).min().unwrap().1.to_string(),
                };
                assert!(events[e].contains(&subject), "event {e} {:?} does not name {subject} ({})", events[e], q.text);
                assert!(q.value_events.contains(&e) && q.value_events.iter().all(|&v| v <= e), "{q:?}");
            }
        } } }
    }
}

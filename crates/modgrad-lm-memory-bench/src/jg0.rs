//! JG-0 worlds and renderings (docs/design/jepa-cmm.md §2, §3.1): two
//! synthetic people with the same three relations (different values, days
//! and places), rendered with independently sampled wording. Task-specific
//! by design; the SDK pieces it feeds (`modgrad_ctm::cmm::lejepa`) are not.
//!
//! - Relations and values: S1's five (`bin/s1_forgetting.rs`, `RELS`),
//!   copied here because a binary's constants cannot be imported. The test
//!   `relations_are_s1s` pins the values.
//! - Days and places: E8's (`timeline::DAYS`, `timeline::PLACES`).
//! - Names: `bench::synthetic_name`, split into disjoint train and held-out
//!   pools by [`name_is_heldout`] (a fixed hash of the name; ~1/4 held out).
//! - Templates: 6 per relation (first 4 train, last 2 held out), 4 stamps
//!   (3 + 1), 4 narrator frames (3 + 1), 4 questions per attribute (2 + 2).
//!   Facts refer to their person by pronoun ("they"/"their"); the name is
//!   stated once, in the person's stamp sentence, and fillers sit only at
//!   person-block boundaries, so the pronoun always binds to the person
//!   just introduced.
//! - Feelings (§2.1, amendment 2026-11-03): one of 4 per person (the two
//!   always differ), never named; shown by one of 8 label-free
//!   descriptions (6 train, 2 held out) appended to the person's stamp
//!   ("…, and they {description}."). Labels are answer classes only.
//! - Filler: `bench::TRAIN_FILLER` minus every sentence that contains a
//!   field value ([`filler`]): "The new chairs arrived on Monday." states a
//!   day, which would break "every field exactly once" (spec issue, see the
//!   JG-0 build report).

#[cfg(test)]
use std::ops::Range;

use modgrad_compute::neuron::{mix_seed, SimpleRng};
use modgrad_ctm::cmm::Views;

use crate::bench::{synthetic_name, TRAIN_FILLER};
use crate::timeline::{DAYS, PLACES};

/// One relation: S1's value list, 6 fact templates (`{V}` = value; first
/// [`FACT_TRAIN`] train), 4 questions (`{N}` = name; first [`Q_TRAIN`] train).
pub struct Rel {
    pub name: &'static str,
    pub values: [&'static str; 10],
    pub facts: [&'static str; 6],
    pub questions: [&'static str; 4],
}

pub const FACT_TRAIN: usize = 4;
pub const STAMP_TRAIN: usize = 3;
pub const FRAME_TRAIN: usize = 3;
pub const Q_TRAIN: usize = 2;

pub const RELS: [Rel; 5] = [
    Rel { name: "cat", values: ["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"],
        facts: ["Their cat is called {V}.", "They have a cat named {V}.", "{V} is the name of their cat.", "They own a cat called {V}.",
                "The cat they look after answers to {V}.", "Their pet cat goes by {V}."],
        questions: ["What is {N}'s cat called?", "What is the name of {N}'s cat?", "Which name does {N}'s cat have?", "Tell me what {N} calls their cat."] },
    Rel { name: "job", values: ["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"],
        facts: ["They work as a {V}.", "By trade they are a {V}.", "They earn a living as a {V}.", "Professionally, they are a {V}.",
                "They have a job as a {V}.", "For work, they are employed as a {V}."],
        questions: ["What does {N} do for a living?", "What is {N}'s job?", "Which profession does {N} have?", "How does {N} earn money?"] },
    Rel { name: "city", values: ["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"],
        facts: ["They live in {V}.", "Their city is {V}.", "They are based in {V}.", "{V} is where they live.",
                "They reside in {V}.", "Their address is in {V}."],
        questions: ["Which city does {N} live in?", "Where does {N} live?", "In what city is {N} based?", "What is {N}'s city?"] },
    Rel { name: "car", values: ["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"],
        facts: ["They drive a {V}.", "Their car is a {V}.", "They get around in a {V}.", "A {V} is what they drive.",
                "Their vehicle is a {V}.", "The car they drive is a {V}."],
        questions: ["What make of car does {N} drive?", "What car does {N} drive?", "Which car brand does {N} own?", "What is {N}'s car?"] },
    Rel { name: "instrument", values: ["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"],
        facts: ["They play the {V}.", "Their instrument is the {V}.", "They practise the {V} a lot.", "The {V} is the instrument they play.",
                "They are learning the {V}.", "In a band they would play the {V}."],
        questions: ["Which instrument does {N} play?", "What does {N} play?", "Which musical instrument does {N} play?", "What is {N}'s instrument?"] },
];

/// Stamp sentences: `{N}` name, `{D}` day, `{L}` place (first 3 train).
pub const STAMPS: [&str; 4] = [
    "On {D}, I met {N} {L}.",
    "I met {N} {L} on {D}.",
    "{N} and I talked {L} on {D}.",
    "It was {D} when I ran into {N} {L}.",
];

/// Narrator frames (first 3 train). The empty frame is "plain" (no sentence).
pub const FRAMES: [&str; 4] = ["Notes:", "My friend told me this.", "", "Dear diary, here is what happened."];

/// Feeling labels: answer classes only, never in writer text.
pub const FEELINGS: [&str; 4] = ["pleased", "worried", "annoyed", "relieved"];
/// Stems that must never occur in any text the writer reads.
pub const FEELING_STEMS: [&str; 5] = ["pleas", "worr", "annoy", "reliev", "relief"];
pub const FEEL_TRAIN: usize = 6;
/// Label-free descriptions per feeling (first [`FEEL_TRAIN`] train). Each is
/// the predicate of "they …" appended to the stamp sentence.
pub const FEELING_DESCS: [[&str; 8]; 4] = [
    ["were beaming the whole time", "said it had made their day", "kept grinning and laughing", "were glowing and thanked me twice",
     "could not stop smiling", "called it a wonderful surprise",
     "hummed a cheerful tune", "looked bright and happy all evening"],
    ["kept checking the time and barely touched the coffee", "chewed on a fingernail throughout", "asked twice whether everything would be fine",
     "glanced at the door again and again", "spoke in a tense, hushed voice", "could not sit still for long",
     "fidgeted with a napkin, frowning", "had dark circles and a nervous stare"],
    ["rolled their eyes more than once", "complained about the slow service", "sighed loudly and crossed their arms",
     "snapped at the waiter", "tapped the table impatiently", "muttered under their breath",
     "grumbled that nothing went right", "glared at everyone with a scowl"],
    ["let out a long breath and relaxed", "said a weight had been lifted", "finally looked calm again",
     "dropped their shoulders and smiled softly", "mentioned the worst was over", "seemed light and unburdened",
     "admitted the trouble had passed", "breathed easier now that it had ended"],
];
pub const FEELING_QUESTIONS: [&str; 4] = ["How did {N} feel when you met?", "What mood was {N} in when you met?",
    "How was {N} feeling at your meeting?", "In what state of mind did you find {N}?"];

pub const DAY_QUESTIONS: [&str; 4] = ["On which day did I meet {N}?", "What day did I meet {N}?", "When did I meet {N}?", "Which day of the week did I see {N}?"];
pub const PLACE_QUESTIONS: [&str; 4] = ["Where did I meet {N}?", "In which place did I meet {N}?", "Where did I run into {N}?", "At which location did I see {N}?"];

// ---- VAR-1 (docs/design/var1-phrasing-variety.md): extra training-only wordings ----
//
// The arrays above are never changed. Extras live in their own arrays and are
// used only when a variety level asks for them, and only by `Split::Train`
// renderings and questions. An extra is addressed by an index past the end of
// the existing array (`existing_len + k`), so `Sentence::template`/`desc` and
// `Question::template` of an extra never collide with an existing index.
// `Split::HeldOut` and level 0 are exactly the code that came before.

/// Highest variety level.
pub const MAX_VARIETY: usize = 2;

/// Extras in use at level 1 and level 2, per piece.
pub const X_FACT: [usize; 2] = [6, 12];
pub const X_STAMP: [usize; 2] = [4, 9];
pub const X_DESC: [usize; 2] = [5, 10];
pub const X_QUESTION: [usize; 2] = [2, 4];
pub const X_FRAME: [usize; 2] = [2, 3];

/// Extra fact templates per relation (`{V}` = value; "They/Their", no name).
pub const FACTS_EXTRA: [[&str; 12]; 5] = [
    // cat
    ["A cat called {V} lives with them.", "They share their home with a cat named {V}.", "{V} is their cat.",
     "They keep a cat, and its name is {V}.", "Their cat answers to the name {V}.", "They adopted a cat and named it {V}.",
     "The name of their cat is {V}.", "They are the owner of a cat called {V}.", "Their cat is a pet named {V}.",
     "They have a cat, and it is called {V}.", "Everyone calls their cat {V}.", "They keep a cat whose name is {V}."],
    // job
    ["They make their living as a {V}.", "Their line of work is that of a {V}.", "They are a {V} by profession.",
     "These days they work as a {V}.", "They have been a {V} for years.", "If you ask what they do, they are a {V}.",
     "Their career is as a {V}.", "They spend their days working as a {V}.", "A {V} is what they are.",
     "They do the work of a {V}.", "They are, by occupation, a {V}.", "People know them as a {V}."],
    // city
    ["They call {V} home.", "Home for them is {V}.", "They have settled in {V}.",
     "They are residents of {V}.", "{V} is where they make their home.", "They currently stay in {V}.",
     "They moved to {V} a while ago.", "If you visit them, you go to {V}.", "Their home is in the city of {V}.",
     "They have lived in {V} for years.", "They make their home in {V}.", "{V} is their current home."],
    // car
    ["They own a {V}.", "They are the owner of a {V}.", "They commute in a {V}.",
     "They have a {V} parked outside their home.", "Their ride is a {V}.", "They travel around in a {V}.",
     "On the road, they are in a {V}.", "They go everywhere in a {V}.", "A {V} sits in their driveway.",
     "They are the proud owner of a {V}.", "They have a {V} for getting around.", "They use a {V} to get to work."],
    // instrument
    ["They take lessons on the {V}.", "Music for them means the {V}.", "They are good at the {V}.",
     "The {V} is what they like to play.", "Most evenings they pick up the {V}.", "They have played the {V} since they were young.",
     "Their favourite instrument is the {V}.", "On most days they play the {V}.", "They can play the {V} well.",
     "They spend free time on the {V}.", "They are fond of the {V}, which they play.", "They play the {V} each day."],
];

/// Extra stamp templates (`{N}`, `{D}`, `{L}` each once, ending in a period),
/// in varied orders of name, day and place (the training stamps and the one
/// held-out stamp put the day first or the name first).
pub const STAMPS_EXTRA: [&str; 9] = [
    "On {D}, {L}, I bumped into {N}.",
    "{N} dropped by on {D} while I was {L}.",
    "I was {L} on {D} when {N} turned up.",
    "{D} was the day I sat down with {N} {L}.",
    "{N} and I caught up {L} on {D}.",
    "While I was {L}, {N} stopped in on {D}.",
    "I got together with {N} on {D}, {L}.",
    "On {D} I sat down {L} with {N}.",
    "I spent a while {L} with {N} on {D}.",
];

/// Extra narrator frames (no slots, never empty).
pub const FRAMES_EXTRA: [&str; 3] = ["Something I want to remember:", "A quick note for myself.", "This is how I recall it."];

/// Extra label-free feeling descriptions (behaviour predicates of "they …").
pub const FEELING_DESCS_EXTRA: [[&str; 10]; 4] = [
    ["laughed out loud at every little thing", "thanked me warmly for coming", "bounced along the pavement with a wide grin",
     "kept telling jokes and clapping their hands", "waved goodbye and said it was the best day in weeks",
     "hugged me and could hardly wait to meet again", "gave a big laugh and ordered a round for the table",
     "danced a little on the spot", "chatted nonstop and offered to pay for everything", "cheered when I arrived and held the door open"],
    ["bit their lip and kept looking at their phone", "paced up and down the room", "kept asking me if anything could go wrong",
     "gripped the edge of the seat", "jumped at every sound from the street", "left half the food on the plate and watched the clock",
     "rubbed their hands together and shifted in the chair", "stayed up all night going over the details",
     "twisted a ring around their finger", "talked fast and kept losing the thread"],
    ["folded their arms and stared at the ceiling", "found fault in the food", "let out a groan and pushed the plate away",
     "shook their head and refused to join in", "slammed the menu down on the table", "kept interrupting and shouted over the others",
     "huffed and said it was a waste of time", "stomped off early, shutting the door hard",
     "dismissed each suggestion in a sharp tone", "kicked at the chair and stayed silent"],
    ["laughed shakily and sat back in the chair", "thanked me for listening and sat back", "stretched out and rolled their shoulders",
     "ordered a drink and finally ate a proper meal", "said it was all sorted out at last", "wiped their forehead and gave a tired smile",
     "let their hands rest on the table", "slowed down and started chatting again",
     "sank into the sofa and closed their eyes for a moment", "told me everything had worked out in the end"],
];

/// Extra question wordings per attribute kind (`{N}` once): the 5 relations
/// in `RELS` order, then day, place, feeling (kind indices 0..8).
pub const QUESTIONS_EXTRA: [[&str; 4]; 8] = [
    ["How is {N}'s cat named?", "{N} owns a cat, so what is its name?", "What name does the cat belonging to {N} go by?", "Can you tell me the name of the cat {N} owns?"],
    ["What line of work is {N} in?", "What occupation does {N} have?", "What kind of work does {N} do?", "How does {N} make a living?"],
    ["Which city is home to {N}?", "Where is {N} living these days?", "What city can I find {N} in?", "Where would I go to visit {N}?"],
    ["What does {N} drive to get around?", "Which vehicle does {N} have?", "What type of car is {N} driving?", "What kind of car does {N} use?"],
    ["What instrument does {N} practise?", "Which instrument is {N} known for playing?", "What does {N} make music on?", "What instrument can {N} play?"],
    ["Which weekday was it when I met {N}?", "On what day was my meeting with {N}?", "I met {N} on which day?", "Can you tell me which day I met {N}?"],
    ["Where was I when I met {N}?", "At what spot did I meet {N}?", "Which place did I meet {N} in?", "Can you say where I met {N}?"],
    ["What was {N}'s mood like when we met?", "How did {N} seem when we met?", "How would you describe {N}'s mood at the time?", "What was {N} like emotionally when I saw them?"],
];

/// Number of extras a level uses, given the (level 1, level 2) counts.
fn n_extra(level: usize, counts: [usize; 2]) -> usize {
    assert!(level <= MAX_VARIETY, "variety level {level} > {MAX_VARIETY}");
    match level { 0 => 0, 1 => counts[0], _ => counts[1] }
}

/// Template index for one draw: `Train` draws uniformly from the `n_train`
/// existing training templates plus `extras` extras (an extra `k` is index
/// `n_all + k`); `HeldOut` draws from the held-out part of the existing
/// `n_all`. With `extras == 0` this is the original single `rng.below` draw.
fn draw_template(rng: &mut SimpleRng, split: Split, n_train: usize, n_all: usize, extras: usize) -> usize {
    match split {
        Split::HeldOut => n_train + rng.below(n_all - n_train),
        Split::Train => { let u = rng.below(n_train + extras); if u < n_train { u } else { n_all + (u - n_train) } }
    }
}

/// Fact template `t` of relation `rel` (existing index, or `6 + k` for extra `k`).
pub fn fact_template(rel: usize, t: usize) -> &'static str {
    if t < 6 { RELS[rel].facts[t] } else { FACTS_EXTRA[rel][t - 6] }
}
/// Stamp template `t` (existing index, or `4 + k`).
pub fn stamp_template(t: usize) -> &'static str {
    if t < STAMPS.len() { STAMPS[t] } else { STAMPS_EXTRA[t - STAMPS.len()] }
}
/// Narrator frame `f` (existing index, or `4 + k`).
pub fn frame_text(f: usize) -> &'static str {
    if f < FRAMES.len() { FRAMES[f] } else { FRAMES_EXTRA[f - FRAMES.len()] }
}
/// Feeling description `d` of feeling `feel` (existing index, or `8 + k`).
pub fn desc_text(feel: usize, d: usize) -> &'static str {
    if d < 8 { FEELING_DESCS[feel][d] } else { FEELING_DESCS_EXTRA[feel][d - 8] }
}
/// Question template `t` of attribute kind `kind` (existing index, or `4 + k`).
pub fn question_template(kind: usize, t: usize) -> &'static str {
    if t >= 4 { return QUESTIONS_EXTRA[kind][t - 4]; }
    match kind { k if k < 5 => RELS[k].questions[t], DAY_KIND => DAY_QUESTIONS[t], PLACE_KIND => PLACE_QUESTIONS[t], _ => FEELING_QUESTIONS[t] }
}

/// Answer classes, one shared space: relation `k` at `10k..10k+10`, days at
/// 50..56, places at 56..60, feelings at 60..64.
pub const N_CLASSES: usize = 64;
pub const DAY_KIND: usize = 5;
pub const PLACE_KIND: usize = 6;
pub const FEEL_KIND: usize = 7;
/// Attribute kinds: the 5 relations, day, place, feeling.
pub const N_KINDS: usize = 8;
/// Attributes asked per person: 3 relation slots, day, place, feeling.
pub const N_ATTRS: usize = 6;

pub fn kind_name(kind: usize) -> &'static str {
    match kind { k if k < 5 => RELS[k].name, DAY_KIND => "day", PLACE_KIND => "place", _ => "feeling" }
}
/// `(class offset, number of classes)` of an attribute kind.
pub fn kind_classes(kind: usize) -> (usize, usize) {
    match kind { k if k < 5 => (10 * k, 10), DAY_KIND => (50, DAYS.len()), PLACE_KIND => (56, PLACES.len()), _ => (60, FEELINGS.len()) }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Split { Train, HeldOut }

#[cfg(test)]
fn part(split: Split, n_train: usize, n: usize) -> Range<usize> {
    match split { Split::Train => 0..n_train, Split::HeldOut => n_train..n }
}

/// Held-out name pool membership (fixed FNV-1a hash; ~1/4 of names).
pub fn name_is_heldout(name: &str) -> bool {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in name.bytes() { h ^= b as u64; h = h.wrapping_mul(0x100_0000_01b3); }
    h % 4 == 0
}

/// A name from `synthetic_name`, rejected until it is in `split`'s pool.
pub fn pool_name(rng: &mut SimpleRng, split: Split) -> String {
    loop {
        let n = synthetic_name(rng);
        if name_is_heldout(&n) == (split == Split::HeldOut) { return n; }
    }
}

/// Every name `synthetic_name` can return (its syllable product minus
/// `bench::NAMES`), for the closed vocabulary and the template tests.
pub fn all_names() -> Vec<String> {
    static NAMES: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
    NAMES.get_or_init(|| {
        let mut seen = std::collections::BTreeSet::new();
        let mut rng = SimpleRng::new(1);
        // The syllable tables are private to `bench`; 20k draws cover all 210.
        for _ in 0..20_000 { seen.insert(synthetic_name(&mut rng)); }
        seen.into_iter().collect()
    }).clone()
}

/// Whole-word (phrase) occurrences of `phrase` in `text`.
pub fn count_phrase(text: &str, phrase: &str) -> usize {
    let (tb, pb) = (text.as_bytes(), phrase.as_bytes());
    if pb.is_empty() || pb.len() > tb.len() { return 0; }
    let word = |c: u8| c.is_ascii_alphanumeric() || c >= 0x80;
    let mut n = 0;
    let mut i = 0;
    while let Some(off) = text[i..].find(phrase) {
        let s = i + off;
        let e = s + pb.len();
        let left = s == 0 || !word(tb[s - 1]);
        let right = e == tb.len() || !word(tb[e]);
        if left && right { n += 1; }
        i = s + 1;
        while i < text.len() && !text.is_char_boundary(i) { i += 1; }
        if i >= text.len() { break; }
    }
    n
}

/// Every field value that can occur (all names, days, places, values).
pub fn value_universe() -> Vec<String> {
    let mut v = all_names();
    v.extend(DAYS.iter().map(|s| s.to_string()));
    v.extend(PLACES.iter().map(|s| s.to_string()));
    for r in &RELS { v.extend(r.values.iter().map(|s| s.to_string())); }
    v
}

/// `TRAIN_FILLER` minus sentences that contain any field value.
pub fn filler() -> &'static [&'static str] {
    static F: std::sync::OnceLock<Vec<&'static str>> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        let uni = value_universe();
        TRAIN_FILLER.iter().copied().filter(|s| uni.iter().all(|u| count_phrase(s, u) == 0)).collect()
    })
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Person {
    pub name: String,
    pub day: usize,
    pub place: usize,
    /// Value index per relation slot (`World::rels`).
    pub vals: [usize; 3],
    /// Index into [`FEELINGS`].
    pub feel: usize,
}

/// World state z: the same 3 relations for both people, different values,
/// days and places.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct World {
    pub rels: [usize; 3],
    pub people: [Person; 2],
}

fn two_distinct(rng: &mut SimpleRng, n: usize) -> (usize, usize) {
    let a = rng.below(n);
    let mut b = rng.below(n - 1);
    if b >= a { b += 1; }
    (a, b)
}

pub fn shuffle<T>(v: &mut [T], rng: &mut SimpleRng) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

/// A field of z, for sibling edits and checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Field { Name(usize), Day(usize), Place(usize), Value(usize, usize) }

impl World {
    pub fn sample(rng: &mut SimpleRng, split: Split) -> World {
        let mut rels = [0usize, 1, 2, 3, 4];
        shuffle(&mut rels, rng);
        let rels = [rels[0], rels[1], rels[2]];
        let n0 = pool_name(rng, split);
        let n1 = loop { let n = pool_name(rng, split); if n != n0 { break n; } };
        let (d0, d1) = two_distinct(rng, DAYS.len());
        let (p0, p1) = two_distinct(rng, PLACES.len());
        let (f0, f1) = two_distinct(rng, FEELINGS.len());
        let mut v0 = [0; 3];
        let mut v1 = [0; 3];
        for s in 0..3 { let (a, b) = two_distinct(rng, 10); v0[s] = a; v1[s] = b; }
        World { rels, people: [Person { name: n0, day: d0, place: p0, vals: v0, feel: f0 }, Person { name: n1, day: d1, place: p1, vals: v1, feel: f1 }] }
    }

    /// The world with id `id` (deterministic; the id is the world).
    pub fn from_id(id: u64, split: Split) -> World {
        World::sample(&mut SimpleRng::new(mix_seed(id, 0x0060_3a11)), split)
    }

    pub fn value_str(&self, p: usize, slot: usize) -> &'static str { RELS[self.rels[slot]].values[self.people[p].vals[slot]] }

    /// The string of every fixed-string field (2 names, 2 days, 2 places,
    /// 6 values). Feelings have no fixed string (see [`FEELING_DESCS`]).
    pub fn fields(&self) -> Vec<(Field, String)> {
        let mut f = Vec::new();
        for (p, pe) in self.people.iter().enumerate() {
            f.push((Field::Name(p), pe.name.clone()));
            f.push((Field::Day(p), DAYS[pe.day].to_string()));
            f.push((Field::Place(p), PLACES[pe.place].to_string()));
            for s in 0..3 { f.push((Field::Value(p, s), self.value_str(p, s).to_string())); }
        }
        f
    }

    /// Three near-twins, each differing from `self` in exactly one field of
    /// one (random) person: a relation value, the day, the place (in that
    /// order). The edit keeps the two people's entries distinct.
    pub fn siblings(&self, rng: &mut SimpleRng) -> [World; 3] {
        let mut out = [self.clone(), self.clone(), self.clone()];
        let other = |_: &World, p: usize| 1 - p;
        // value
        let (p, s) = (rng.below(2), rng.below(3));
        let o = other(self, p);
        let cur = self.people[p].vals[s];
        let taken = self.people[o].vals[s];
        let choices: Vec<usize> = (0..10).filter(|&v| v != cur && v != taken).collect();
        out[0].people[p].vals[s] = choices[rng.below(choices.len())];
        // day
        let p = rng.below(2);
        let o = other(self, p);
        let choices: Vec<usize> = (0..DAYS.len()).filter(|&v| v != self.people[p].day && v != self.people[o].day).collect();
        out[1].people[p].day = choices[rng.below(choices.len())];
        // place
        let p = rng.below(2);
        let o = other(self, p);
        let choices: Vec<usize> = (0..PLACES.len()).filter(|&v| v != self.people[p].place && v != self.people[o].place).collect();
        out[2].people[p].place = choices[rng.below(choices.len())];
        out
    }

    /// All 12 questions (2 people × 6 attributes: 3 relation slots, day,
    /// place, feeling), each with a random template from `split`'s part.
    pub fn questions(&self, rng: &mut SimpleRng, split: Split) -> Vec<Question> { self.questions_v(rng, split, 0) }

    /// [`World::questions`] with variety `level`: `Train` also draws from the
    /// extra wordings (see [`QUESTIONS_EXTRA`]); level 0 and `HeldOut` are unchanged.
    pub fn questions_v(&self, rng: &mut SimpleRng, split: Split, level: usize) -> Vec<Question> {
        let nx = n_extra(level, X_QUESTION);
        let mut q = Vec::with_capacity(2 * N_ATTRS);
        for p in 0..2 {
            let name = &self.people[p].name;
            for attr in 0..N_ATTRS {
                let t = draw_template(rng, split, Q_TRAIN, 4, nx);
                let (kind, ans) = match attr {
                    a if a < 3 => (self.rels[a], self.people[p].vals[a]),
                    3 => (DAY_KIND, self.people[p].day),
                    4 => (PLACE_KIND, self.people[p].place),
                    _ => (FEEL_KIND, self.people[p].feel),
                };
                let tpl = question_template(kind, t);
                q.push(Question { text: tpl.replace("{N}", name), person: p, attr, kind, answer: ans, template: t });
            }
        }
        q
    }
}

/// A question about one (person, attribute). `attr`: 0..3 relation slot,
/// 3 day, 4 place, 5 feeling; `kind`: 0..5 relation, 5 day, 6 place,
/// 7 feeling; `answer` is the
/// index within the kind's values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Question {
    pub text: String,
    pub person: usize,
    pub attr: usize,
    pub kind: usize,
    pub answer: usize,
    pub template: usize,
}

impl Question {
    pub fn class(&self) -> usize { kind_classes(self.kind).0 + self.answer }
    pub fn answer_str(&self) -> &'static str {
        match self.kind { k if k < 5 => RELS[k].values[self.answer], DAY_KIND => DAYS[self.answer], PLACE_KIND => PLACES[self.answer], _ => FEELINGS[self.answer] }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SentKind {
    Frame,
    /// Person `p`'s stamp: name, day, place, and the feeling description.
    Stamp(usize),
    /// Person `p`'s relation slot `s`.
    Fact(usize, usize),
    Filler,
}

/// `pieces` concatenate to `" " + text`; each piece is a unit of the closed
/// vocabulary's tokenization (cut only where a BPE pre-tokenizer cuts: before
/// a space-led word, after punctuation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Sentence { pub text: String, pub kind: SentKind, pub template: usize, pub desc: usize, pub pieces: Vec<String> }

impl Sentence {
    fn plain(text: String, kind: SentKind, template: usize) -> Sentence {
        let pieces = vec![format!(" {text}")];
        Sentence { text, kind, template, desc: 0, pieces }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Rendering { pub sents: Vec<Sentence> }

impl Rendering {
    pub fn text(&self) -> String { join(self.sents.iter()) }
}

pub fn join<'a>(s: impl Iterator<Item = &'a Sentence>) -> String {
    s.map(|x| x.text.as_str()).collect::<Vec<_>>().join(" ")
}

/// The stamp without its final period.
pub fn stamp_core(t: usize, name: &str, day: usize, place: usize) -> String {
    stamp_template(t).trim_end_matches('.').replace("{N}", name).replace("{D}", DAYS[day]).replace("{L}", PLACES[place])
}

/// The feeling clause appended to a stamp (its own tokenization piece).
pub fn feeling_clause(feel: usize, desc: usize) -> String { format!(" and they {}.", desc_text(feel, desc)) }

/// Stamp sentence with the feeling description: `(text, pieces)`.
pub fn stamp_sentence(t: usize, name: &str, day: usize, place: usize, feel: usize, desc: usize) -> (String, Vec<String>) {
    let core = format!(" {},", stamp_core(t, name, day, place));
    let cl = feeling_clause(feel, desc);
    (format!("{core}{cl}")[1..].to_string(), vec![core, cl])
}

pub fn fact_text(rel: usize, t: usize, val: usize) -> String { fact_template(rel, t).replace("{V}", RELS[rel].values[val]) }

/// g(z, ν): one rendering of `w` with templates from `split`'s part; the
/// nuisance ν (frame, person order, fact order, templates, 0–2 fillers at
/// person-block boundaries) is drawn from `rng`, independently of `w`.
pub fn render(w: &World, split: Split, rng: &mut SimpleRng) -> Rendering { render_v(w, split, 0, rng) }

/// [`render`] with variety `level` (0..=[`MAX_VARIETY`]): `Train` renderings
/// also draw frames, stamps, facts and feeling descriptions from the extra
/// wordings. Level 0 and every `HeldOut` rendering are `render` exactly
/// (same output, same draws from `rng`).
pub fn render_v(w: &World, split: Split, level: usize, rng: &mut SimpleRng) -> Rendering {
    let fill = filler();
    let mut sents = Vec::new();
    let f = draw_template(rng, split, FRAME_TRAIN, FRAMES.len(), n_extra(level, X_FRAME));
    if !frame_text(f).is_empty() { sents.push(Sentence::plain(frame_text(f).to_string(), SentKind::Frame, f)); }
    let mut order = [0usize, 1];
    shuffle(&mut order, rng);
    let n_fill = rng.below(3);
    let mut pool: Vec<usize> = (0..fill.len()).collect();
    shuffle(&mut pool, rng);
    // Boundary slots: 0 before the first person, 1 between, 2 after.
    let slots: Vec<usize> = (0..n_fill).map(|_| rng.below(3)).collect();
    let (nx_stamp, nx_desc, nx_fact) = (n_extra(level, X_STAMP), n_extra(level, X_DESC), n_extra(level, X_FACT));
    for b in 0..3 {
        for (i, &s) in slots.iter().enumerate() {
            if s == b { sents.push(Sentence::plain(fill[pool[i]].to_string(), SentKind::Filler, pool[i])); }
        }
        if b == 2 { break; }
        let p = order[b];
        let pe = &w.people[p];
        let st = draw_template(rng, split, STAMP_TRAIN, STAMPS.len(), nx_stamp);
        let de = draw_template(rng, split, FEEL_TRAIN, 8, nx_desc);
        let (text, pieces) = stamp_sentence(st, &pe.name, pe.day, pe.place, pe.feel, de);
        sents.push(Sentence { text, kind: SentKind::Stamp(p), template: st, desc: de, pieces });
        let mut slots3 = [0usize, 1, 2];
        shuffle(&mut slots3, rng);
        for s in slots3 {
            let t = draw_template(rng, split, FACT_TRAIN, 6, nx_fact);
            sents.push(Sentence::plain(fact_text(w.rels[s], t, pe.vals[s]), SentKind::Fact(p, s), t));
        }
    }
    Rendering { sents }
}

/// Global excerpt (§3.1): every field kept; the frame and each filler
/// sentence dropped with probability 0.5 independently.
pub fn global_excerpt(r: &Rendering, rng: &mut SimpleRng) -> Vec<Sentence> {
    r.sents.iter().filter(|s| match s.kind {
        SentKind::Frame | SentKind::Filler => rng.next_f32() >= 0.5,
        _ => true,
    }).cloned().collect()
}

/// Local excerpt (§3.1): 1–3 (uniform) whole consecutive sentences that
/// include at least one stamp (name) sentence; uniform over such windows.
pub fn local_excerpt(r: &Rendering, rng: &mut SimpleRng) -> Vec<Sentence> {
    let n = r.sents.len();
    let len = (1 + rng.below(3)).min(n);
    let starts: Vec<usize> = (0..=n - len)
        .filter(|&s| r.sents[s..s + len].iter().any(|x| matches!(x.kind, SentKind::Stamp(_)))).collect();
    let s = starts[rng.below(starts.len())];
    r.sents[s..s + len].to_vec()
}

/// One view: token ids and which of them are masked (fed as a zero vector).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Obs { pub toks: Vec<u32>, pub masked: Vec<bool> }

/// Tokens of an excerpt: each sentence's pieces tokenized (`tok` gets the
/// piece verbatim, with its leading space), concatenated.
pub fn tokens_of(sents: &[Sentence], tok: &dyn Fn(&str) -> Vec<u32>) -> Vec<u32> {
    sents.iter().flat_map(|s| s.pieces.iter().flat_map(|p| tok(p))).collect()
}

/// Mask exactly `round(p · n)` of `n` tokens, uniformly without replacement.
pub fn mask_tokens(n: usize, p: f32, rng: &mut SimpleRng) -> Vec<bool> {
    let k = (p * n as f32).round() as usize;
    let mut idx: Vec<usize> = (0..n).collect();
    shuffle(&mut idx, rng);
    let mut m = vec![false; n];
    for &i in &idx[..k.min(n)] { m[i] = true; }
    m
}

/// The JEPA arms' views of a world (§3, §3.1). `sample(world, k, rng)`
/// returns `n_global` global views then `k − n_global` local views. Good
/// views (GV): every view from its own rendering of the world. Bad views
/// (BV, `one_rendering`): all `k` cut from a single rendering.
pub struct ExcerptViews<'a> {
    pub tok: &'a dyn Fn(&str) -> Vec<u32>,
    pub split: Split,
    pub n_global: usize,
    pub one_rendering: bool,
    pub mask_p: f32,
}

impl Views for ExcerptViews<'_> {
    type Obs = Obs;
    fn sample(&self, world: u64, k: usize, rng: &mut SimpleRng) -> Vec<Obs> {
        assert!(self.n_global <= k);
        let w = World::from_id(world, self.split);
        let shared = render(&w, self.split, rng);
        (0..k).map(|i| {
            let r = if self.one_rendering { shared.clone() } else if i == 0 { shared.clone() } else { render(&w, self.split, rng) };
            let ex = if i < self.n_global { global_excerpt(&r, rng) } else { local_excerpt(&r, rng) };
            let toks = tokens_of(&ex, self.tok);
            let masked = mask_tokens(toks.len(), self.mask_p, rng);
            Obs { toks, masked }
        }).collect()
    }
}

/// Every tokenization piece the generator can emit (all names, both
/// pools), plus `" " + question` for every question: the closed vocabulary
/// is the union of their tokens. Keys are verbatim (leading space included).
pub fn all_pieces() -> Vec<String> { all_pieces_v(0) }

/// [`all_pieces`] plus every piece the extra wordings of variety `level` can emit.
pub fn all_pieces_v(level: usize) -> Vec<String> {
    let names = all_names();
    let mut v = Vec::new();
    let (nx_stamp, nx_desc, nx_fact, nx_q, nx_frame) =
        (n_extra(level, X_STAMP), n_extra(level, X_DESC), n_extra(level, X_FACT), n_extra(level, X_QUESTION), n_extra(level, X_FRAME));
    for t in 0..STAMPS.len() + nx_stamp { for n in &names { for d in 0..DAYS.len() { for p in 0..PLACES.len() { v.push(format!(" {},", stamp_core(t, n, d, p))); } } } }
    for f in 0..FEELINGS.len() { for k in 0..8 { v.push(feeling_clause(f, k)); } }
    for (r, rel) in RELS.iter().enumerate() {
        for t in 0..6 { for x in 0..10 { v.push(format!(" {}", fact_text(r, t, x))); } }
        for q in &rel.questions { for n in &names { v.push(format!(" {}", q.replace("{N}", n))); } }
    }
    for q in DAY_QUESTIONS.iter().chain(&PLACE_QUESTIONS).chain(&FEELING_QUESTIONS) { for n in &names { v.push(format!(" {}", q.replace("{N}", n))); } }
    v.extend(FRAMES.iter().filter(|f| !f.is_empty()).map(|f| format!(" {f}")));
    // Extras of this level, after everything the level-0 vocabulary holds.
    for f in 0..FEELINGS.len() { for k in 8..8 + nx_desc { v.push(feeling_clause(f, k)); } }
    for r in 0..RELS.len() { for t in 6..6 + nx_fact { for x in 0..10 { v.push(format!(" {}", fact_text(r, t, x))); } } }
    for kind in 0..N_KINDS { for t in 4..4 + nx_q { for n in &names { v.push(format!(" {}", question_template(kind, t).replace("{N}", n))); } } }
    v.extend(FRAMES_EXTRA[..nx_frame].iter().map(|f| format!(" {f}")));
    v.extend(filler().iter().map(|f| format!(" {f}")));
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    fn worlds(n: usize, split: Split, seed: u64) -> Vec<World> {
        (0..n).map(|i| World::from_id(mix_seed(seed, i as u64), split)).collect()
    }

    fn word_tok(s: &str) -> Vec<u32> {
        s.split_whitespace().map(|w| w.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(b as u32))).collect()
    }

    #[test]
    fn relations_are_s1s() {
        // S1 (bin/s1_forgetting.rs) RELS values, verbatim.
        assert_eq!(RELS[0].values[1], "Mochi");
        assert_eq!(RELS[2].values, ["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"]);
        assert_eq!(RELS[4].values[9], "clarinet");
        assert_eq!(RELS[0].questions[0], "What is {N}'s cat called?");
    }

    #[test]
    fn template_counts() {
        for r in &RELS { assert_eq!(r.facts.len(), 6); assert_eq!(r.questions.len(), 4); }
        assert_eq!((STAMPS.len(), STAMP_TRAIN), (4, 3));
        assert_eq!((FRAMES.len(), FRAME_TRAIN), (4, 3));
        assert_eq!((DAY_QUESTIONS.len(), PLACE_QUESTIONS.len(), Q_TRAIN), (4, 4, 2));
        assert_eq!(FACT_TRAIN, 4);
        assert_eq!((FEELINGS.len(), FEELING_DESCS[0].len(), FEEL_TRAIN, FEELING_QUESTIONS.len()), (4, 8, 6, 4));
        assert_eq!((DAYS.len(), PLACES.len()), (6, 4));
    }

    #[test]
    fn name_pools_are_disjoint_and_nonempty() {
        let names = all_names();
        assert!(names.len() > 200 && names.len() <= 210, "syllable product: {}", names.len());
        let held = names.iter().filter(|n| name_is_heldout(n)).count();
        assert!(held >= 30 && names.len() - held >= 100, "pools {held} held-out / {}", names.len());
        let mut rng = SimpleRng::new(3);
        for _ in 0..500 {
            assert!(!name_is_heldout(&pool_name(&mut rng, Split::Train)));
            assert!(name_is_heldout(&pool_name(&mut rng, Split::HeldOut)));
        }
        for w in worlds(200, Split::HeldOut, 1) { for p in &w.people { assert!(name_is_heldout(&p.name)); } }
        for w in worlds(200, Split::Train, 2) { for p in &w.people { assert!(!name_is_heldout(&p.name)); } }
    }

    #[test]
    fn worlds_require_binding() {
        for w in worlds(500, Split::Train, 4) {
            let (a, b) = (&w.people[0], &w.people[1]);
            assert_ne!(a.name, b.name);
            assert_ne!(a.day, b.day);
            assert_ne!(a.place, b.place);
            for s in 0..3 { assert_ne!(a.vals[s], b.vals[s]); }
            assert_ne!(a.feel, b.feel);
            let mut r = w.rels.to_vec(); r.sort(); r.dedup(); assert_eq!(r.len(), 3);
        }
    }

    /// No template (placeholders removed) and no kept filler contains any
    /// field value; a rendered template contains only its own values.
    #[test]
    fn no_template_contains_another_fields_value() {
        let uni = value_universe();
        let strip = |t: &str| t.replace("{V}", "").replace("{N}", "").replace("{D}", "").replace("{L}", "");
        let mut tpls: Vec<String> = Vec::new();
        for r in &RELS { tpls.extend(r.facts.iter().map(|s| strip(s))); tpls.extend(r.questions.iter().map(|s| strip(s))); }
        tpls.extend(STAMPS.iter().map(|s| strip(s)));
        tpls.extend(FRAMES.iter().map(|s| strip(s)));
        tpls.extend(DAY_QUESTIONS.iter().chain(&PLACE_QUESTIONS).chain(&FEELING_QUESTIONS).map(|s| strip(s)));
        tpls.extend(FEELING_DESCS.iter().flatten().map(|s| s.to_string()));
        tpls.extend(filler().iter().map(|s| s.to_string()));
        for t in &tpls { for u in &uni { assert_eq!(count_phrase(t, u), 0, "template {t:?} contains value {u:?}"); } }
        // The one dropped filler is the day sentence.
        assert_eq!(TRAIN_FILLER.len() - filler().len(), 1);
        assert!(!filler().contains(&"The new chairs arrived on Monday."));
        for (r, rel) in RELS.iter().enumerate() { for t in 0..6 { for v in 0..10 {
            let s = fact_text(r, t, v);
            for u in &uni { assert_eq!(count_phrase(&s, u), (u == rel.values[v]) as usize, "{s:?} vs {u:?}"); }
        } } }
    }

    /// Every rendering (both splits) states every field of z exactly once,
    /// and no value that is not a field of z.
    #[test]
    fn every_rendering_states_each_field_once() {
        let uni = value_universe();
        let mut rng = SimpleRng::new(5);
        for split in [Split::Train, Split::HeldOut] {
            for w in worlds(300, split, 6) {
                let fields = w.fields();
                for _ in 0..3 {
                    let text = render(&w, split, &mut rng).text();
                    for (f, s) in &fields { assert_eq!(count_phrase(&text, s), 1, "{f:?} {s:?} in {text:?}"); }
                    // Feeling: exactly one description of each person's feeling, none of any other.
                    for f in 0..FEELINGS.len() {
                        let n: usize = FEELING_DESCS[f].iter().map(|d| text.matches(d).count()).sum();
                        let want = w.people.iter().filter(|p| p.feel == f).count();
                        assert_eq!(n, want, "feeling {f} in {text:?}");
                    }
                    for u in &uni {
                        if fields.iter().all(|(_, s)| s != u) { assert_eq!(count_phrase(&text, u), 0, "stray value {u:?} in {text:?}"); }
                    }
                }
            }
        }
    }

    #[test]
    fn questions_never_contain_the_answer() {
        let uni = value_universe();
        let mut rng = SimpleRng::new(7);
        for split in [Split::Train, Split::HeldOut] {
            for w in worlds(300, split, 8) {
                let qs = w.questions(&mut rng, split);
                assert_eq!(qs.len(), 12);
                for q in &qs {
                    assert_eq!(count_phrase(&q.text, q.answer_str()), 0, "{q:?}");
                    // The only value in a question is the person's name.
                    for u in &uni { assert_eq!(count_phrase(&q.text, u), (u == &w.people[q.person].name) as usize, "{q:?} {u}"); }
                    let r = part(split, Q_TRAIN, 4);
                    assert!(r.contains(&q.template));
                }
            }
        }
    }

    /// Training renderings use only training templates, stamps and frames,
    /// and never equal a held-out template rendered with the same fields
    /// (and vice versa for test renderings).
    #[test]
    fn heldout_templates_never_in_training_renderings() {
        let mut rng = SimpleRng::new(9);
        for (split, other) in [(Split::Train, Split::HeldOut), (Split::HeldOut, Split::Train)] {
            for w in worlds(300, split, 10) {
                let r = render(&w, split, &mut rng);
                for s in &r.sents {
                    match s.kind {
                        SentKind::Frame => {
                            assert!(part(split, FRAME_TRAIN, 4).contains(&s.template));
                            for t in part(other, FRAME_TRAIN, 4) { assert_ne!(s.text, FRAMES[t]); }
                        }
                        SentKind::Stamp(p) => {
                            assert!(part(split, STAMP_TRAIN, 4).contains(&s.template));
                            let pe = &w.people[p];
                            for t in part(other, STAMP_TRAIN, 4) { assert!(!s.text.starts_with(&stamp_core(t, &pe.name, pe.day, pe.place))); }
                            assert!(part(split, FEEL_TRAIN, 8).contains(&s.desc));
                            for k in part(other, FEEL_TRAIN, 8) { assert!(!s.text.contains(FEELING_DESCS[pe.feel][k])); }
                        }
                        SentKind::Fact(p, sl) => {
                            assert!(part(split, FACT_TRAIN, 6).contains(&s.template));
                            for t in part(other, FACT_TRAIN, 6) { assert_ne!(s.text, fact_text(w.rels[sl], t, w.people[p].vals[sl])); }
                        }
                        SentKind::Filler => {}
                    }
                }
            }
        }
        // Held-out template skeletons (text between placeholders) never occur in training text.
        let mut train_text = String::new();
        for w in worlds(400, Split::Train, 11) { train_text += &render(&w, Split::Train, &mut rng).text(); train_text.push(' '); }
        let skel = |t: &str| t.split(['{', '}']).enumerate().filter(|(i, _)| i % 2 == 0).map(|(_, s)| s.trim().to_string()).filter(|s| s.len() > 6).collect::<Vec<_>>();
        for r in &RELS { for t in &r.facts[FACT_TRAIN..] { for s in skel(t) { assert!(!train_text.contains(&s), "held-out fact fragment {s:?}"); } } }
        for t in &STAMPS[STAMP_TRAIN..] { for s in skel(t) { assert!(!train_text.contains(&s), "held-out stamp fragment {s:?}"); } }
        for t in FRAMES[FRAME_TRAIN..].iter().filter(|f| !f.is_empty()) { assert!(!train_text.contains(*t), "held-out frame {t:?}"); }
    }

    #[test]
    fn excerpt_rules() {
        let mut rng = SimpleRng::new(12);
        for w in worlds(200, Split::Train, 13) {
            let r = render(&w, Split::Train, &mut rng);
            let g = global_excerpt(&r, &mut rng);
            let gt = join(g.iter());
            for (f, s) in w.fields() { assert_eq!(count_phrase(&gt, &s), 1, "global view lost {f:?}"); }
            assert!(g.iter().all(|s| r.sents.contains(s)));
            let l = local_excerpt(&r, &mut rng);
            assert!((1..=3).contains(&l.len()));
            assert!(l.iter().any(|s| matches!(s.kind, SentKind::Stamp(_))), "local view without a name");
            let start = r.sents.iter().position(|s| *s == l[0]).unwrap();
            assert_eq!(&r.sents[start..start + l.len()], &l[..], "local view not consecutive");
        }
        // Frame and filler are each dropped about half the time.
        let mut kept = (0usize, 0usize, 0usize, 0usize);
        for w in worlds(400, Split::Train, 14) {
            let r = render(&w, Split::Train, &mut rng);
            let g = global_excerpt(&r, &mut rng);
            for s in &r.sents { match s.kind { SentKind::Frame => kept.0 += 1, SentKind::Filler => kept.2 += 1, _ => {} } }
            for s in &g { match s.kind { SentKind::Frame => kept.1 += 1, SentKind::Filler => kept.3 += 1, _ => {} } }
        }
        let (fr, fi) = (kept.1 as f32 / kept.0 as f32, kept.3 as f32 / kept.2 as f32);
        assert!((fr - 0.5).abs() < 0.1 && (fi - 0.5).abs() < 0.1, "keep rates frame {fr} filler {fi}");
        let m = mask_tokens(40, 0.15, &mut rng);
        assert_eq!(m.iter().filter(|&&x| x).count(), 6);
    }

    #[test]
    fn views_good_and_bad() {
        let tok = |s: &str| word_tok(s);
        let mut rng = SimpleRng::new(15);
        let gv = ExcerptViews { tok: &tok, split: Split::Train, n_global: 2, one_rendering: false, mask_p: 0.15 };
        let bv = ExcerptViews { one_rendering: true, ..ExcerptViews { tok: &tok, split: Split::Train, n_global: 2, one_rendering: false, mask_p: 0.15 } };
        for id in 0..50u64 {
            let g = gv.sample(id, 8, &mut rng);
            let b = bv.sample(id, 8, &mut rng);
            assert_eq!((g.len(), b.len()), (8, 8));
            for o in g.iter().chain(&b) {
                assert_eq!(o.toks.len(), o.masked.len());
                assert_eq!(o.masked.iter().filter(|&&x| x).count(), (0.15 * o.toks.len() as f32).round() as usize);
            }
        }
        // Same world id → same world; views of one id share its fields.
        assert_eq!(World::from_id(77, Split::Train), World::from_id(77, Split::Train));
    }

    /// §2.1: no label or stem in any text the writer reads (renderings of
    /// both splits, every template, filler, description); questions never
    /// contain their answer label.
    #[test]
    fn feelings_are_never_named() {
        let named = |t: &str| { let l = t.to_lowercase(); FEELINGS.iter().chain(&FEELING_STEMS).any(|x| l.contains(x)) };
        let mut rng = SimpleRng::new(30);
        for split in [Split::Train, Split::HeldOut] {
            for w in worlds(300, split, 31) {
                for _ in 0..3 { let t = render(&w, split, &mut rng).text(); assert!(!named(&t), "label in {t:?}"); }
            }
        }
        for t in all_pieces() { assert!(!named(&t), "label in piece {t:?}"); }
    }

    /// §2.1: every description is used for exactly one feeling.
    #[test]
    fn each_description_belongs_to_one_feeling() {
        let all: Vec<&str> = FEELING_DESCS.iter().flatten().copied().collect();
        for (i, a) in all.iter().enumerate() { for b in &all[i + 1..] { assert_ne!(a, b); assert!(!a.contains(b) && !b.contains(a), "{a:?} / {b:?}"); } }
        assert_eq!(all.len(), 32);
    }

    /// §2.1: held-out descriptions share no content word (len ≥ 4) with that
    /// feeling's training descriptions. Every word of ≥ 4 letters counts as
    /// a content word here (stricter than excluding function words).
    #[test]
    fn heldout_descriptions_share_no_content_word() {
        let words = |s: &str| -> Vec<String> { s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 4).map(|w| w.to_lowercase()).collect() };
        for (f, ds) in FEELING_DESCS.iter().enumerate() {
            let train: std::collections::BTreeSet<String> = ds[..FEEL_TRAIN].iter().flat_map(|d| words(d)).collect();
            for d in &ds[FEEL_TRAIN..] { for w in words(d) { assert!(!train.contains(&w), "feeling {} held-out {d:?} shares {w:?}", FEELINGS[f]); } }
        }
    }

    /// Stamp pieces tokenize where a BPE pre-tokenizer would cut anyway.
    #[test]
    fn stamp_pieces_concatenate_to_text() {
        let mut rng = SimpleRng::new(33);
        for w in worlds(50, Split::Train, 34) {
            for s in render(&w, Split::Train, &mut rng).sents {
                assert_eq!(s.pieces.concat(), format!(" {}", s.text));
                for p in &s.pieces[1..] { assert!(p.starts_with(' ')); }
            }
        }
    }

    #[test]
    fn siblings_differ_in_exactly_one_field() {
        let mut rng = SimpleRng::new(16);
        for w in worlds(300, Split::HeldOut, 17) {
            let f = w.fields();
            for (k, s) in w.siblings(&mut rng).iter().enumerate() {
                let g = s.fields();
                let diff: Vec<_> = f.iter().zip(&g).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
                assert_eq!(diff.len(), 1, "sibling {k}: {diff:?}");
                match (k, diff[0]) { (0, Field::Value(..)) | (1, Field::Day(_)) | (2, Field::Place(_)) => {}, x => panic!("{x:?}") }
                assert_ne!(s.people[0].day, s.people[1].day);
                assert_ne!(s.people[0].place, s.people[1].place);
                for sl in 0..3 { assert_ne!(s.people[0].vals[sl], s.people[1].vals[sl]); }
            }
        }
    }

    // ---- VAR-1 extra wordings (docs/design/var1-phrasing-variety.md) ----

    use std::collections::BTreeSet;

    /// Held-out wordings of each piece, with the extras they are checked against:
    /// `(label, held-out wordings, extra wordings)`.
    fn var1_pieces() -> Vec<(String, Vec<&'static str>, Vec<&'static str>)> {
        let mut v = Vec::new();
        for (r, rel) in RELS.iter().enumerate() {
            v.push((format!("fact {}", rel.name), rel.facts[FACT_TRAIN..].to_vec(), FACTS_EXTRA[r].to_vec()));
        }
        v.push(("stamp".into(), STAMPS[STAMP_TRAIN..].to_vec(), STAMPS_EXTRA.to_vec()));
        v.push(("frame".into(), FRAMES[FRAME_TRAIN..].iter().copied().filter(|f| !f.is_empty()).collect(), FRAMES_EXTRA.to_vec()));
        for f in 0..FEELINGS.len() {
            v.push((format!("desc {}", FEELINGS[f]), FEELING_DESCS[f][FEEL_TRAIN..].to_vec(), FEELING_DESCS_EXTRA[f].to_vec()));
        }
        for kind in 0..N_KINDS {
            let ex: Vec<&'static str> = (0..4).map(|k| QUESTIONS_EXTRA[kind][k]).collect();
            let held: Vec<&'static str> = (Q_TRAIN..4).map(|t| question_template(kind, t)).collect();
            v.push((format!("question {}", kind_name(kind)), held, ex));
        }
        v
    }

    /// Case-folded runs of 3 consecutive words; runs never span a `{slot}`.
    fn trigrams(t: &str) -> BTreeSet<Vec<String>> {
        let mut out = BTreeSet::new();
        for (i, seg) in t.split(['{', '}']).enumerate() {
            if i % 2 == 1 { continue; }
            let w: Vec<String> = seg.to_lowercase().split(|c: char| !c.is_alphanumeric()).filter(|x| !x.is_empty()).map(String::from).collect();
            for g in w.windows(3) { out.insert(g.to_vec()); }
        }
        out
    }

    #[test]
    fn var1_counts_and_prefixes() {
        assert_eq!((X_FACT, X_STAMP, X_DESC, X_QUESTION, X_FRAME), ([6, 12], [4, 9], [5, 10], [2, 4], [2, 3]));
        assert_eq!((FACTS_EXTRA[0].len(), STAMPS_EXTRA.len(), FEELING_DESCS_EXTRA[0].len(), QUESTIONS_EXTRA[0].len(), FRAMES_EXTRA.len()), (12, 9, 10, 4, 3));
        assert_eq!((FACTS_EXTRA.len(), FEELING_DESCS_EXTRA.len(), QUESTIONS_EXTRA.len()), (5, 4, N_KINDS));
        // Level 1's list is the first X[0] entries of level 2's (extras are addressed by prefix).
        assert_eq!(n_extra(0, X_FACT), 0);
        for x in [X_FACT, X_STAMP, X_DESC, X_QUESTION, X_FRAME] { assert!(x[0] < x[1]); assert_eq!((n_extra(1, x), n_extra(2, x)), (x[0], x[1])); }
        // Every index a level-1 draw can give, a level-2 draw can give; extras start past the existing arrays.
        for level in [1usize, 2] {
            let mut rng = SimpleRng::new(70 + level as u64);
            let mut seen = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
            for _ in 0..4000 {
                seen.0.insert(draw_template(&mut rng, Split::Train, FACT_TRAIN, 6, n_extra(level, X_FACT)));
                seen.1.insert(draw_template(&mut rng, Split::Train, STAMP_TRAIN, 4, n_extra(level, X_STAMP)));
                seen.2.insert(draw_template(&mut rng, Split::Train, FEEL_TRAIN, 8, n_extra(level, X_DESC)));
                seen.3.insert(draw_template(&mut rng, Split::Train, Q_TRAIN, 4, n_extra(level, X_QUESTION)));
            }
            assert_eq!(seen.0, (0..4).chain(6..6 + X_FACT[level - 1]).collect());
            assert_eq!(seen.1, (0..3).chain(4..4 + X_STAMP[level - 1]).collect());
            assert_eq!(seen.2, (0..6).chain(8..8 + X_DESC[level - 1]).collect());
            assert_eq!(seen.3, (0..2).chain(4..4 + X_QUESTION[level - 1]).collect());
        }
    }

    #[test]
    fn var1_every_slot_exactly_once() {
        for (label, _, ex) in var1_pieces() {
            for t in ex {
                let want: &[&str] = if label.starts_with("fact") { &["{V}"] } else if label == "stamp" { &["{N}", "{D}", "{L}"] }
                    else if label.starts_with("question") { &["{N}"] } else { &[] };
                for slot in want { assert_eq!(t.matches(slot).count(), 1, "{label}: {t:?} slot {slot}"); }
                // No other slot, and nothing but the pieces' own.
                let mut rest = t.to_string();
                for slot in want { rest = rest.replace(slot, ""); }
                assert!(!rest.contains('{') && !rest.contains('}'), "{label}: {t:?} has a stray slot");
                if label.starts_with("fact") { assert!(t.starts_with("They ") || t.starts_with("Their ") || t.contains("they") || t.contains("their") || t.contains("them"), "{label}: {t:?}"); }
                if label.starts_with("fact") { assert!(!t.contains("{N}") && !t.contains("{D}")); }
                if label == "stamp" { assert!(t.ends_with('.')); }
                assert!(!t.trim().is_empty());
            }
        }
    }

    #[test]
    fn var1_no_feeling_label_or_stem() {
        let named = |t: &str| { let l = t.to_lowercase(); FEELINGS.iter().chain(&FEELING_STEMS).any(|x| l.contains(x)) };
        for (label, _, ex) in var1_pieces() { for t in ex { assert!(!named(t), "{label}: {t:?}"); } }
        for t in all_pieces_v(2) { assert!(!named(&t), "label in piece {t:?}"); }
    }

    #[test]
    fn var1_not_heldout_and_no_shared_trigram() {
        for (label, held, ex) in var1_pieces() {
            let ht: Vec<BTreeSet<Vec<String>>> = held.iter().map(|h| trigrams(h)).collect();
            for t in &ex {
                for (h, hg) in held.iter().zip(&ht) {
                    assert_ne!(t.to_lowercase(), h.to_lowercase(), "{label}: {t:?} equals held-out");
                    let shared: Vec<_> = trigrams(t).intersection(hg).cloned().collect();
                    assert!(shared.is_empty(), "{label}: {t:?} shares {shared:?} with held-out {h:?}");
                }
            }
        }
        // No duplicates among extras, and none equals an existing training wording.
        for (label, held, ex) in var1_pieces() {
            let set: BTreeSet<&str> = ex.iter().copied().collect();
            assert_eq!(set.len(), ex.len(), "{label}: duplicate extra");
            for t in &ex { assert!(!held.contains(t)); }
        }
        for (r, rel) in RELS.iter().enumerate() { for t in FACTS_EXTRA[r] { assert!(!rel.facts.contains(&t)); } }
        for t in STAMPS_EXTRA { assert!(!STAMPS.contains(&t)); }
        for t in FRAMES_EXTRA { assert!(!FRAMES.contains(&t)); }
        for f in 0..FEELINGS.len() { for t in FEELING_DESCS_EXTRA[f] { assert!(!FEELING_DESCS[f].contains(&t)); } }
        for kind in 0..N_KINDS { for k in 0..4 { assert!(![0, 1, 2, 3].iter().any(|&t| question_template(kind, t) == QUESTIONS_EXTRA[kind][k])); } }
    }

    #[test]
    fn var1_stamps_vary_the_order() {
        let order = |t: &str| { let mut v = vec![(t.find("{N}").unwrap(), 'N'), (t.find("{D}").unwrap(), 'D'), (t.find("{L}").unwrap(), 'L')]; v.sort(); v.iter().map(|x| x.1).collect::<String>() };
        let all: BTreeSet<String> = STAMPS_EXTRA.iter().map(|t| order(t)).collect();
        let l1: BTreeSet<String> = STAMPS_EXTRA[..X_STAMP[0]].iter().map(|t| order(t)).collect();
        assert!(all.len() >= 5, "extra stamp orders {all:?}");
        assert!(l1.len() >= 3, "level-1 stamp orders {l1:?}");
        // The held-out stamp puts the day first; extras include other first slots and day-not-first orders.
        assert!(order(STAMPS[3]).starts_with('D'));
        assert!(STAMPS_EXTRA.iter().any(|t| !order(t).starts_with('D')));
        assert!(STAMPS_EXTRA[..X_STAMP[0]].iter().any(|t| !order(t).starts_with('D')));
    }

    /// A new description reuses no content word (len >= 4, case-folded) that occurs only in
    /// the held-out descriptions of its feeling (not in any existing training description of it).
    #[test]
    fn var1_descriptions_avoid_heldout_only_words() {
        let words = |s: &str| -> BTreeSet<String> { s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 4).map(|w| w.to_lowercase()).collect() };
        for f in 0..FEELINGS.len() {
            let train: BTreeSet<String> = FEELING_DESCS[f][..FEEL_TRAIN].iter().flat_map(|d| words(d)).collect();
            let held_only: BTreeSet<String> = FEELING_DESCS[f][FEEL_TRAIN..].iter().flat_map(|d| words(d)).filter(|w| !train.contains(w)).collect();
            assert!(!held_only.is_empty());
            for d in FEELING_DESCS_EXTRA[f] { for w in words(d) { assert!(!held_only.contains(&w), "feeling {}: {d:?} reuses held-out-only word {w:?}", FEELINGS[f]); } }
        }
    }

    /// Each of the 72 descriptions (existing + extra) belongs to one feeling and none contains another.
    #[test]
    fn var1_descriptions_are_unambiguous() {
        let all: Vec<&str> = FEELING_DESCS.iter().flatten().chain(FEELING_DESCS_EXTRA.iter().flatten()).copied().collect();
        assert_eq!(all.len(), 72);
        for (i, a) in all.iter().enumerate() { for b in &all[i + 1..] { assert_ne!(a, b); assert!(!a.contains(b) && !b.contains(a), "{a:?} / {b:?}"); } }
    }

    /// Extras contain no field value (names, days, places, relation values) as a whole word.
    #[test]
    fn var1_extras_contain_no_field_value() {
        let uni = value_universe();
        let strip = |t: &str| t.replace("{V}", "").replace("{N}", "").replace("{D}", "").replace("{L}", "");
        for (label, _, ex) in var1_pieces() { for t in ex { for u in &uni { assert_eq!(count_phrase(&strip(t), u), 0, "{label}: {t:?} contains {u:?}"); } } }
        for (r, rel) in RELS.iter().enumerate() { for t in 6..18 { for v in 0..10 {
            let s = fact_text(r, t, v);
            for u in &uni { assert_eq!(count_phrase(&s, u), (u == rel.values[v]) as usize, "{s:?} vs {u:?}"); }
        } } }
    }

    /// Level 0 and held-out renderings/questions are `render`/`questions` exactly, at every
    /// level, including the rng state afterwards.
    #[test]
    fn var1_level0_and_heldout_are_unchanged() {
        for split in [Split::Train, Split::HeldOut] {
            for level in 0..=MAX_VARIETY {
                if split == Split::Train && level > 0 { continue; }
                let (mut a, mut b) = (SimpleRng::new(80), SimpleRng::new(80));
                for w in worlds(200, split, 81) {
                    assert_eq!(render(&w, split, &mut a), render_v(&w, split, level, &mut b));
                    assert_eq!(w.questions(&mut a, split), w.questions_v(&mut b, split, level));
                    assert_eq!(a.below(1_000_000), b.below(1_000_000), "rng state diverged");
                }
            }
        }
        assert_eq!(all_pieces(), all_pieces_v(0));
    }

    /// At levels 1 and 2 a training rendering stays correct: every field once, no stray value, no
    /// label, each description is of its feeling, pieces concatenate to the text, indices valid;
    /// extras are used; questions never contain the answer.
    #[test]
    fn var1_training_renderings_at_levels() {
        let uni = value_universe();
        for level in [1usize, 2] {
            let mut rng = SimpleRng::new(90 + level as u64);
            let (mut sx, mut dx, mut fx, mut qx, mut frx) = (0, 0, 0, 0, 0);
            let all_descs: Vec<(usize, &str)> = (0..4).flat_map(|f| (0..8 + X_DESC[1]).map(move |k| (f, desc_text(f, k)))).collect();
            for w in worlds(400, Split::Train, 91) {
                let r = render_v(&w, Split::Train, level, &mut rng);
                let text = r.text();
                for (f, s) in &w.fields() { assert_eq!(count_phrase(&text, s), 1, "{f:?} {s:?} in {text:?}"); }
                for u in &uni { if w.fields().iter().all(|(_, s)| s != u) { assert_eq!(count_phrase(&text, u), 0, "stray {u:?} in {text:?}"); } }
                for f in 0..4 {
                    let n: usize = all_descs.iter().filter(|(g, _)| *g == f).map(|(_, d)| text.matches(d).count()).sum();
                    assert_eq!(n, w.people.iter().filter(|p| p.feel == f).count(), "feeling {f} in {text:?}");
                }
                let named = |t: &str| { let l = t.to_lowercase(); FEELINGS.iter().chain(&FEELING_STEMS).any(|x| l.contains(x)) };
                assert!(!named(&text));
                for s in &r.sents {
                    assert_eq!(s.pieces.concat(), format!(" {}", s.text));
                    match s.kind {
                        SentKind::Frame => { assert!(s.template < 3 || (4..4 + X_FRAME[level - 1]).contains(&s.template)); frx += (s.template >= 4) as usize; }
                        SentKind::Stamp(p) => {
                            assert!(s.template < 3 || (4..4 + X_STAMP[level - 1]).contains(&s.template));
                            assert!(s.desc < 6 || (8..8 + X_DESC[level - 1]).contains(&s.desc));
                            let pe = &w.people[p];
                            assert!(s.text.starts_with(&stamp_core(s.template, &pe.name, pe.day, pe.place)));
                            assert!(s.text.ends_with(&feeling_clause(pe.feel, s.desc)[1..]));
                            sx += (s.template >= 4) as usize; dx += (s.desc >= 8) as usize;
                        }
                        SentKind::Fact(p, sl) => {
                            assert!(s.template < 4 || (6..6 + X_FACT[level - 1]).contains(&s.template));
                            assert_eq!(s.text, fact_text(w.rels[sl], s.template, w.people[p].vals[sl]));
                            fx += (s.template >= 6) as usize;
                        }
                        SentKind::Filler => {}
                    }
                }
                for q in w.questions_v(&mut rng, Split::Train, level) {
                    assert!(q.template < 2 || (4..4 + X_QUESTION[level - 1]).contains(&q.template));
                    assert_eq!(q.text, question_template(q.kind, q.template).replace("{N}", &w.people[q.person].name));
                    assert_eq!(count_phrase(&q.text, q.answer_str()), 0, "{q:?}");
                    for u in &uni { assert_eq!(count_phrase(&q.text, u), (u == &w.people[q.person].name) as usize, "{q:?} {u}"); }
                    qx += (q.template >= 4) as usize;
                }
            }
            assert!(sx > 0 && dx > 0 && fx > 0 && qx > 0 && frx > 0, "extras unused at level {level}");
        }
    }

    /// Every piece a level-2 training rendering or question can emit is in `all_pieces_v(2)`
    /// (so it is tokenized and in the vocabulary); level 0's vocabulary is a strict subset.
    #[test]
    fn var1_pieces_are_in_the_vocabulary() {
        let v1: BTreeSet<String> = all_pieces_v(1).into_iter().collect();
        let v2: BTreeSet<String> = all_pieces_v(2).into_iter().collect();
        let v0: BTreeSet<String> = all_pieces().into_iter().collect();
        assert!(v0.is_subset(&v1) && v1.is_subset(&v2) && v0.len() < v1.len() && v1.len() < v2.len());
        for (level, set) in [(1usize, &v1), (2, &v2)] {
            let mut rng = SimpleRng::new(95);
            for w in worlds(300, Split::Train, 96) {
                for s in render_v(&w, Split::Train, level, &mut rng).sents { for p in &s.pieces { assert!(set.contains(p), "piece {p:?} missing at level {level}"); } }
                for q in w.questions_v(&mut rng, Split::Train, level) { assert!(set.contains(&format!(" {}", q.text)), "question {:?} missing", q.text); }
            }
        }
    }
}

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
    pub fn questions(&self, rng: &mut SimpleRng, split: Split) -> Vec<Question> {
        let mut q = Vec::with_capacity(2 * N_ATTRS);
        for p in 0..2 {
            let name = &self.people[p].name;
            for attr in 0..N_ATTRS {
                let r = part(split, Q_TRAIN, 4);
                let t = r.start + rng.below(r.len());
                let (tpl, kind, ans) = match attr {
                    a if a < 3 => (RELS[self.rels[a]].questions[t], self.rels[a], self.people[p].vals[a]),
                    3 => (DAY_QUESTIONS[t], DAY_KIND, self.people[p].day),
                    4 => (PLACE_QUESTIONS[t], PLACE_KIND, self.people[p].place),
                    _ => (FEELING_QUESTIONS[t], FEEL_KIND, self.people[p].feel),
                };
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
    STAMPS[t].trim_end_matches('.').replace("{N}", name).replace("{D}", DAYS[day]).replace("{L}", PLACES[place])
}

/// The feeling clause appended to a stamp (its own tokenization piece).
pub fn feeling_clause(feel: usize, desc: usize) -> String { format!(" and they {}.", FEELING_DESCS[feel][desc]) }

/// Stamp sentence with the feeling description: `(text, pieces)`.
pub fn stamp_sentence(t: usize, name: &str, day: usize, place: usize, feel: usize, desc: usize) -> (String, Vec<String>) {
    let core = format!(" {},", stamp_core(t, name, day, place));
    let cl = feeling_clause(feel, desc);
    (format!("{core}{cl}")[1..].to_string(), vec![core, cl])
}

pub fn fact_text(rel: usize, t: usize, val: usize) -> String { RELS[rel].facts[t].replace("{V}", RELS[rel].values[val]) }

/// g(z, ν): one rendering of `w` with templates from `split`'s part; the
/// nuisance ν (frame, person order, fact order, templates, 0–2 fillers at
/// person-block boundaries) is drawn from `rng`, independently of `w`.
pub fn render(w: &World, split: Split, rng: &mut SimpleRng) -> Rendering {
    let fill = filler();
    let mut sents = Vec::new();
    let fr = part(split, FRAME_TRAIN, FRAMES.len());
    let f = fr.start + rng.below(fr.len());
    if !FRAMES[f].is_empty() { sents.push(Sentence::plain(FRAMES[f].to_string(), SentKind::Frame, f)); }
    let mut order = [0usize, 1];
    shuffle(&mut order, rng);
    let n_fill = rng.below(3);
    let mut pool: Vec<usize> = (0..fill.len()).collect();
    shuffle(&mut pool, rng);
    // Boundary slots: 0 before the first person, 1 between, 2 after.
    let slots: Vec<usize> = (0..n_fill).map(|_| rng.below(3)).collect();
    let sr = part(split, STAMP_TRAIN, STAMPS.len());
    let fr = part(split, FACT_TRAIN, 6);
    for b in 0..3 {
        for (i, &s) in slots.iter().enumerate() {
            if s == b { sents.push(Sentence::plain(fill[pool[i]].to_string(), SentKind::Filler, pool[i])); }
        }
        if b == 2 { break; }
        let p = order[b];
        let pe = &w.people[p];
        let st = sr.start + rng.below(sr.len());
        let dr = part(split, FEEL_TRAIN, 8);
        let de = dr.start + rng.below(dr.len());
        let (text, pieces) = stamp_sentence(st, &pe.name, pe.day, pe.place, pe.feel, de);
        sents.push(Sentence { text, kind: SentKind::Stamp(p), template: st, desc: de, pieces });
        let mut slots3 = [0usize, 1, 2];
        shuffle(&mut slots3, rng);
        for s in slots3 {
            let t = fr.start + rng.below(fr.len());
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
pub fn all_pieces() -> Vec<String> {
    let names = all_names();
    let mut v = Vec::new();
    for t in 0..STAMPS.len() { for n in &names { for d in 0..DAYS.len() { for p in 0..PLACES.len() { v.push(format!(" {},", stamp_core(t, n, d, p))); } } } }
    for f in 0..FEELINGS.len() { for k in 0..8 { v.push(feeling_clause(f, k)); } }
    for (r, rel) in RELS.iter().enumerate() {
        for t in 0..6 { for x in 0..10 { v.push(format!(" {}", fact_text(r, t, x))); } }
        for q in &rel.questions { for n in &names { v.push(format!(" {}", q.replace("{N}", n))); } }
    }
    for q in DAY_QUESTIONS.iter().chain(&PLACE_QUESTIONS).chain(&FEELING_QUESTIONS) { for n in &names { v.push(format!(" {}", q.replace("{N}", n))); } }
    v.extend(FRAMES.iter().filter(|f| !f.is_empty()).map(|f| format!(" {f}")));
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
}

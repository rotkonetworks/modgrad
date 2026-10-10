//! Cross-session fact benchmark (E1/E2, llm-memory.md §9, §13.5).
//! Facts are told once; questions are paraphrases; answers are scored as
//! multiple choice by the model's own log-probabilities.

use modgrad_compute::neuron::SimpleRng;

pub struct Fact {
    /// What the agent is told.
    pub statement: String,
    /// A paraphrased question about it.
    pub question: String,
    pub answer: String,
    /// The correct answer first, then 3 same-category distractors.
    pub candidates: Vec<String>,
}

struct Template { statement: &'static str, question: &'static str, by_desc: &'static str, values: &'static [&'static str] }

const TEMPLATES: &[Template] = &[
    Template { statement: "{P}'s cat is called {X}.", question: "What name did {P} give the cat?", by_desc: "What is the cat of the person who {D} called?",
        values: &["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"] },
    Template { statement: "{P} works as a {X}.", question: "What does {P} do for a living?", by_desc: "What job does the person who {D} have?",
        values: &["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"] },
    Template { statement: "{P} was born in {X}.", question: "Which city is {P} originally from?", by_desc: "Which city does the person who {D} come from?",
        values: &["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Template { statement: "{P}'s favourite colour is {X}.", question: "Which colour does {P} like the most?", by_desc: "Which colour does the person who {D} like best?",
        values: &["teal", "orange", "violet", "crimson", "olive", "amber", "indigo", "silver", "coral", "maroon"] },
    Template { statement: "{P} drives a {X}.", question: "What make of car does {P} own?", by_desc: "What make of car does the person who {D} drive?",
        values: &["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"] },
    Template { statement: "{P} is allergic to {X}.", question: "Which food makes {P} ill?", by_desc: "Which food must the person who {D} avoid?",
        values: &["peanuts", "shellfish", "strawberries", "sesame", "kiwi", "mustard", "celery", "eggs", "soy", "almonds"] },
];

const NAMES: &[&str] = &[
    "Aino", "Bruno", "Chiara", "Dmitri", "Elif", "Farid", "Greta", "Hamza", "Ines", "Jonas",
    "Kaito", "Leila", "Mateo", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Stellan", "Tamar",
    "Ugo", "Vera", "Wiktor", "Ximena", "Yusuf", "Zofia", "Anders", "Bea", "Cyrus", "Dalia",
    "Emil", "Fatima", "Goran", "Hana", "Igor", "Jana", "Kofi", "Lena", "Milo", "Noor",
    "Otto", "Paula", "Rafael", "Sanna", "Tobias", "Uma", "Viktor", "Wanda", "Yara", "Zeno",
    "Alma", "Boris", "Carmen", "Dario", "Eva", "Felix", "Gaia", "Hugo", "Ida", "Joel",
    "Kira", "Lars", "Maya", "Nils", "Olga", "Pavel", "Rina", "Sami", "Tea", "Ulla",
    "Vito", "Wren", "Yuki", "Zara", "Arvid", "Beatriz", "Cosmo", "Dina", "Erik", "Freya",
    "Gustav", "Helga", "Ilan", "Juno", "Kasimir", "Linnea", "Marek", "Nina", "Orla", "Petra",
];

/// Generic sentences with no names or facts from the templates.
pub const DISTRACTORS: &[&str] = &[
    "The weather was grey most of the week.", "We should water the plants on Friday.",
    "The bus was late again this morning.", "There is a new bakery near the station.",
    "The meeting ran over by twenty minutes.", "Someone left a scarf in the hallway.",
    "The printer jammed twice before lunch.", "It might snow in the hills tonight.",
    "The river was high after the rain.", "The kettle takes a while to boil.",
    "We ran out of coffee filters.", "The library closes early on holidays.",
    "Traffic was light on the way home.", "The garden needs weeding soon.",
    "The lift on the third floor is broken.", "A parcel arrived without a label.",
    "The market sells fresh fish on Tuesdays.", "Our router needs a restart now and then.",
    "The museum has a new exhibition.", "The train to the coast was full.",
    "Rain is forecast for the weekend.", "The heating clicks on at six.",
    "The shop on the corner changed owners.", "We need more batteries for the torch.",
    "The bridge is being repainted.", "The office plant finally flowered.",
    "The streetlights came on early today.", "A dog barked all night next door.",
    "The cafe ran out of croissants.", "The ferry timetable changed in spring.",
];

/// Calibration texts for centring keys: disjoint from facts and distractors.
pub const CALIBRATION: &[&str] = &[
    "It rained most of the afternoon, so we stayed inside.", "Please remember to bring the documents tomorrow.",
    "She said the train was running about ten minutes late.", "The shop sells fresh bread every morning.",
    "He forgot his umbrella at the office again.", "We should call them back after lunch.",
    "The kids played football until it got dark.", "Can you send me the address of the new place?",
    "The coffee machine at work makes terrible coffee.", "They painted the fence white last weekend.",
    "My phone battery died in the middle of the call.", "The museum has a room full of old maps.",
];

/// 30 facts (5 per template) with names unique within the set; `set`
/// selects a disjoint block of names (sets 0..3 never share a person).
pub fn fact_set(set: usize) -> Vec<Fact> {
    assert!(set < 3, "3 disjoint name blocks of 30");
    let mut rng = SimpleRng::new(0xFAC7 + set as u64);
    let names = &NAMES[set * 30..(set + 1) * 30];
    let mut out = Vec::new();
    for (ti, t) in TEMPLATES.iter().enumerate() {
        let mut vals: Vec<&str> = t.values.to_vec();
        for i in (1..vals.len()).rev() { let j = rng.below(i + 1); vals.swap(i, j); }
        for k in 0..5 {
            let p = names[ti * 5 + k];
            let x = vals[k];
            let mut cands = vec![x.to_string()];
            let mut others: Vec<&str> = vals.iter().copied().filter(|v| *v != x).collect();
            for i in (1..others.len()).rev() { let j = rng.below(i + 1); others.swap(i, j); }
            cands.extend(others.iter().take(3).map(|s| s.to_string()));
            out.push(Fact {
                statement: t.statement.replace("{P}", p).replace("{X}", x),
                question: t.question.replace("{P}", p),
                answer: x.to_string(),
                candidates: cands,
            });
        }
    }
    out
}

const ROLES: &[&str] = &["repairs bicycles", "sells flowers", "teaches piano", "guides boat tours", "fixes old clocks",
    "runs the bakery", "drives the night bus", "coaches the youth choir", "keeps bees", "restores furniture"];
const PLACES: &[&str] = &["near the harbour", "on Elm Street", "by the old mill", "in the market square",
    "next to the train station", "behind the town hall", "at the edge of the forest", "under the railway bridge", "beside the lake"];

/// A two-hop item: the question names the person only by a description
/// that appears in `bridge`; the answer is in `fact`, which shares no
/// person-identifying words with the question.
pub struct TwoHop {
    pub fact: Fact,
    /// "{P} is the person who {D}."
    pub bridge: String,
    /// The question by description.
    pub question: String,
}

/// 30 two-hop items per set (same people and facts as `fact_set(set)`),
/// with descriptions unique within the set.
pub fn two_hop_set(set: usize) -> Vec<TwoHop> {
    let facts = fact_set(set);
    let names = &NAMES[set * 30..(set + 1) * 30];
    let mut rng = SimpleRng::new(0xB1D6E + set as u64);
    let mut descs: Vec<String> = ROLES.iter().flat_map(|r| PLACES.iter().map(move |p| format!("{r} {p}"))).collect();
    for i in (1..descs.len()).rev() { let j = rng.below(i + 1); descs.swap(i, j); }
    facts.into_iter().enumerate().map(|(i, f)| {
        let ti = i / 5;
        let p = names[ti * 5 + i % 5];
        let d = &descs[i];
        TwoHop {
            bridge: format!("{p} is the person who {d}."),
            question: TEMPLATES[ti].by_desc.replace("{D}", d),
            fact: f,
        }
    }).collect()
}

/// Templates used only to *train* the memory interface (E6); disjoint from
/// `TEMPLATES`, which are kept for evaluation.
const TRAIN_TEMPLATES: &[Template] = &[
    Template { statement: "{P} plays the {X}.", question: "Which instrument does {P} play?", by_desc: "",
        values: &["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
    Template { statement: "{P} lives on {X} Street.", question: "On which street does {P} live?", by_desc: "",
        values: &["Maple", "Cedar", "Birch", "Willow", "Aspen", "Hazel", "Rowan", "Juniper", "Laurel", "Spruce"] },
    Template { statement: "{P}'s favourite sport is {X}.", question: "Which sport does {P} enjoy most?", by_desc: "",
        values: &["tennis", "rugby", "cricket", "hockey", "rowing", "fencing", "judo", "golf", "sailing", "badminton"] },
    Template { statement: "{P} speaks {X} at home.", question: "Which language does {P} use at home?", by_desc: "",
        values: &["Finnish", "Greek", "Polish", "Swahili", "Turkish", "Dutch", "Korean", "Hungarian", "Basque", "Welsh"] },
    Template { statement: "{P}'s brother is called {X}.", question: "What is the name of {P}'s brother?", by_desc: "",
        values: &["Anton", "Bernd", "Casper", "Dorian", "Edvin", "Fabian", "Gideon", "Henrik", "Ivo", "Jasper"] },
    Template { statement: "{P} collects {X}.", question: "What does {P} collect?", by_desc: "",
        values: &["stamps", "coins", "postcards", "seashells", "fossils", "comics", "teapots", "maps", "keys", "buttons"] },
    Template { statement: "{P} grew up in {X}.", question: "Where did {P} spend their childhood?", by_desc: "",
        values: &["Krakow", "Seville", "Dublin", "Tampere", "Graz", "Lyon", "Turin", "Malmo", "Riga", "Ghent"] },
    Template { statement: "{P}'s favourite fruit is {X}.", question: "Which fruit does {P} like best?", by_desc: "",
        values: &["mango", "plum", "apricot", "cherry", "fig", "papaya", "lychee", "pear", "guava", "melon"] },
];

/// The value list of the training template whose question `prompt` asks.
pub fn train_values(prompt: &str) -> &'static [&'static str] {
    TRAIN_TEMPLATES.iter().find(|t| { let pre = t.question.split("{P}").next().unwrap(); prompt.contains(pre) })
        .map(|t| t.values).expect("a training-template question")
}

/// Generic sentences for training only (disjoint from `DISTRACTORS`).
pub const TRAIN_FILLER: &[&str] = &[
    "The lamp in the corner flickers sometimes.", "We forgot to buy milk yesterday.", "The neighbours are painting their door.",
    "A cold wind came in from the sea.", "The radio played old songs all evening.", "There were puddles all over the yard.",
    "The new chairs arrived on Monday.", "Someone rang the bell and left.", "The tram stop moved one block north.",
    "The soup needed more salt.", "Leaves blocked the gutter again.", "The clock in the kitchen runs fast.",
];

/// A synthetic name from syllables; never one of `NAMES`.
fn synthetic_name(rng: &mut SimpleRng) -> String {
    const A: &[&str] = &["Ka", "Lo", "Mi", "Ta", "Ve", "Ro", "Su", "Ne", "Di", "Fa", "Gu", "Be", "Zo", "Pe", "Ha"];
    const B: &[&str] = &["ren", "lin", "vas", "dor", "mel", "tis", "gan", "rok", "sel", "vin", "mar", "lek", "dun", "pir"];
    loop {
        let n = format!("{}{}", A[rng.below(A.len())], B[rng.below(B.len())]);
        if !NAMES.contains(&n.as_str()) { return n; }
    }
}

/// One training example for the memory interface: `n_mem` episodes (one is
/// the target fact, the rest other training facts and filler, shuffled) and
/// the text "Q: <question>\nA: <answer>" that depends on the target.
pub struct TrainExample { pub episodes: Vec<String>, pub target: usize, pub prompt: String, pub answer: String }

pub fn train_example(rng: &mut SimpleRng, n_mem: usize) -> TrainExample {
    let mut episodes = Vec::with_capacity(n_mem);
    let mut used = Vec::new();
    let mut fact = |rng: &mut SimpleRng, used: &mut Vec<String>| -> (String, String, String) {
        let t = &TRAIN_TEMPLATES[rng.below(TRAIN_TEMPLATES.len())];
        let p = loop { let p = synthetic_name(rng); if !used.contains(&p) { used.push(p.clone()); break p; } };
        let x = t.values[rng.below(t.values.len())];
        (t.statement.replace("{P}", &p).replace("{X}", x), t.question.replace("{P}", &p), x.to_string())
    };
    let (st, q, a) = fact(rng, &mut used);
    episodes.push(st);
    while episodes.len() < n_mem {
        if rng.below(3) == 0 { episodes.push(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())].to_string()); }
        else { episodes.push(fact(rng, &mut used).0); }
    }
    for i in (1..episodes.len()).rev() { let j = rng.below(i + 1); episodes.swap(i, j); }
    let target = episodes.iter().position(|e| e.contains(&used[0]) ).unwrap();
    TrainExample { episodes, target, prompt: format!("Q: {q}\nA:"), answer: format!(" {a}") }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sets_are_disjoint_and_well_formed() {
        let sets: Vec<Vec<Fact>> = (0..3).map(fact_set).collect();
        for s in &sets {
            assert_eq!(s.len(), 30);
            for f in s {
                assert_eq!(f.candidates.len(), 4);
                assert_eq!(f.candidates[0], f.answer);
                assert!(f.statement.contains(&f.answer));
                assert!(!f.question.contains(&f.answer));
                let uniq: std::collections::HashSet<_> = f.candidates.iter().collect();
                assert_eq!(uniq.len(), 4);
            }
        }
        let who = |f: &Fact| f.statement.split(|c: char| c == ' ' || c == '\'').next().unwrap().to_string();
        let a: std::collections::HashSet<String> = sets[0].iter().map(who).collect();
        let b: std::collections::HashSet<String> = sets[1].iter().map(who).collect();
        assert!(a.is_disjoint(&b));
    }

    #[test]
    fn train_examples_are_disjoint_from_evaluation() {
        let mut rng = SimpleRng::new(1);
        for _ in 0..200 {
            let ex = train_example(&mut rng, 16);
            assert_eq!(ex.episodes.len(), 16);
            assert!(ex.episodes[ex.target].contains(ex.answer.trim()));
            for e in &ex.episodes {
                assert!(!NAMES.iter().any(|n| e.split(|c: char| !c.is_alphanumeric()).any(|w| w == *n)), "{e}");
                assert!(!DISTRACTORS.contains(&e.as_str()));
            }
        }
    }

    #[test]
    fn two_hop_questions_share_no_name_with_the_fact() {
        for set in 0..3 {
            let items = two_hop_set(set);
            assert_eq!(items.len(), 30);
            let descs: std::collections::HashSet<&str> = items.iter().map(|t| t.bridge.as_str()).collect();
            assert_eq!(descs.len(), 30);
            for t in &items {
                let person = t.bridge.split(' ').next().unwrap();
                assert!(t.fact.statement.starts_with(person), "bridge and fact are about the same person");
                assert!(!t.question.contains(person), "question must not name the person");
                assert!(!t.question.contains(&t.fact.answer));
            }
        }
    }
}

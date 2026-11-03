//! Cross-session fact benchmark (E1/E2, llm-memory.md §9, §13.5).
//! Facts are told once; questions are paraphrases; answers are scored as
//! multiple choice by the model's own log-probabilities.

use modgrad_compute::neuron::SimpleRng;

#[derive(Debug, Clone)]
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

pub const NAMES: &[&str] = &[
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

/// The evaluation templates' `(statement, question)` patterns (`{P}`, `{X}`),
/// in relation order: cat, job, birthplace, colour, car, allergy.
pub fn relation_templates() -> Vec<(&'static str, &'static str)> {
    TEMPLATES.iter().map(|t| (t.statement, t.question)).collect()
}

/// Facts per relation in [`fact_set_large`]: fact `i` has relation `i / LARGE_PER_RELATION`.
pub const LARGE_PER_RELATION: usize = 15;

/// A larger evaluation set (E6d onward): all 90 names, 15 per evaluation
/// template; `rot` (0..3) re-assigns names to templates so the three
/// rotations ask different questions about different people (270 total).
pub fn fact_set_large(rot: usize) -> Vec<Fact> {
    assert!(rot < 3);
    let mut rng = SimpleRng::new(0x1A26E + rot as u64);
    let mut out = Vec::new();
    for (ti, t) in TEMPLATES.iter().enumerate() {
        for k in 0..15 {
            let p = NAMES[(ti * 15 + k + rot * 30) % NAMES.len()];
            let x = t.values[rng.below(t.values.len())];
            let mut others: Vec<&str> = t.values.iter().copied().filter(|v| *v != x).collect();
            for i in (1..others.len()).rev() { let j = rng.below(i + 1); others.swap(i, j); }
            let mut cands = vec![x.to_string()];
            cands.extend(others.iter().take(3).map(|s| s.to_string()));
            out.push(Fact { statement: t.statement.replace("{P}", p).replace("{X}", x), question: t.question.replace("{P}", p),
                answer: x.to_string(), candidates: cands });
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
pub fn synthetic_name(rng: &mut SimpleRng) -> String {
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
pub struct TrainExample { pub episodes: Vec<String>, pub target: usize, pub prompt: String, pub answer: String,
    /// The answer's template values (correct among them), for multiple choice.
    pub values: Vec<String> }

pub fn train_example(rng: &mut SimpleRng, n_mem: usize) -> TrainExample {
    let mut episodes = Vec::with_capacity(n_mem);
    let mut used = Vec::new();
    let fact = |rng: &mut SimpleRng, used: &mut Vec<String>| -> (String, String, String) {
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
    let values = train_values(&format!("Q: {q}")).iter().map(|v| v.to_string()).collect();
    TrainExample { episodes, target, prompt: format!("Q: {q}\nA:"), answer: format!(" {a}"), values }
}

/// A relation with several phrasings, for training the memory interface on
/// many kinds of fact (E6c). Disjoint from the evaluation `TEMPLATES`
/// (pets, jobs, birth cities, colours, cars, allergies).
struct Relation { statements: &'static [&'static str], questions: &'static [&'static str], values: &'static [&'static str] }

const RELATIONS: &[Relation] = &[
    Relation { statements: &["{P} plays the {X}.", "{P} has played the {X} for years."], questions: &["Which instrument does {P} play?", "What instrument is {P} known for playing?"],
        values: &["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
    Relation { statements: &["{P} lives on {X} Street.", "{P}'s flat is on {X} Street."], questions: &["On which street does {P} live?", "What street is {P}'s home on?"],
        values: &["Maple", "Cedar", "Birch", "Willow", "Aspen", "Hazel", "Rowan", "Juniper", "Laurel", "Spruce"] },
    Relation { statements: &["{P}'s favourite sport is {X}.", "{P} spends weekends playing {X}."], questions: &["Which sport does {P} enjoy most?", "What sport does {P} play?"],
        values: &["tennis", "rugby", "cricket", "hockey", "rowing", "fencing", "judo", "golf", "sailing", "badminton"] },
    Relation { statements: &["{P} speaks {X} at home.", "At home, {P} talks in {X}."], questions: &["Which language does {P} use at home?", "What language is spoken in {P}'s home?"],
        values: &["Finnish", "Greek", "Polish", "Swahili", "Turkish", "Dutch", "Korean", "Hungarian", "Basque", "Welsh"] },
    Relation { statements: &["{P}'s brother is called {X}.", "{P} has a brother named {X}."], questions: &["What is the name of {P}'s brother?", "Who is {P}'s brother?"],
        values: &["Anton", "Bernd", "Casper", "Dorian", "Edvin", "Fabian", "Gideon", "Henrik", "Ivo", "Jasper"] },
    Relation { statements: &["{P} collects {X}.", "{P} has a large collection of {X}."], questions: &["What does {P} collect?", "What kind of collection does {P} keep?"],
        values: &["stamps", "coins", "postcards", "seashells", "fossils", "comics", "teapots", "maps", "keys", "buttons"] },
    Relation { statements: &["{P}'s favourite fruit is {X}.", "{P} eats {X} every morning."], questions: &["Which fruit does {P} like best?", "What fruit does {P} eat most?"],
        values: &["mango", "plum", "apricot", "cherry", "fig", "papaya", "lychee", "pear", "guava", "melon"] },
    Relation { statements: &["{P} always orders {X}.", "{P}'s usual drink is {X}."], questions: &["What does {P} usually drink?", "Which drink does {P} order?"],
        values: &["espresso", "lemonade", "cider", "matcha", "kefir", "cocoa", "ginger beer", "chai", "mead", "kombucha"] },
    Relation { statements: &["{P} grows {X} in the garden.", "{P}'s garden is full of {X}."], questions: &["What flowers does {P} grow?", "Which flowers fill {P}'s garden?"],
        values: &["tulips", "roses", "lilies", "dahlias", "peonies", "orchids", "irises", "poppies", "daisies", "marigolds"] },
    Relation { statements: &["{P} teaches {X} at the school.", "{P} gives lessons in {X}."], questions: &["What subject does {P} teach?", "Which subject are {P}'s lessons in?"],
        values: &["geometry", "chemistry", "history", "biology", "Latin", "geography", "physics", "algebra", "music", "economics"] },
    Relation { statements: &["{P}'s favourite dish is {X}.", "{P} cooks {X} every Sunday."], questions: &["What dish does {P} like most?", "What does {P} cook on Sundays?"],
        values: &["risotto", "paella", "lasagne", "goulash", "ramen", "moussaka", "couscous", "borscht", "curry", "gnocchi"] },
    Relation { statements: &["{P}'s lucky number is {X}.", "{P} says {X} is a lucky number."], questions: &["What is {P}'s lucky number?", "Which number does {P} consider lucky?"],
        values: &["seven", "eleven", "three", "nine", "thirteen", "four", "twenty", "eight", "five", "twelve"] },
    Relation { statements: &["{P}'s birthday is in {X}.", "{P} celebrates a birthday every {X}."], questions: &["In which month is {P}'s birthday?", "When is {P}'s birthday?"],
        values: &["January", "March", "April", "June", "July", "August", "October", "November", "December", "May"] },
    Relation { statements: &["{P} spent the summer on {X}.", "{P} went on holiday to {X}."], questions: &["Where did {P} go on holiday?", "Which island did {P} visit?"],
        values: &["Crete", "Malta", "Iceland", "Sicily", "Corsica", "Madeira", "Gotland", "Rhodes", "Skye", "Capri"] },
    Relation { statements: &["{P}'s favourite writer is {X}.", "{P} reads everything by {X}."], questions: &["Who is {P}'s favourite writer?", "Which author does {P} read most?"],
        values: &["Tolstoy", "Austen", "Kafka", "Borges", "Woolf", "Orwell", "Dickens", "Camus", "Chekhov", "Calvino"] },
    Relation { statements: &["{P}'s hobby is {X}.", "In free time, {P} enjoys {X}."], questions: &["What is {P}'s hobby?", "What does {P} enjoy in free time?"],
        values: &["knitting", "pottery", "origami", "chess", "gardening", "baking", "birdwatching", "juggling", "calligraphy", "climbing"] },
    Relation { statements: &["{P} supports {X}.", "{P} never misses a {X} match."], questions: &["Which team does {P} support?", "What football club does {P} follow?"],
        values: &["Arsenal", "Ajax", "Benfica", "Celtic", "Feyenoord", "Lazio", "Napoli", "Sevilla", "Galatasaray", "Rangers"] },
    Relation { statements: &["{P} wears a {X} ring.", "{P}'s ring has a {X} in it."], questions: &["What stone is in {P}'s ring?", "Which gem does {P} wear?"],
        values: &["ruby", "sapphire", "emerald", "opal", "topaz", "garnet", "amethyst", "pearl", "jade", "onyx"] },
    Relation { statements: &["{P}'s sister is called {X}.", "{P} has a sister named {X}."], questions: &["What is the name of {P}'s sister?", "Who is {P}'s sister?"],
        values: &["Agnes", "Brigit", "Clara", "Dagny", "Edda", "Frida", "Gunilla", "Hedda", "Ingrid", "Karin"] },
    Relation { statements: &["{P} keeps the spare key under the {X}.", "{P} hides the spare key under the {X}."], questions: &["Where does {P} keep the spare key?", "Where is {P}'s spare key hidden?"],
        values: &["doormat", "flowerpot", "stone", "bench", "mailbox", "bucket", "brick", "lantern", "rug", "crate"] },
    Relation { statements: &["{P} always orders {X} for dessert.", "{P}'s favourite dessert is {X}."], questions: &["What dessert does {P} order?", "Which dessert does {P} like?"],
        values: &["tiramisu", "baklava", "flan", "strudel", "pavlova", "sorbet", "cheesecake", "churros", "eclairs", "trifle"] },
    Relation { statements: &["{P} mostly watches {X} films.", "{P}'s favourite kind of film is {X}."], questions: &["What kind of films does {P} watch?", "Which film genre does {P} prefer?"],
        values: &["western", "horror", "noir", "comedy", "musical", "documentary", "thriller", "animated", "fantasy", "romance"] },
    Relation { statements: &["{P} lives by the {X} river.", "{P}'s house overlooks the {X} river."], questions: &["Which river does {P} live by?", "What river is near {P}'s house?"],
        values: &["Danube", "Rhine", "Volga", "Loire", "Elbe", "Tagus", "Vistula", "Thames", "Douro", "Oder"] },
    Relation { statements: &["{P}'s boat is named {X}.", "{P} sails a boat called {X}."], questions: &["What is {P}'s boat called?", "What name is on {P}'s boat?"],
        values: &["Albatross", "Seagull", "Marlin", "Nautilus", "Kestrel", "Osprey", "Petrel", "Tern", "Heron", "Puffin"] },
    Relation { statements: &["{P} works with {X} in the workshop.", "{P} makes things out of {X}."], questions: &["What material does {P} work with?", "Which material does {P} use?"],
        values: &["oak", "copper", "glass", "leather", "clay", "wool", "bronze", "walnut", "pewter", "bamboo"] },
    Relation { statements: &["{P} studies {X} through a telescope.", "{P} watches {X} every clear night."], questions: &["What does {P} study through the telescope?", "Which object does {P} observe at night?"],
        values: &["Jupiter", "Saturn", "Mars", "Venus", "Mercury", "Neptune", "Uranus", "Pluto", "Vega", "Sirius"] },
    Relation { statements: &["{P}'s locker number is {X}.", "{P} uses locker {X}."], questions: &["What is {P}'s locker number?", "Which locker belongs to {P}?"],
        values: &["14", "27", "33", "41", "52", "68", "75", "86", "93", "19"] },
    Relation { statements: &["{P} is very good at {X}.", "{P} wins every game of {X}."], questions: &["Which game is {P} good at?", "What game does {P} excel at?"],
        values: &["backgammon", "checkers", "mahjong", "go", "bridge", "poker", "dominoes", "scrabble", "cribbage", "rummy"] },
    Relation { statements: &["{P} dances the {X}.", "{P} took lessons in the {X}."], questions: &["Which dance does {P} do?", "What dance is {P} known for?"],
        values: &["tango", "waltz", "salsa", "polka", "foxtrot", "samba", "rumba", "flamenco", "mambo", "quickstep"] },
];

/// E6c training example: `n_mem` episodes from the 29 relations (random
/// statement phrasing) plus filler; the question uses a random phrasing.
pub fn train_example_v2(rng: &mut SimpleRng, n_mem: usize) -> TrainExample {
    train_example_v2_names(rng, n_mem, &mut synthetic_name)
}

/// `train_example_v2` with people's names drawn from `name` (diagnostics:
/// e.g. real names instead of synthetic ones).
pub fn train_example_v2_names(rng: &mut SimpleRng, n_mem: usize, name: &mut dyn FnMut(&mut SimpleRng) -> String) -> TrainExample {
    let mut used: Vec<String> = Vec::new();
    let mut fact = |rng: &mut SimpleRng, used: &mut Vec<String>| -> (String, String, String, usize) {
        let ri = rng.below(RELATIONS.len());
        let r = &RELATIONS[ri];
        let p = loop { let p = name(rng); if !used.contains(&p) { used.push(p.clone()); break p; } };
        let x = r.values[rng.below(r.values.len())];
        let st = r.statements[rng.below(r.statements.len())];
        let q = r.questions[rng.below(r.questions.len())];
        (st.replace("{P}", &p).replace("{X}", x), q.replace("{P}", &p), x.to_string(), ri)
    };
    let (st, q, a, ri) = fact(rng, &mut used);
    let mut episodes = vec![st];
    while episodes.len() < n_mem {
        if rng.below(3) == 0 { episodes.push(TRAIN_FILLER[rng.below(TRAIN_FILLER.len())].to_string()); }
        else { episodes.push(fact(rng, &mut used).0); }
    }
    for i in (1..episodes.len()).rev() { let j = rng.below(i + 1); episodes.swap(i, j); }
    let target = episodes.iter().position(|e| e.split(|c: char| !c.is_alphanumeric()).any(|w| w == used[0])).unwrap();
    TrainExample { episodes, target, prompt: format!("Q: {q}\nA:"), answer: format!(" {a}"),
        values: RELATIONS[ri].values.iter().map(|v| v.to_string()).collect() }
}

#[cfg(test)]
mod tests {
    /// Prefix cues (training input) never equal or contain the evaluation
    /// question or the answer.
    #[test]
    fn prefix_cues_are_disjoint_from_evaluation() {
        for rot in 0..3 {
            for f in super::fact_set_large(rot) {
                let c = modgrad_lm_memory::rehearse::prefix_cue(&f.statement).expect("cue");
                assert!(f.statement.starts_with(&c));
                assert!(!c.to_lowercase().contains(&f.answer.to_lowercase()), "{c}");
                assert_ne!(c.to_lowercase(), f.question.to_lowercase());
            }
        }
        assert_eq!(modgrad_lm_memory::rehearse::prefix_cue("Erik is allergic to strawberries.").as_deref(), Some("Erik is allergic to"));
    }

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
    fn v2_examples_are_disjoint_from_evaluation() {
        let mut rng = SimpleRng::new(2);
        let eval_values: Vec<&str> = TEMPLATES.iter().flat_map(|t| t.values.iter().copied()).collect();
        for _ in 0..300 {
            let n = 8 + rng.below(57);
            let ex = train_example_v2(&mut rng, n);
            assert_eq!(ex.episodes.len(), n);
            assert!(ex.episodes[ex.target].contains(ex.answer.trim()));
            assert!(ex.values.iter().any(|v| format!(" {v}") == ex.answer));
            for e in &ex.episodes {
                for w in e.split(|c: char| !c.is_alphanumeric()) {
                    assert!(!NAMES.contains(&w), "{e}");
                    assert!(!eval_values.contains(&w), "evaluation value {w} in {e}");
                }
                assert!(!DISTRACTORS.contains(&e.as_str()));
            }
        }
    }

    #[test]
    fn large_eval_sets_have_unique_people() {
        for rot in 0..3 {
            let f = fact_set_large(rot);
            assert_eq!(f.len(), 90);
            let who: std::collections::HashSet<String> = f.iter().map(|x| x.statement.split(|c: char| c == ' ' || c == '\'').next().unwrap().to_string()).collect();
            assert_eq!(who.len(), 90);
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

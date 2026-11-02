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
//! rate. Templates: 4 per event type; [`Split::Train`] renders with the first
//! 3, [`Split::Test`] with all 4 (the 4th only ever in test).

use modgrad_compute::neuron::SimpleRng;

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
}

#[derive(Debug, Clone)]
pub struct Episode {
    pub domain: Domain,
    /// Chunk 0 is the opening state; then chunks of [`EVENTS_PER_CHUNK`] event lines.
    pub chunks: Vec<Vec<String>>,
    /// The true final state, compactly (the ORACLE-STATE condition and NOTES-ORACLE).
    pub state: String,
    pub questions: Vec<Question>,
}

fn pick<'a, T>(rng: &mut SimpleRng, v: &'a [T]) -> &'a T { &v[rng.below(v.len())] }

fn template(rng: &mut SimpleRng, split: Split, ts: &[&'static str; 4]) -> &'static str {
    ts[rng.below(match split { Split::Train => 3, Split::Test => 4 })]
}

fn fill(t: &str, kv: &[(&str, &str)]) -> String {
    let mut s = t.to_string();
    for (k, v) in kv { s = s.replace(k, v); }
    s
}

/// Change log: per entity, the chunk of each change and the value it took.
#[derive(Default, Clone)]
struct Log { changes: std::collections::BTreeMap<String, Vec<(usize, String)>> }

impl Log {
    fn record(&mut self, entity: &str, chunk: usize, value: &str) {
        self.changes.entry(entity.to_string()).or_default().push((chunk, value.to_string()));
    }
    fn age(&self, entity: &str, last_chunk: usize) -> Age {
        match self.changes.get(entity).and_then(|v| v.last()) { Some((c, _)) => Age::Chunks(last_chunk - c), None => Age::Untouched }
    }
    fn count(&self, entity: &str) -> usize { self.changes.get(entity).map_or(0, |v| v.len()) }
    /// Values the entity held before its current one (opening value included).
    fn earlier(&self, entity: &str, opening: &str) -> Vec<String> {
        let mut out = vec![opening.to_string()];
        if let Some(v) = self.changes.get(entity) { for (_, x) in &v[..v.len().saturating_sub(1)] { out.push(x.clone()); } }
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
    Question { kind, text, candidates: options, gold, age, stale, changes }
}

fn yes_no(kind: &'static str, text: String, yes: bool, age: Age, changes: usize, stale_is_wrong_answer: bool) -> Question {
    let candidates = vec!["yes".to_string(), "no".to_string()];
    let gold = if yes { 0 } else { 1 };
    Question { kind, text, candidates, gold, age, stale: if stale_is_wrong_answer { vec![1 - gold] } else { vec![] }, changes }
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

fn inventory(rng: &mut SimpleRng, n_events: usize, split: Split) -> Episode {
    let mut loc: Vec<Option<usize>> = (0..ITEMS.len()).map(|_| Some(rng.below(CONTAINERS.len()))).collect();
    let opening_loc = loc.clone();
    let opening: Vec<String> = ITEMS.iter().zip(&loc).map(|(i, c)| format!("The {i} is in {}.", CONTAINERS[c.unwrap()])).collect();
    let mut log = Log::default();
    let mut chunks = vec![opening];
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let live: Vec<usize> = (0..ITEMS.len()).filter(|&i| loc[i].is_some()).collect();
        let i = *pick(rng, &live);
        let a = *pick(rng, &ACTORS);
        let from = loc[i].unwrap();
        if live.len() > 9 && rng.below(10) == 0 {
            loc[i] = None;
            chunks[chunk].push(fill(template(rng, split, &T_GONE), &[("{A}", a), ("{I}", ITEMS[i])]));
            log.record(ITEMS[i], chunk, GONE);
            log.record(CONTAINERS[from], chunk, "");
        } else {
            let to = (from + 1 + rng.below(CONTAINERS.len() - 1)) % CONTAINERS.len();
            loc[i] = Some(to);
            chunks[chunk].push(fill(template(rng, split, &T_MOVE), &[("{A}", a), ("{I}", ITEMS[i]), ("{F}", CONTAINERS[from]), ("{T}", CONTAINERS[to])]));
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
        all.push(mcq("where", format!("Where is the {item}?"), opts, &gold, &earlier, log.age(item, last), log.count(item), rng));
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
        all.push(yes_no("in", format!("Is the {item} in {}?", CONTAINERS[c]), yes, log.age(item, last), log.count(item), !yes));
    }
    for (c, name) in CONTAINERS.iter().enumerate() {
        let n = loc.iter().filter(|l| **l == Some(c)).count();
        let opts: Vec<String> = ["0", "1", "2", "3", "4", "5+"].iter().map(|s| s.to_string()).collect();
        let gold = if n >= 5 { "5+".to_string() } else { n.to_string() };
        all.push(mcq("count", format!("How many items are in {name}?"), opts, &gold, &[], log.age(name, last), log.count(name), rng));
    }
    let state = ITEMS.iter().zip(&loc).map(|(i, l)| format!("{i}: {}", l.map_or("gone", |c| CONTAINERS[c]))).collect::<Vec<_>>().join("; ");
    Episode { domain: Domain::Inventory, chunks, state, questions: stratify(all, rng) }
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
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let r = rng.below(10);
        if r == 0 && next_sub < SUBDIRS.len() {
            let t = SUBDIRS[next_sub];
            next_sub += 1;
            dirs.push(t.to_string());
            chunks[chunk].push(fill(template(rng, split, &T_MKDIR), &[("{T}", t)]));
            log.record(t, chunk, "");
            continue;
        }
        let k = rng.below(fs.len());
        let (d, f) = fs[k].clone();
        let others: Vec<String> = dirs.iter().filter(|x| **x != d && !fs.contains(&((*x).clone(), f.clone()))).cloned().collect();
        if (r <= 2 && fs.len() > 8) || others.is_empty() {
            fs.remove(k);
            chunks[chunk].push(fill(template(rng, split, &T_RM), &[("{D}", &d), ("{F}", &f)]));
            log.record(&f, chunk, "");
            log.record(&d, chunk, "");
        } else {
            let t = pick(rng, &others).clone();
            let copy = r <= 4;
            if !copy { fs.remove(k); }
            fs.push((t.clone(), f.clone()));
            let ts = if copy { &T_CP } else { &T_MV };
            chunks[chunk].push(fill(template(rng, split, ts), &[("{D}", &d), ("{F}", &f), ("{T}", &t)]));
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
    Episode { domain: Domain::Files, chunks, state, questions: stratify(all, rng) }
}

// ─── PEOPLE ─────────────────────────────────────────────────

const PEOPLE: [&str; 8] = ["Mira", "Kalin", "Tomas", "Ana", "Joon", "Ifeoma", "Ravi", "Sanna"];
const PLACES: [&str; 6] = ["the office", "the café", "the gym", "the library", "the station", "home"];
const T_GO: [&str; 4] = ["{P} left {F} and went to {T}.", "{P} is at {T} now, having left {F}.", "From {F}, {P} headed over to {T}.", "{P}: {F} -> {T}."];
const T_JOIN: [&str; 4] = ["{P} joined {Q} at {T}.", "{P} went to meet {Q} at {T}.", "{Q} was at {T}, and {P} came along there.", "{P} -> {T} (with {Q})."];
const T_MGR: [&str; 4] = ["{Q} is now {P}'s manager.", "{P} reports to {Q} from today.", "{P}'s new manager is {Q}.", "Org change: {P} -> manager {Q}."];

fn people(rng: &mut SimpleRng, n_events: usize, split: Split) -> Episode {
    let n = PEOPLE.len();
    let mut at: Vec<usize> = (0..n).map(|_| rng.below(PLACES.len())).collect();
    let mut mgr: Vec<usize> = (0..n).map(|i| (i + 1 + rng.below(n - 1)) % n).collect();
    let (open_at, open_mgr) = (at.clone(), mgr.clone());
    let mut opening: Vec<String> = (0..n).map(|i| format!("{} is at {}.", PEOPLE[i], PLACES[at[i]])).collect();
    opening.extend((0..n).map(|i| format!("{}'s manager is {}.", PEOPLE[i], PEOPLE[mgr[i]])));
    let mut log = Log::default();
    let mut chunks = vec![opening];
    for e in 0..n_events {
        let chunk = 1 + e / EVENTS_PER_CHUNK;
        if chunks.len() <= chunk { chunks.push(Vec::new()); }
        let p = rng.below(n);
        let key_at = format!("{}@", PEOPLE[p]);
        let key_mgr = format!("{}^", PEOPLE[p]);
        match rng.below(10) {
            0 | 1 => {
                let q = (p + 1 + rng.below(n - 1)) % n;
                if q == mgr[p] { continue; }
                mgr[p] = q;
                chunks[chunk].push(fill(template(rng, split, &T_MGR), &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q])]));
                log.record(&key_mgr, chunk, PEOPLE[q]);
            }
            2 | 3 => {
                let q = (p + 1 + rng.below(n - 1)) % n;
                if at[q] == at[p] { continue; }
                at[p] = at[q];
                chunks[chunk].push(fill(template(rng, split, &T_JOIN), &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q]), ("{T}", PLACES[at[p]])]));
                log.record(&key_at, chunk, PLACES[at[p]]);
            }
            _ => {
                let from = at[p];
                let to = (from + 1 + rng.below(PLACES.len() - 1)) % PLACES.len();
                at[p] = to;
                chunks[chunk].push(fill(template(rng, split, &T_GO), &[("{P}", PEOPLE[p]), ("{F}", PLACES[from]), ("{T}", PLACES[to])]));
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
        all.push(mcq("where", format!("Where is {} now?", PEOPLE[i]), places.clone(), PLACES[at[i]], &earlier_at, log.age(&ka, last), log.count(&ka), rng));
        let others: Vec<String> = (0..n).filter(|&j| j != i).map(|j| PEOPLE[j].to_string()).collect();
        let earlier_m = log.earlier(&km, PEOPLE[open_mgr[i]]);
        all.push(mcq("manager", format!("Who manages {} now?", PEOPLE[i]), others, PEOPLE[mgr[i]], &earlier_m, log.age(&km, last), log.count(&km), rng));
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
    Episode { domain: Domain::People, chunks, state, questions: stratify(all, rng) }
}

/// One episode of `domain` with `n_events` events (40, 60 or 80 in the
/// registration), rendered for `split`.
pub fn episode(domain: Domain, seed: u64, n_events: usize, split: Split) -> Episode {
    let mut rng = SimpleRng::new(seed);
    match domain {
        Domain::Inventory => inventory(&mut rng, n_events, split),
        Domain::Files => files(&mut rng, n_events, split),
        Domain::People => people(&mut rng, n_events, split),
    }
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
}

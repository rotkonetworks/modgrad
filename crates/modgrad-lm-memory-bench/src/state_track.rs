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

fn fill(t: &str, kv: &[(&str, &str)]) -> String {
    let mut s = t.to_string();
    for (k, v) in kv { s = s.replace(k, v); }
    s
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

fn inventory(rng: &mut SimpleRng, n_events: usize, split: Split) -> Episode {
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
            chunks[chunk].push(fill(template(rng, split, &T_GONE), &[("{A}", a), ("{I}", ITEMS[i])]));
            log.lines += 1;
            log.record(ITEMS[i], chunk, GONE);
            log.record(CONTAINERS[from], chunk, "");
        } else {
            let to = (from + 1 + rng.below(CONTAINERS.len() - 1)) % CONTAINERS.len();
            loc[i] = Some(to);
            chunks[chunk].push(fill(template(rng, split, &T_MOVE), &[("{A}", a), ("{I}", ITEMS[i]), ("{F}", CONTAINERS[from]), ("{T}", CONTAINERS[to])]));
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

fn people(rng: &mut SimpleRng, n_events: usize, split: Split) -> Episode {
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
                chunks[chunk].push(fill(template(rng, split, &T_MGR), &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q])]));
                log.lines += 1;
                log.record(&key_mgr, chunk, PEOPLE[q]);
            }
            2 | 3 => {
                let q = (p + 1 + rng.below(n - 1)) % n;
                if at[q] == at[p] { continue; }
                at[p] = at[q];
                chunks[chunk].push(fill(template(rng, split, &T_JOIN), &[("{P}", PEOPLE[p]), ("{Q}", PEOPLE[q]), ("{T}", PLACES[at[p]])]));
                log.lines += 1;
                log.record(&key_at, chunk, PLACES[at[p]]);
            }
            _ => {
                let from = at[p];
                let to = (from + 1 + rng.below(PLACES.len() - 1)) % PLACES.len();
                at[p] = to;
                chunks[chunk].push(fill(template(rng, split, &T_GO), &[("{P}", PEOPLE[p]), ("{F}", PLACES[from]), ("{T}", PLACES[to])]));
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
pub fn episode(domain: Domain, seed: u64, n_events: usize, split: Split) -> Episode {
    let mut rng = SimpleRng::new(seed);
    match domain {
        Domain::Inventory => inventory(&mut rng, n_events, split),
        Domain::Files => files(&mut rng, n_events, split),
        Domain::People => people(&mut rng, n_events, split),
    }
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
pub struct Unit { pub domain: Domain, pub index: usize, pub n_events: usize, pub seed: u64, pub ep: Episode }

impl Unit {
    /// The WRONG-EPISODE group: same domain, same event count.
    pub fn group(&self) -> u64 { self.n_events as u64 * 3 + self.domain.index() }
    pub fn events(&self) -> &[Vec<String>] { &self.ep.chunks[1..] }
}

/// `n` test-split episodes per domain; episode `i` has `events[i % len]`
/// events and seed `Rng::keyed(seed, 100 + domain, i)`.
pub fn build(domains: &[Domain], n: usize, events: &[usize], seed: u64) -> Vec<Unit> { build_split(domains, n, events, seed, Split::Test) }

/// [`build`] for either split (selection runs on Train with another seed).
pub fn build_split(domains: &[Domain], n: usize, events: &[usize], seed: u64, split: Split) -> Vec<Unit> {
    domains.iter().flat_map(|&d| (0..n).map(move |i| {
        let s = Rng::keyed(seed, 100 + d.index(), i as u64).next_u64();
        let ne = events[i % events.len()];
        Unit { domain: d, index: i, n_events: ne, seed: s, ep: episode(d, s, ne, split) }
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

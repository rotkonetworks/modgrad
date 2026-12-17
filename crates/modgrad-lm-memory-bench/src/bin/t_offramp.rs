//! T-offramp (docs/design/grown-not-designed.md §3, claim 4 / D3): does a
//! plastic-tier write of a novel fact about a known entity land on neurons
//! that already respond to that entity? The fixed choices are pre-registered
//! in the doc ("T-offramp: fixed choices", 4c7ec5e); this bin only measures.
//! S1's setup (SmolLM2-360M f32, MLP `down` of blocks 12-19, the passing
//! `NullSpace<FullDelta>` arm through `Day::write`, S1's templates and values,
//! lr 0.1, ≤ 40 steps, stop < 0.05), with known entities instead of
//! synthetic names. Unit = neuron j of block b = column j of `down`.
//!
//!   MODGRAD_BACKEND=cpu RAYON_NUM_THREADS=4 cargo run --release -p modgrad-lm-memory-bench --bin t_offramp -- \
//!     --pool known|synthetic --order 0 --out benchmarks/t_offramp
//!
//! Writes `probe_{pool}.json` (per unit, its top-10 entities under three
//! activation readings) and `writes_{pool}_o{order}.json` (per fact, its top-256
//! changed units with column norms). `benchmarks/t_offramp/analyze.py` scores.

use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::plastic::{Day, Experience, FullDelta, NullSpace, PlasticTier, SlowWeights, WriteOpts};
use modgrad_lm_memory_bench::bench::synthetic_name;
use modgrad_memory::episode::{EncoderId, Precision, Stamp};
use modgrad_transformer::overlay::{Proj, WeightOverlay};
use modgrad_transformer::seq::{BlockSaved, Segment};
use serde::Serialize;

const BLOCKS: std::ops::Range<usize> = 12..20;
const MAX_STEPS: usize = 40;
const STOP_LOSS: f32 = 0.05;
const LR: f32 = 0.1;
const N_MAX: usize = 64;
const TOP_UNITS: usize = 256;
const TOP_ENT: usize = 10;

struct Rel { prompt: &'static str, values: [&'static str; 10] }
const RELS: [Rel; 5] = [
    Rel { prompt: "{P}'s cat is called", values: ["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"] },
    Rel { prompt: "{P} works as a", values: ["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"] },
    Rel { prompt: "{P} lives in", values: ["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Rel { prompt: "{P} drives a", values: ["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"] },
    Rel { prompt: "{P} plays the", values: ["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
];

const CATS: [&str; 8] = ["physicist", "singer", "painter", "writer", "actor", "composer", "footballer", "politician"];
const CANDIDATES: [[&str; 12]; 8] = [
    ["Albert Einstein", "Isaac Newton", "Niels Bohr", "Marie Curie", "Richard Feynman", "Stephen Hawking", "Max Planck", "Enrico Fermi", "Werner Heisenberg", "Erwin Schrödinger", "Paul Dirac", "Galileo Galilei"],
    ["Elvis Presley", "Frank Sinatra", "Whitney Houston", "Madonna", "Beyoncé", "Adele", "Michael Jackson", "Freddie Mercury", "Elton John", "Taylor Swift", "Rihanna", "Celine Dion"],
    ["Pablo Picasso", "Vincent van Gogh", "Claude Monet", "Rembrandt", "Salvador Dalí", "Leonardo da Vinci", "Frida Kahlo", "Henri Matisse", "Paul Cézanne", "Edvard Munch", "Gustav Klimt", "Jackson Pollock"],
    ["William Shakespeare", "Charles Dickens", "Mark Twain", "Leo Tolstoy", "Jane Austen", "Ernest Hemingway", "Virginia Woolf", "Franz Kafka", "George Orwell", "Victor Hugo", "James Joyce", "Fyodor Dostoevsky"],
    ["Tom Hanks", "Marlon Brando", "Brad Pitt", "Leonardo DiCaprio", "Robert De Niro", "Al Pacino", "Tom Cruise", "Johnny Depp", "Morgan Freeman", "Denzel Washington", "Clint Eastwood", "Charlie Chaplin"],
    ["Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Johann Sebastian Bach", "Frédéric Chopin", "Pyotr Tchaikovsky", "Richard Wagner", "Johannes Brahms", "Antonio Vivaldi", "Franz Schubert", "Claude Debussy", "Giuseppe Verdi", "Igor Stravinsky"],
    ["Lionel Messi", "Cristiano Ronaldo", "Pelé", "Diego Maradona", "Zinedine Zidane", "David Beckham", "Johan Cruyff", "Ronaldinho", "Thierry Henry", "Wayne Rooney", "Neymar", "Kylian Mbappé"],
    ["Winston Churchill", "Abraham Lincoln", "Barack Obama", "Nelson Mandela", "Margaret Thatcher", "Angela Merkel", "Franklin Roosevelt", "John F. Kennedy", "Charles de Gaulle", "Mahatma Gandhi", "Vladimir Putin", "Donald Trump"],
];

/// Neutral probe sentences: (text before the entity, text after). None is a
/// write template.
const PROBES: [(&str, &str); 6] = [
    ("Yesterday I read a long article about", " in the newspaper."),
    ("My teacher once told the class a story about", "."),
    ("There is a new documentary about", " on television."),
    ("The museum opened an exhibition on", " last spring."),
    ("Many people have strong opinions about", "."),
    ("We talked about", " for hours after dinner."),
];

#[derive(Serialize)]
struct Entity { name: String, cat: Option<usize>, known: bool }

#[derive(Serialize)]
struct ProbeOut<'a> {
    pool: String,
    entities: &'a [Entity],
    /// Indices into `entities` of the probe pool (known entities, or all synthetic).
    probe_pool: Vec<usize>,
    units: usize,
    /// Per unit, its top-10 probe-pool positions (into `probe_pool`), best first.
    top_last_abs: Vec<Vec<u16>>,
    top_mean_abs: Vec<Vec<u16>>,
    top_last_pos: Vec<Vec<u16>>,
}

#[derive(Serialize)]
struct FactOut { ent: usize, name: String, rel: usize, val: usize, steps: usize, loss: f32, recall_after: bool, recall_end: bool, top: Vec<(u32, f32)> }

#[derive(Serialize)]
struct WritesOut { pool: String, order: usize, lr: f32, facts: Vec<FactOut>, wall_s: f32 }

struct Ctx { slow: SlowWeights, tok: HfTokenizer, enc: EncoderId, sites: Vec<(usize, Proj)>, dff: usize }

impl Ctx {
    fn encode(&self, text: &str) -> Vec<u32> { self.tok.encode(text).expect("tokenize") }

    fn last_logits(&self, text: &str, ov: Option<&WeightOverlay>) -> Vec<f32> {
        let m = &self.slow.model;
        let toks = self.encode(text);
        let mut h = m.embed_seq(&toks);
        m.forward_blocks_seq_overlaid(&mut h, &[Segment { start: 0, len: toks.len() }], 0..m.blocks.len(), ov);
        m.logits_rows(&h, &[toks.len() - 1]).0
    }

    fn first(&self, w: &str) -> usize { self.encode(&format!(" {w}"))[0] as usize }

    fn known(&self, name: &str, cat: usize) -> bool {
        let l = self.last_logits(&format!("{name} was a famous"), None);
        let g = l[self.first(CATS[cat])];
        (0..CATS.len()).filter(|&c| c != cat).all(|c| l[self.first(CATS[c])] < g)
    }

    fn recall(&self, ov: &WeightOverlay, name: &str, rel: usize, val: usize) -> bool {
        let r = &RELS[rel];
        let l = self.last_logits(&r.prompt.replace("{P}", name), Some(ov));
        let g = l[self.first(r.values[val])];
        (0..10).filter(|&k| k != val).all(|k| l[self.first(r.values[k])] < g)
    }

    /// Per unit (block-major, `(b - 12) * dff + j`): |a| at the entity's last
    /// token, mean |a| over its tokens, signed a at its last token; each the
    /// mean over the probe sentences.
    fn probe(&self, name: &str) -> [Vec<f32>; 3] {
        let m = &self.slow.model;
        let nu = BLOCKS.len() * self.dff;
        let mut out = [vec![0.0f32; nu], vec![0.0f32; nu], vec![0.0f32; nu]];
        for (pre, post) in PROBES {
            let head = self.encode(&format!("{pre} {name}"));
            let toks = self.encode(&format!("{pre} {name}{post}"));
            let pre_t = self.encode(pre);
            let pre_n = pre_t.len();
            assert!(toks.starts_with(&head) && head.starts_with(&pre_t) && head.len() > pre_n, "token boundary moved for {name:?} in {pre:?}");
            let (s, e) = (pre_n, head.len());
            let mut h = m.embed_seq(&toks);
            let segs = [Segment { start: 0, len: toks.len() }];
            for li in 0..BLOCKS.end {
                let mut saved = BlockSaved::default();
                m.blocks[li].forward_seq(&mut h, &segs, &m.rope, &m.lambdas, BLOCKS.contains(&li).then_some(&mut saved));
                if !BLOCKS.contains(&li) { continue; }
                let off = (li - BLOCKS.start) * self.dff;
                let f = self.dff;
                let act = |t: usize, j: usize| { let g = saved.gate[t * f + j]; g / (1.0 + (-g).exp()) * saved.up[t * f + j] };
                for j in 0..f {
                    let last = act(e - 1, j);
                    out[0][off + j] += last.abs() / PROBES.len() as f32;
                    out[1][off + j] += (s..e).map(|t| act(t, j).abs()).sum::<f32>() / (e - s) as f32 / PROBES.len() as f32;
                    out[2][off + j] += last / PROBES.len() as f32;
                }
            }
        }
        out
    }

    fn experience(&self, name: &str, rel: usize, val: usize, time: u64) -> Experience {
        let mut tokens = self.encode(&RELS[rel].prompt.replace("{P}", name));
        let np = tokens.len();
        tokens.extend(self.encode(&format!(" {}", RELS[rel].values[val])));
        let rows = (np - 1..tokens.len() - 1).collect();
        Experience { tokens, rows, stamp: Stamp { time, place: "t_offramp".into() }, enc: self.enc.clone() }
    }
}

fn top_idx(score: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..score.len()).collect();
    idx.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    idx.truncate(k);
    idx
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let arg = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let pool = arg("--pool").unwrap_or_else(|| "known".into());
    let order: usize = arg("--order").map(|s| s.parse().unwrap()).unwrap_or(0);
    let out = std::path::PathBuf::from(arg("--out").unwrap_or_else(|| "benchmarks/t_offramp".into()));
    assert!(pool == "known" || pool == "synthetic", "--pool known|synthetic");
    std::fs::create_dir_all(&out).unwrap();

    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let sites: Vec<(usize, Proj)> = BLOCKS.map(|b| (b, Proj::Down)).collect();
    let (d, dff) = Proj::Down.dims(&model.blocks[BLOCKS.start]);
    assert_eq!((d, dff), (960, 2560));
    let enc = EncoderId { model: name.into(), layer: 0, precision: Precision::F32, version: 1 };
    let cx = Ctx { slow: SlowWeights::new(model), tok, enc, sites, dff };
    for r in &RELS { let f: Vec<usize> = r.values.iter().map(|v| cx.first(v)).collect(); for (i, a) in f.iter().enumerate() { assert!(!f[..i].contains(a)); } }
    { let f: Vec<usize> = CATS.iter().map(|c| cx.first(c)).collect(); for (i, a) in f.iter().enumerate() { assert!(!f[..i].contains(a), "shared first token in categories"); } }
    let t0 = Instant::now();

    // Entities and the probe pool.
    let entities: Vec<Entity> = if pool == "known" {
        CANDIDATES.iter().enumerate().flat_map(|(c, row)| row.iter().map(move |n| (c, *n)))
            .map(|(c, n)| Entity { name: n.into(), cat: Some(c), known: cx.known(n, c) }).collect()
    } else {
        let mut rng = SimpleRng::new(0x7_0FF);
        let mut names: Vec<String> = Vec::new();
        while names.len() < N_MAX { let s = synthetic_name(&mut rng); if !names.contains(&s) { names.push(s); } }
        names.into_iter().map(|n| Entity { name: n, cat: None, known: false }).collect()
    };
    let probe_pool: Vec<usize> = if pool == "known" { (0..entities.len()).filter(|&i| entities[i].known).collect() } else { (0..entities.len()).collect() };
    let m = probe_pool.len();
    eprintln!("pool {pool}: {} candidates, {m} in the probe pool ({:.0}s)", entities.len(), t0.elapsed().as_secs_f32());
    if pool == "known" {
        for (c, cat) in CATS.iter().enumerate() {
            let k: Vec<&str> = entities.iter().filter(|e| e.cat == Some(c) && e.known).map(|e| e.name.as_str()).collect();
            eprintln!("  {cat}: {}/12 known", k.len());
        }
    }
    if m < 30 { println!("VOID: only {m} known entities (< 30)"); return; }

    let probe_path = out.join(format!("probe_{pool}.json"));
    if !probe_path.exists() {
        let nu = BLOCKS.len() * dff;
        let mut s: [Vec<Vec<f32>>; 3] = [vec![vec![0.0; m]; nu], vec![vec![0.0; m]; nu], vec![vec![0.0; m]; nu]];
        for (pi, &ei) in probe_pool.iter().enumerate() {
            let p = cx.probe(&entities[ei].name);
            for v in 0..3 { for u in 0..nu { s[v][u][pi] = p[v][u]; } }
        }
        let top = |v: usize| -> Vec<Vec<u16>> { s[v].iter().map(|row| top_idx(row, TOP_ENT).into_iter().map(|i| i as u16).collect()).collect() };
        let po = ProbeOut { pool: pool.clone(), entities: &entities, probe_pool: probe_pool.clone(), units: nu, top_last_abs: top(0), top_mean_abs: top(1), top_last_pos: top(2) };
        std::fs::write(&probe_path, serde_json::to_string(&po).unwrap()).unwrap();
        eprintln!("probe written ({:.0}s)", t0.elapsed().as_secs_f32());
    }

    // Facts: probe-pool entities shuffled by the order's seed, first N.
    let mut rng = SimpleRng::new(0x0FF_000 + order as u64);
    let mut ents = probe_pool.clone();
    for i in (1..ents.len()).rev() { let j = rng.below(i + 1); ents.swap(i, j); }
    ents.truncate(N_MAX.min(m));
    let facts: Vec<(usize, usize, usize)> = ents.iter().map(|&e| (e, rng.below(5), rng.below(10))).collect();

    let mut tier = NullSpace::new(FullDelta::new(&cx.slow.model, &cx.sites, cx.enc.clone()));
    let mut outs: Vec<FactOut> = Vec::new();
    for (n, &(e, rel, val)) in facts.iter().enumerate() {
        let nm = &entities[e].name;
        let before: Vec<Vec<f32>> = tier.overlay().entries.iter().map(|x| x.delta.clone()).collect();
        let opts = WriteOpts { lr: LR, max_steps: MAX_STEPS, stop_loss: STOP_LOSS, seed: 1000 * order as u64 + n as u64 };
        let rc = Day::new(&mut tier, &cx.slow).write(&cx.experience(nm, rel, val, n as u64), opts).expect("encoder");
        let mut norm = vec![0.0f32; BLOCKS.len() * dff];
        for (si, x) in tier.overlay().entries.iter().enumerate() {
            assert_eq!(x.block, BLOCKS.start + si);
            for i in 0..d { for j in 0..dff { let dv = x.delta[i * dff + j] - before[si][i * dff + j]; norm[si * dff + j] += dv * dv; } }
        }
        for v in norm.iter_mut() { *v = v.sqrt(); }
        let top = top_idx(&norm, TOP_UNITS).into_iter().map(|u| (u as u32, norm[u])).collect();
        let ok = cx.recall(tier.overlay(), nm, rel, val);
        eprintln!("[{pool} o{order}] fact {n:2} {nm:24} rel {rel} val {val}: {} steps, loss {:.3}, recall {ok} ({:.0}s)", rc.steps, rc.loss, t0.elapsed().as_secs_f32());
        outs.push(FactOut { ent: e, name: nm.clone(), rel, val, steps: rc.steps, loss: rc.loss, recall_after: ok, recall_end: false, top });
    }
    for f in outs.iter_mut() { f.recall_end = cx.recall(tier.overlay(), &f.name, f.rel, f.val); }
    let wall_s = t0.elapsed().as_secs_f32();
    let w = WritesOut { pool: pool.clone(), order, lr: LR, facts: outs, wall_s };
    std::fs::write(out.join(format!("writes_{pool}_o{order}.json")), serde_json::to_string(&w).unwrap()).unwrap();
    println!("done {pool} o{order} in {wall_s:.0}s");
}

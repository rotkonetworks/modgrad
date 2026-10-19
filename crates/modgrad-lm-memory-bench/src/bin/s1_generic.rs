//! S1 (ctm-lm.md §15) through the plastic-tier API: `s1_forgetting`'s
//! protocol (facts, lr pilot, steps per write, recall, drift) run by one
//! function generic over `T: PlasticTier`, writing through `Day`. Its stdout
//! is `s1_forgetting`'s, line for line (the equivalence check against
//! benchmarks/s1_forgetting/smoke.txt); stderr adds full-precision drift.
//!   cargo run --release -p modgrad-lm-memory-bench --bin s1_generic   (S1_ORDERS, S1_FACTS)

use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_io::hf_llama::{hf_cache_snapshot, load_hf_llama_family};
use modgrad_io::tokenizer::HfTokenizer;
use modgrad_lm_memory::plastic::{Day, Experience, FullDelta, LoraWrite, MainWrite, NullSpace, PlasticTier, SlowWeights, WriteOpts};
use modgrad_lm_memory_bench::bench::{synthetic_name, CALIBRATION};
use modgrad_memory::episode::{EncoderId, Precision, Stamp};
use modgrad_transformer::overlay::{Proj, WeightOverlay};
use modgrad_transformer::seq::{cross_entropy_rows, Segment};

const BLOCKS: std::ops::Range<usize> = 12..20;
const RANK: usize = 8;
const MAX_STEPS: usize = 40;
const STOP_LOSS: f32 = 0.05;
const CHECK: [usize; 7] = [1, 2, 4, 8, 16, 32, 64];
const LRS: [f32; 7] = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0];

struct Rel { prompt: &'static str, question: &'static str, values: [&'static str; 10] }
const RELS: [Rel; 5] = [
    Rel { prompt: "{P}'s cat is called", question: "What is {P}'s cat called?", values: ["Pepper", "Mochi", "Biscuit", "Luna", "Ziggy", "Tofu", "Pumpkin", "Nugget", "Clover", "Basil"] },
    Rel { prompt: "{P} works as a", question: "What does {P} do for a living?", values: ["dentist", "pilot", "carpenter", "librarian", "chemist", "plumber", "journalist", "baker", "surveyor", "nurse"] },
    Rel { prompt: "{P} lives in", question: "Which city does {P} live in?", values: ["Lisbon", "Osaka", "Nairobi", "Tallinn", "Bishkek", "Quito", "Bergen", "Hanoi", "Porto", "Adelaide"] },
    Rel { prompt: "{P} drives a", question: "What make of car does {P} drive?", values: ["Volvo", "Subaru", "Fiat", "Skoda", "Mazda", "Peugeot", "Kia", "Saab", "Lancia", "Dacia"] },
    Rel { prompt: "{P} plays the", question: "Which instrument does {P} play?", values: ["violin", "cello", "flute", "trumpet", "harp", "drums", "oboe", "banjo", "saxophone", "clarinet"] },
];

#[derive(Clone)]
struct Fact { name: String, rel: usize, val: usize }

fn facts(n: usize, seed: u64) -> Vec<Fact> {
    let mut rng = SimpleRng::new(seed);
    let mut names: Vec<String> = Vec::new();
    while names.len() < n { let s = synthetic_name(&mut rng); if !names.contains(&s) { names.push(s); } }
    names.into_iter().map(|name| Fact { name, rel: rng.below(5), val: rng.below(10) }).collect()
}

struct S1 { slow: SlowWeights, tok: HfTokenizer, enc: EncoderId, sites: Vec<(usize, Proj)> }

impl S1 {
    fn encode(&self, text: &str) -> Vec<u32> { self.tok.encode(text).expect("tokenize") }

    /// The fact as an experience: prompt + value, loss on the value tokens.
    fn experience(&self, f: &Fact, time: u64) -> Experience {
        let mut tokens = self.encode(&RELS[f.rel].prompt.replace("{P}", &f.name));
        let np = tokens.len();
        tokens.extend(self.encode(&format!(" {}", RELS[f.rel].values[f.val])));
        let rows = (np - 1..tokens.len() - 1).collect();
        Experience { tokens, rows, stamp: Stamp { time, place: "s1".into() }, enc: self.enc.clone() }
    }

    fn write<T: PlasticTier>(&self, t: &mut T, f: &Fact, time: u64, lr: f32, seed: u64) -> usize {
        let opts = WriteOpts { lr, max_steps: MAX_STEPS, stop_loss: STOP_LOSS, seed };
        Day::new(t, &self.slow).write(&self.experience(f, time), opts).expect("encoder").steps
    }

    fn recall(&self, ov: &WeightOverlay, f: &Fact, paraphrase: bool) -> bool {
        let m = &self.slow.model;
        let r = &RELS[f.rel];
        let text = if paraphrase { format!("Q: {}\nA:", r.question.replace("{P}", &f.name)) } else { r.prompt.replace("{P}", &f.name) };
        let toks = self.encode(&text);
        let mut h = m.embed_seq(&toks);
        m.forward_blocks_seq_overlaid(&mut h, &[Segment { start: 0, len: toks.len() }], 0..m.blocks.len(), Some(ov));
        let l = m.logits_rows(&h, &[toks.len() - 1]).0;
        let first = |v: &str| self.encode(&format!(" {v}"))[0] as usize;
        let g = l[first(r.values[f.val])];
        (0..10).filter(|&k| k != f.val).all(|k| l[first(r.values[k])] < g)
    }

    fn calib_nll(&self, ov: Option<&WeightOverlay>) -> f32 {
        let m = &self.slow.model;
        let vocab = m.config.vocab_size.get();
        let (mut tot, mut n) = (0.0f32, 0usize);
        for s in &CALIBRATION[..8] {
            let t = self.encode(s);
            let mut h = m.embed_seq(&t);
            m.forward_blocks_seq_overlaid(&mut h, &[Segment { start: 0, len: t.len() }], 0..m.blocks.len(), ov);
            let rows: Vec<usize> = (0..t.len() - 1).collect();
            let (logits, _) = m.logits_rows(&h, &rows);
            let (loss, _) = cross_entropy_rows(&logits, &t[1..], vocab);
            tot += loss * rows.len() as f32;
            n += rows.len();
        }
        tot / n as f32
    }

    /// One arm: `make(seed)` builds a fresh tier.
    fn arm<T: PlasticTier>(&self, name: &str, make: impl Fn(u64) -> T, orders: usize, nfacts: usize, nll0: f32, t0: Instant) {
        // Pilot: smallest learning rate that writes 4 other facts.
        let pilot = facts(4, 0x9170);
        let lr = LRS.iter().copied().find(|&c| {
            let mut t = make(1);
            pilot.iter().enumerate().all(|(i, f)| self.write(&mut t, f, i as u64, c, 7 + i as u64) < MAX_STEPS)
        });
        let Some(lr) = lr else { println!("{name}: no learning rate in {LRS:?} writes the pilot facts → FAIL"); return; };
        eprintln!("{name}: lr {lr} ({:.0}s)", t0.elapsed().as_secs_f32());

        let mut early = vec![0.0f32; CHECK.len()];
        let mut all = vec![0.0f32; CHECK.len()];
        let mut drift = vec![0.0f32; CHECK.len()];
        let (mut para, mut steps_tot, mut unwritten) = (0.0f32, 0usize, 0.0f32);
        for o in 0..orders {
            let fs = facts(nfacts, 0x51_000 + o as u64);
            let mut t = make(100 + o as u64);
            unwritten += fs.iter().filter(|f| self.recall(t.overlay(), f, false)).count() as f32 / fs.len() as f32;
            for (n, f) in fs.iter().enumerate() {
                steps_tot += self.write(&mut t, f, n as u64, lr, 1000 * o as u64 + n as u64);
                if let Some(ci) = CHECK.iter().position(|&c| c == n + 1) {
                    let ov = t.overlay();
                    let e = fs[..(n + 1).min(8)].iter().filter(|f| self.recall(ov, f, false)).count() as f32 / (n + 1).min(8) as f32;
                    let a = fs[..=n].iter().filter(|f| self.recall(ov, f, false)).count() as f32 / (n + 1) as f32;
                    early[ci] += e;
                    all[ci] += a;
                    drift[ci] += self.calib_nll(Some(ov)) - nll0;
                    if n + 1 == nfacts { para += fs.iter().filter(|f| self.recall(ov, f, true)).count() as f32 / fs.len() as f32; }
                }
            }
            eprintln!("{name} order {o} done ({:.0}s)", t0.elapsed().as_secs_f32());
        }
        let k = orders as f32;
        println!("{name} (lr {lr}; mean steps per write {:.1}; unwritten recall {:.1}):", steps_tot as f32 / (orders * nfacts) as f32, 100.0 * unwritten / k);
        println!("   n | EARLY | ALL   | DRIFT");
        for (ci, &c) in CHECK.iter().enumerate().filter(|(_, c)| **c <= nfacts) {
            println!("  {c:2} | {:5.1} | {:5.1} | {:+.3}", 100.0 * early[ci] / k, 100.0 * all[ci] / k, drift[ci] / k);
            eprintln!("{name} n {c}: drift {:+.9} (steps total {steps_tot})", drift[ci] / k);
        }
        let last = CHECK.iter().position(|&c| c == nfacts);
        let pass = last.is_some_and(|ci| 100.0 * early[ci] / k >= 75.0 && 100.0 * all[ci] / k >= 75.0 && drift[ci] / k <= 0.05);
        println!("  PARAPHRASE at n = {nfacts}: {:.1} | {name}: {}", 100.0 * para / k, if pass { "PASS" } else { "FAIL" });
    }
}

fn main() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|s| s.parse().ok()).unwrap_or(d);
    let (orders, nfacts) = (env("S1_ORDERS", 4), env("S1_FACTS", 64));
    let name = "HuggingFaceTB/SmolLM2-360M";
    let snap = hf_cache_snapshot(name).expect("snapshot");
    let tok = HfTokenizer::from_file(snap.join("tokenizer.json").to_str().unwrap()).unwrap();
    let model = load_hf_llama_family(&snap, 512, None).unwrap();
    let d = model.config.model_dim.get();
    let sites: Vec<(usize, Proj)> = BLOCKS.map(|b| (b, Proj::Down)).collect();
    let dff = Proj::Down.dims(&model.blocks[BLOCKS.start]).1;
    let enc = EncoderId { model: name.into(), layer: 0, precision: Precision::F32, version: 1 };
    let s = S1 { slow: SlowWeights::new(model), tok, enc, sites };
    for r in &RELS { let f: Vec<u32> = r.values.iter().map(|v| s.encode(&format!(" {v}"))[0]).collect(); for (i, a) in f.iter().enumerate() { assert!(!f[..i].contains(a), "shared first token in {:?}", r.values); } }
    let nll0 = s.calib_nll(None);
    println!("S1 sequential forgetting, {name} f32; site: MLP down, blocks {BLOCKS:?} ({d} × {dff}); {orders} orders × {nfacts} facts; calibration NLL {nll0:.3}");
    let t0 = Instant::now();
    let (m, sites, enc) = (&s.slow.model, &s.sites, &s.enc);
    s.arm("Main", |_| MainWrite::new(m, sites, enc.clone()), orders, nfacts, nll0, t0);
    s.arm("Lora", |seed| LoraWrite::new(m, sites, enc.clone(), RANK, seed), orders, nfacts, nll0, t0);
    s.arm("Null", |_| NullSpace::new(FullDelta::new(m, sites, enc.clone())), orders, nfacts, nll0, t0);
}

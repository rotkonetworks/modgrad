//! FC-1 (docs/design/fc1-sessions.md): memory over several day/night
//! sessions. Each day tests every trained fact from memory alone (E19's
//! 4-way scoring on the cue and on the reworded question), then the arm
//! picks tonight's material from that test ("feedback"), then E19's night
//! runs on it. The bank, the read and both Adam states carry across days.
//!
//! The night is E19's (`bin/e18_dream` with `E18_TRAIN_READ=1`, `E20_ARM`
//! unset): the same item pool (built with the same rng calls), the same
//! uniform draw of 8 items per update from a list that is half fact items
//! and half replay items, `student_grads`, the read's `AdapterAdam` and the
//! bank's hand-rolled Adam. The only change is which fact items are in the
//! list each night. `e18_dream.rs` is not touched (E20 runs from it), so the
//! few helpers this needs from it (`four_way`, `calib_nll`, `cues`,
//! `with_bank`, `mean_std`, `gain`) are duplicated here, line for line.
//!
//! **Feedback.** "The correct statement is shown" maps to: the fact's
//! statement-teacher cue items are in tonight's material. In E19's machinery
//! a fact's training material *is* its statement-teacher cues.
//!
//! **Item allocation** (`plan_night`). E19 draws uniformly over its item list,
//! so a fact's share is proportional to its items (3 fillers × kept cues);
//! every arm keeps that rule and only changes each fact's multiplicity:
//! - STUDY-ALL: every introduced fact × 1.
//! - CORRECT: introduced facts failed today (cue or question) × 1. With no
//!   failure (or no failed fact with items), STUDY-ALL for that night, logged.
//! - CORRECT+KEEP: failed × 2, passed × 1.
//! - MASSED: only the cohort arriving today, × 1, for `massed_updates` updates.
//! Replay entries fill the other half of the list in every arm.
//!
//! **MASSED budget** (`massed_updates`). STUDY-ALL gives cohort c, on night d,
//! the expected share items_c / items_introduced(d) of the night's fact
//! slots. MASSED gives cohort c all of Σ_d steps · share(c, d) updates on its
//! arrival night and none afterwards (rounded by largest remainder so the
//! week's total is exactly steps × nights). Every arm then makes the same
//! total updates and gives each cohort the same expected fact slots; only
//! MASSED's nights differ in length (nights 4–6 have none).
//!
//! **Checkpoints.** After every night (and after the last test) the whole
//! state is written atomically: bank, read, both Adam states, the per-fact
//! test history and night logs. The night's rng is derived from (seed, day),
//! so no rng state needs saving and a resumed run draws exactly as a
//! straight one.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use modgrad_compute::neuron::SimpleRng;
use modgrad_lm_memory::adapter::AdapterGrads;
use modgrad_lm_memory::distill::{student_grads, student_input, teacher, DistillConfig, StudentInput, Target};
use modgrad_lm_memory::rehearse::{prefix_cue, rehearse};
use modgrad_lm_memory::{AdapterAdam, FrozenLm, LmInputs, MemoryAdapter};
use serde::{Deserialize, Serialize};

use crate::bench::{Fact, CALIBRATION};

pub const COHORTS: usize = 3;
/// Bumped when the checkpoint layout changes.
pub const CKPT_VERSION: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Arm { Study, Correct, Keep, Massed }

impl Arm {
    pub const ALL: [Arm; 4] = [Arm::Study, Arm::Correct, Arm::Keep, Arm::Massed];
    pub fn parse(s: &str) -> Option<Arm> {
        match s { "study" => Some(Arm::Study), "correct" => Some(Arm::Correct), "keep" => Some(Arm::Keep), "massed" => Some(Arm::Massed), _ => None }
    }
    pub fn name(self) -> &'static str {
        match self { Arm::Study => "study", Arm::Correct => "correct", Arm::Keep => "keep", Arm::Massed => "massed" }
    }
    pub fn label(self) -> &'static str {
        match self { Arm::Study => "STUDY-ALL", Arm::Correct => "CORRECT", Arm::Keep => "CORRECT+KEEP", Arm::Massed => "MASSED" }
    }
}

// ---------------------------------------------------------------- schedule

/// Cohort (0 = A, 1 = B, 2 = C) of each trained fact, fixed by `seed`:
/// stratified by relation, so every cohort gets the same number of facts
/// (when divisible) and each relation is spread as evenly as possible.
/// Relation groups are shuffled, their members shuffled, the groups laid end
/// to end and dealt round-robin.
pub fn cohorts(relation: &[usize], seed: u64) -> Vec<usize> {
    let mut rng = SimpleRng::new(9000 + seed);
    let n_rel = relation.iter().copied().max().map_or(0, |m| m + 1);
    let mut groups: Vec<Vec<usize>> = (0..n_rel).map(|r| (0..relation.len()).filter(|&i| relation[i] == r).collect()).collect();
    for g in groups.iter_mut() { shuffle(g, &mut rng); }
    shuffle(&mut groups, &mut rng);
    let mut out = vec![0; relation.len()];
    for (pos, i) in groups.into_iter().flatten().enumerate() { out[i] = pos % COHORTS; }
    out
}

fn shuffle<T>(v: &mut [T], rng: &mut SimpleRng) {
    for i in (1..v.len()).rev() { let j = rng.below(i + 1); v.swap(i, j); }
}

/// Day a cohort arrives (1-based): A on day 1, B day 2, C day 3.
pub fn arrival(cohort: usize) -> usize { cohort + 1 }

/// Whether a fact of `cohort` has been introduced by `day`.
pub fn introduced(cohort: usize, day: usize) -> bool { arrival(cohort) <= day }

/// MASSED updates per night (index 0 = night 1) over `nights` nights of
/// `steps` updates each in the other arms. `items[c]` is cohort c's item
/// count (what STUDY-ALL's uniform draw weighs it by). See the module doc.
pub fn massed_updates(items: &[usize; COHORTS], nights: usize, steps: usize) -> Vec<usize> {
    let mut want = [0.0f64; COHORTS];
    for night in 1..=nights {
        let tot: usize = (0..COHORTS).filter(|&c| introduced(c, night)).map(|c| items[c]).sum();
        if tot == 0 { continue; }
        for c in (0..COHORTS).filter(|&c| introduced(c, night)) { want[c] += steps as f64 * items[c] as f64 / tot as f64; }
    }
    // Largest remainder: whole updates per cohort summing to the rounded total.
    let total = want.iter().sum::<f64>().round() as usize;
    let mut u: Vec<usize> = want.iter().map(|w| w.floor() as usize).collect();
    let mut order: Vec<usize> = (0..COHORTS).collect();
    order.sort_by(|&a, &b| (want[b] - want[b].floor()).total_cmp(&(want[a] - want[a].floor())).then(a.cmp(&b)));
    let mut left = total - u.iter().sum::<usize>();
    for &c in order.iter().cycle() { if left == 0 { break; } u[c] += 1; left -= 1; }
    let mut out = vec![0; nights];
    for c in 0..COHORTS { if arrival(c) <= nights { out[arrival(c) - 1] = u[c]; } }
    out
}

/// E19's initial bank: `m` rows drawn from `pool` (rows of `d`) with `rng`.
fn draw_bank(rng: &mut SimpleRng, pool: &[f32], d: usize, m: usize) -> Vec<f32> {
    let n_pool = pool.len() / d;
    (0..m).flat_map(|_| { let j = rng.below(n_pool); pool[j * d..(j + 1) * d].to_vec() }).collect()
}

/// The initial bank of `seed`, as `Session::start` draws it first.
pub fn initial_bank(pool: &[f32], d: usize, m: usize, seed: u64) -> Vec<f32> { draw_bank(&mut SimpleRng::new(1000 + seed), pool, d, m) }

/// E23's night variants on MASSED's schedule (e23-overwrite.md).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Variant {
    /// FC-1 as registered.
    None,
    /// Read trained on night 1 only.
    FreezeRead,
    /// As `FreezeRead`, and night d's bank step confined to the rows of the
    /// cohort arriving that night (cohort c: rows `partition_rows(c, m)`).
    Partition,
}

/// Cohort `c`'s rows of an `m`-row bank under [`Variant::Partition`]: equal
/// thirds, the last taking the remainder (64 → 0–20, 21–41, 42–63).
pub fn partition_rows(c: usize, m: usize) -> std::ops::Range<usize> {
    let k = m / COHORTS;
    c * k..if c + 1 == COHORTS { m } else { (c + 1) * k }
}

impl Variant {
    pub fn parse(s: &str) -> Option<Variant> { match s { "freeze" => Some(Variant::FreezeRead), "partition" => Some(Variant::Partition), _ => None } }
    pub fn name(self) -> &'static str { match self { Variant::None => "massed", Variant::FreezeRead => "freeze", Variant::Partition => "partition" } }
    /// (train the read?, bank rows) for night `day` (1-based). Under MASSED,
    /// night d trains only the cohort arriving on day d (cohort d − 1);
    /// nights past the last arrival have no updates.
    pub fn night(self, day: usize, m: usize) -> (bool, Option<std::ops::Range<usize>>) {
        match self {
            Variant::None => (true, None),
            Variant::FreezeRead => (day == 1, None),
            Variant::Partition => (day == 1, (day <= COHORTS).then(|| partition_rows(day - 1, m))),
        }
    }
}

/// What one night trains on.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NightPlan {
    /// Per trained fact: how many times its items enter tonight's list.
    pub mult: Vec<u32>,
    pub updates: usize,
    /// CORRECT had nothing to correct and fell back to STUDY-ALL.
    pub fallback: bool,
}

/// Tonight's plan for `arm` on `day` (1-based). `failed[f]`: fact f missed
/// the cue or the question in today's test. `n_items[f]`: its pool items
/// (0 if no cue passed the teacher check). `massed`: from `massed_updates`.
pub fn plan_night(arm: Arm, day: usize, cohort: &[usize], failed: &[bool], n_items: &[usize], steps: usize, massed: &[usize]) -> NightPlan {
    let n = cohort.len();
    let intro = |f: usize| introduced(cohort[f], day) && n_items[f] > 0;
    let study: Vec<u32> = (0..n).map(|f| intro(f) as u32).collect();
    match arm {
        Arm::Study => NightPlan { mult: study, updates: steps, fallback: false },
        Arm::Correct => {
            let m: Vec<u32> = (0..n).map(|f| (intro(f) && failed[f]) as u32).collect();
            if m.iter().all(|&x| x == 0) { NightPlan { mult: study, updates: steps, fallback: true } }
            else { NightPlan { mult: m, updates: steps, fallback: false } }
        }
        Arm::Keep => NightPlan { mult: (0..n).map(|f| if !intro(f) { 0 } else if failed[f] { 2 } else { 1 }).collect(), updates: steps, fallback: false },
        Arm::Massed => {
            let m: Vec<u32> = (0..n).map(|f| (intro(f) && arrival(cohort[f]) == day) as u32).collect();
            let u = massed.get(day - 1).copied().unwrap_or(0);
            NightPlan { updates: if m.iter().any(|&x| x > 0) { u } else { 0 }, mult: m, fallback: false }
        }
    }
}

/// Tonight's draw list: each fact's pool items `mult[f]` times, then as many
/// replay entries (cycling the replay items, as E19 builds its replay half).
pub fn night_list(mult: &[u32], fact_items: &[std::ops::Range<usize>], replay: std::ops::Range<usize>) -> Vec<usize> {
    let mut list: Vec<usize> = Vec::new();
    for (f, r) in fact_items.iter().enumerate() { for _ in 0..mult[f] { list.extend(r.clone()); } }
    let n_fact = list.len();
    let n_rep = replay.len();
    if n_rep > 0 { list.extend((0..n_fact).map(|k| replay.start + k % n_rep)); }
    list
}

/// The night's rng, a pure function of (seed, day): checkpoints need none.
pub fn night_rng(seed: u64, day: usize) -> SimpleRng { SimpleRng::new(7_000_000 + seed * 1000 + day as u64) }

// ---------------------------------------------------------------- E19 pieces (duplicated from bin/e18_dream.rs)

pub struct Item { pub input: StudentInput, pub target: Arc<Target> }

pub fn last_anchor(s: &str) -> String {
    s.split(|c: char| !c.is_alphanumeric()).filter(|w| w.len() >= 3).last().unwrap().to_lowercase()
}

/// E19's TEXT teacher for one fact and cue: the statement in context.
pub fn teach(lm: &FrozenLm, f: &Fact, cue: &[u32], cfg: &DistillConfig) -> Target {
    teacher(&lm.model, &lm.encode(&format!("{}\n", f.statement)), cue, &cfg.latent)
}

/// E19's cue texts for one fact: the prefix cue and the self-written
/// questions, kept when the teacher's argmax starts the last anchor.
pub fn cue_texts(lm: &FrozenLm, f: &Fact, cfg: &DistillConfig) -> Vec<String> {
    let anchor = last_anchor(&f.statement);
    let mut texts = vec![prefix_cue(&f.statement).expect("prefix cue")];
    for qa in rehearse(lm, &f.statement).qas { texts.push(format!("Q: {}\nA:", qa.question)); }
    let mut out = Vec::new();
    for t in texts {
        assert!(!t.to_lowercase().contains(&f.question.to_lowercase()), "training cue equals the evaluation question: {t}");
        let tg = teach(lm, f, &lm.encode(&t), cfg);
        if passes_anchor(lm, &tg, &anchor) { out.push(t); }
    }
    out
}

/// E19's teacher check: the target's argmax at the cue's last position
/// decodes to a non-empty start of `anchor`.
pub fn passes_anchor(lm: &FrozenLm, tg: &Target, anchor: &str) -> bool {
    let vocab = lm.model.config.vocab_size.get();
    let last = &tg.logp[(tg.cue_len - 1) * vocab..];
    let arg = (0..vocab).max_by(|&a, &b| last[a].total_cmp(&last[b])).unwrap() as u32;
    let w = lm.tok.decode(&[arg]).unwrap_or_default().trim().to_lowercase();
    !w.is_empty() && anchor.starts_with(&w)
}

/// Targets for kept cue texts (deterministic, so recomputed on resume).
pub fn cue_targets(lm: &FrozenLm, facts: &[Fact], texts: &[Vec<String>], cfg: &DistillConfig) -> Vec<Vec<(String, Arc<Target>)>> {
    facts.iter().zip(texts).map(|(f, ts)| ts.iter().map(|t| (t.clone(), Arc::new(teach(lm, f, &lm.encode(t), cfg)))).collect()).collect()
}

pub fn with_bank(ad: &MemoryAdapter, bank: Option<&[f32]>) -> LmInputs {
    match bank {
        Some(b) => LmInputs { adapter: Some(Arc::new((ad.clone(), ad.prepare_rows(b)))), ..Default::default() },
        None => LmInputs::default(),
    }
}

/// E19's `four_way`, per fact: whether candidates[0] scores highest.
pub fn four_way_each(lm: &FrozenLm, facts: &[Fact], prompt: &dyn Fn(&Fact) -> String, inp: &LmInputs) -> Vec<bool> {
    facts.iter().map(|f| {
        let conts: Vec<Vec<u32>> = f.candidates.iter().map(|c| lm.encode(&format!(" {c}"))).collect();
        let s = lm.score(&lm.encode(&prompt(f)), &conts, inp);
        (0..s.len()).max_by(|&a, &b| s[a].total_cmp(&s[b])).unwrap() == 0
    }).collect()
}

/// FNV-1a over f32 bits.
fn fnv(h: &mut u64, xs: &[f32]) {
    for x in xs { for b in x.to_bits().to_le_bytes() { *h ^= b as u64; *h = h.wrapping_mul(0x100000001b3); } }
}

fn pool_hash(pool: &[Item], bank: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    fnv(&mut h, bank);
    for it in pool { fnv(&mut h, &it.input.h); fnv(&mut h, &it.target.z); fnv(&mut h, &it.target.logp); }
    h
}

pub fn frac(v: &[bool]) -> f32 { v.iter().filter(|&&x| x).count() as f32 / v.len().max(1) as f32 }

/// Mean per-token NLL of the calibration texts.
pub fn calib_nll(lm: &FrozenLm, inp: &LmInputs) -> f32 {
    let mut s = 0.0;
    for t in CALIBRATION {
        let toks = lm.encode(t);
        s -= lm.score(&toks[..1], &[toks[1..].to_vec()], inp)[0];
    }
    s / CALIBRATION.len() as f32
}

pub fn mean_std(v: &[f32]) -> (f32, f32) {
    let m = v.iter().sum::<f32>() / v.len() as f32;
    (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / (v.len() - 1).max(1) as f32).sqrt())
}

/// Paired gain a − b and pooled std, as E19.
pub fn gain(a: &[f32], b: &[f32]) -> (f32, f32) {
    let d: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    let (sa, sb) = (mean_std(a).1, mean_std(b).1);
    (mean_std(&d).0, ((sa * sa + sb * sb) / 2.0).sqrt())
}

pub fn para_prompt(f: &Fact) -> String { format!("Q: {}\nA:", f.question) }
pub fn cue_prompt(f: &Fact) -> String { prefix_cue(&f.statement).unwrap() }

// ---------------------------------------------------------------- the run

/// Fixed settings of a run (E19's for the real model).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Fc1Config {
    /// Read after this block.
    pub layer: usize,
    pub heads: Vec<usize>,
    /// Bank rows.
    pub m: usize,
    pub batch: usize,
    pub bank_lr: f32,
    pub read_lr: f32,
    /// Updates per night (STUDY-ALL, CORRECT, CORRECT+KEEP).
    pub steps: usize,
    /// Test days; nights follow days 1..days−1.
    pub days: usize,
}

/// Memory state carried across days.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemState {
    pub bank: Vec<f32>,
    pub m1: Vec<f32>,
    pub m2: Vec<f32>,
    /// Bank Adam step count, cumulative over all nights (bias correction).
    pub t: u64,
    pub read: MemoryAdapter,
    pub read_opt: AdapterAdam,
}

/// Seed-independent references: memory off (NONE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Baseline {
    pub none_cue: Vec<bool>,
    pub none_para: Vec<bool>,
    pub ctrl_none_cue: f32,
    pub ctrl_none_para: f32,
    pub nll_none: f32,
}

/// One morning's test (before that day's night).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DayTest {
    pub day: usize,
    /// Per trained fact (all of them, introduced or not).
    pub cue: Vec<bool>,
    pub para: Vec<bool>,
    pub ctrl_cue: f32,
    pub ctrl_para: f32,
    /// Calibration NLL with the bank minus NONE's.
    pub drift: f32,
    pub secs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NightLog {
    pub day: usize,
    pub plan: NightPlan,
    /// Entries in the draw list (half fact items, half replay).
    pub list_len: usize,
    pub mean_latent: f32,
    pub mean_kl: f32,
    pub secs: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeedRun {
    pub arm: Arm,
    pub seed: u64,
    pub cfg: Fc1Config,
    pub model: String,
    pub cohort: Vec<usize>,
    pub n_items: Vec<usize>,
    pub massed: Vec<usize>,
    /// FNV-1a over the bits of every pool item's input and target and the
    /// initial bank. The pool is recomputed on resume, not saved: this
    /// checks the recomputation is bit-identical (e.g. on a GPU backend).
    pub pool_hash: u64,
    pub base: Baseline,
    pub tests: Vec<DayTest>,
    pub nights: Vec<NightLog>,
}

impl SeedRun {
    pub fn done(&self) -> bool { self.tests.len() == self.cfg.days }
}

#[derive(Serialize, Deserialize)]
pub struct Ckpt { pub version: u32, pub run: SeedRun, pub state: MemState }

pub fn save_ckpt(path: &Path, ck: &Ckpt) {
    if let Some(p) = path.parent() { std::fs::create_dir_all(p).expect("ckpt dir"); }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bincode::serialize(ck).expect("encode ckpt")).expect("write ckpt");
    std::fs::rename(&tmp, path).expect("rename ckpt");
}

pub fn load_ckpt(path: &Path) -> Option<Ckpt> {
    let b = std::fs::read(path).ok()?;
    let ck: Ckpt = bincode::deserialize(&b).expect("decode ckpt");
    assert_eq!(ck.version, CKPT_VERSION, "{}: checkpoint version {} (expected {CKPT_VERSION})", path.display(), ck.version);
    Some(ck)
}

/// Everything a seed's run needs that does not depend on the seed or arm.
pub struct Session<'a> {
    pub lm: &'a FrozenLm,
    pub cfg: Fc1Config,
    pub dcfg: DistillConfig,
    pub trained: &'a [Fact],
    pub control: &'a [Fact],
    /// Relation index of each trained fact (for the cohort split).
    pub relation: Vec<usize>,
    pub fact_cues: Vec<Vec<(String, Arc<Target>)>>,
    pub fillers: Vec<&'a str>,
    /// Normalised layer-`layer` rows the initial bank is drawn from.
    pub bank_pool: Vec<f32>,
    pub ad0: MemoryAdapter,
    pub base: Baseline,
}

impl<'a> Session<'a> {
    pub fn baseline(lm: &FrozenLm, trained: &[Fact], control: &[Fact]) -> Baseline {
        let none = LmInputs::default();
        Baseline {
            none_cue: four_way_each(lm, trained, &cue_prompt, &none), none_para: four_way_each(lm, trained, &para_prompt, &none),
            ctrl_none_cue: frac(&four_way_each(lm, control, &cue_prompt, &none)), ctrl_none_para: frac(&four_way_each(lm, control, &para_prompt, &none)),
            nll_none: calib_nll(lm, &none),
        }
    }

    /// E19's per-seed start: the initial bank, then the item pool built with
    /// the same rng (fact items, 3 filler lengths per cue, then the replay
    /// items). Returns the state, pool, per-fact item ranges, replay range.
    pub fn start(&self, seed: u64) -> (MemState, Vec<Item>, Vec<std::ops::Range<usize>>, std::ops::Range<usize>) {
        let (lm, d) = (self.lm, self.lm.model.config.model_dim.get());
        let mut rng = SimpleRng::new(1000 + seed);
        let bank = draw_bank(&mut rng, &self.bank_pool, d, self.cfg.m);
        let mut items: Vec<Item> = Vec::new();
        let mut ranges = Vec::new();
        for fc in &self.fact_cues {
            let s = items.len();
            for c in fc {
                let cue = lm.encode(&c.0);
                for k in 0..3 {
                    let fill: String = (0..k).map(|_| format!("{} ", self.fillers[rng.below(self.fillers.len())])).collect::<String>();
                    let ftoks = if k == 0 { Vec::new() } else { lm.encode(&format!("{}\n", fill.trim_end())) };
                    items.push(Item { input: student_input(&lm.model, self.cfg.layer, &ftoks, &cue), target: c.1.clone() });
                }
            }
            ranges.push(s..items.len());
        }
        let r0 = items.len();
        for t in &self.fillers {
            let toks = lm.encode(t);
            items.push(Item { input: student_input(&lm.model, self.cfg.layer, &[], &toks), target: Arc::new(teacher(&lm.model, &[], &toks, &self.dcfg.latent)) });
        }
        let n = bank.len();
        let st = MemState { m1: vec![0.0; n], m2: vec![0.0; n], t: 0, read_opt: AdapterAdam::new(&self.ad0, self.cfg.read_lr), read: self.ad0.clone(), bank };
        let r1 = items.len();
        (st, items, ranges, r0..r1)
    }

    pub fn test(&self, day: usize, st: &MemState) -> DayTest {
        let t0 = Instant::now();
        let inp = with_bank(&st.read, Some(&st.bank));
        DayTest {
            day,
            cue: four_way_each(self.lm, self.trained, &cue_prompt, &inp),
            para: four_way_each(self.lm, self.trained, &para_prompt, &inp),
            ctrl_cue: frac(&four_way_each(self.lm, self.control, &cue_prompt, &inp)),
            ctrl_para: frac(&four_way_each(self.lm, self.control, &para_prompt, &inp)),
            drift: calib_nll(self.lm, &inp) - self.base.nll_none,
            secs: t0.elapsed().as_secs_f32(),
        }
    }

    /// E19's update loop (`E18_TRAIN_READ=1`, `E20_ARM` unset) over `list`.
    /// Returns (mean latent, mean KL) per item.
    pub fn night(&self, st: &mut MemState, pool: &[Item], list: &[usize], updates: usize, rng: &mut SimpleRng, tag: &str) -> (f32, f32) {
        self.night_with(st, pool, list, updates, rng, tag, true, None)
    }

    /// [`night`](Self::night) with the read optionally frozen and the bank
    /// step optionally confined to `rows` (rows outside get no step and keep
    /// their Adam moments). `night` = `night_with(.., true, None)`, bit for bit.
    #[allow(clippy::too_many_arguments)]
    pub fn night_with(&self, st: &mut MemState, pool: &[Item], list: &[usize], updates: usize, rng: &mut SimpleRng, tag: &str,
                      train_read: bool, rows: Option<std::ops::Range<usize>>) -> (f32, f32) {
        let (b, lr) = (self.cfg.batch, self.cfg.bank_lr);
        let d = self.lm.model.config.model_dim.get();
        let span = rows.map_or(0..st.bank.len(), |r| { assert!(r.end * d <= st.bank.len(), "rows {r:?} beyond the bank"); r.start * d..r.end * d });
        assert!(updates == 0 || !list.is_empty(), "night with updates but an empty list");
        let t1 = Instant::now();
        let (mut sum_lat, mut sum_kl) = (0.0f64, 0.0f64);
        for step in 0..updates {
            let mut g = vec![0.0f32; st.bank.len()];
            let mut gread: Option<AdapterGrads> = None;
            let (mut lat, mut kl) = (0.0, 0.0);
            let picks: Vec<usize> = (0..b).map(|_| list[rng.below(list.len())]).collect();
            for &k in &picks {
                let it = &pool[k];
                let (p, ga, db) = student_grads(&self.lm.model, &st.read, &st.bank, &it.input, &it.target, &self.dcfg);
                lat += p.latent; kl += p.kl;
                for (a, x) in g.iter_mut().zip(&db) { *a += x / b as f32; }
                match &mut gread { Some(acc) => acc.add(&ga), None => gread = Some(ga) }
            }
            if let Some(mut gr) = gread.take() { if train_read { gr.scale(1.0 / b as f32); st.read_opt.step(&mut st.read, &gr); } }
            st.t += 1;
            let t = st.t as i32;
            for i in span.clone() {
                st.m1[i] = 0.9 * st.m1[i] + 0.1 * g[i];
                st.m2[i] = 0.999 * st.m2[i] + 0.001 * g[i] * g[i];
                st.bank[i] -= lr * (st.m1[i] / (1.0 - 0.9f32.powi(t))) / ((st.m2[i] / (1.0 - 0.999f32.powi(t))).sqrt() + 1e-8);
            }
            sum_lat += lat as f64; sum_kl += kl as f64;
            if step % 50 == 0 || step + 1 == updates {
                eprintln!("{tag} step {step}/{updates}: latent {:.3} kl {:.3} ({:.2}s/step)", lat / b as f32, kl / b as f32,
                    t1.elapsed().as_secs_f32() / (step + 1) as f32);
            }
        }
        let n = (updates * b).max(1) as f64;
        ((sum_lat / n) as f32, (sum_kl / n) as f32)
    }

    /// Runs (or resumes from `ckpt`) one arm and seed through all days.
    /// `stop_after_nights`: return after that many nights (tests).
    pub fn run_seed(&self, arm: Arm, seed: u64, ckpt: Option<&Path>, stop_after_nights: Option<usize>, out_json: Option<&Path>) -> (SeedRun, MemState) {
        self.run_seed_with(arm, seed, ckpt, stop_after_nights, out_json, Variant::None)
    }

    /// [`run_seed`](Self::run_seed) under an E23 night variant (e23-overwrite.md).
    pub fn run_seed_with(&self, arm: Arm, seed: u64, ckpt: Option<&Path>, stop_after_nights: Option<usize>, out_json: Option<&Path>, variant: Variant) -> (SeedRun, MemState) {
        assert!(variant == Variant::None || arm == Arm::Massed, "E23 variants run on MASSED's schedule only");
        let (fresh_st, pool, ranges, replay) = self.start(seed);
        let n_items: Vec<usize> = ranges.iter().map(|r| r.len()).collect();
        let cohort = cohorts(&self.relation, seed);
        let mut items_c = [0usize; COHORTS];
        for (f, &c) in cohort.iter().enumerate() { items_c[c] += n_items[f]; }
        let massed = massed_updates(&items_c, self.cfg.days.saturating_sub(1), self.cfg.steps);
        let ph = pool_hash(&pool, &fresh_st.bank);
        let fresh = SeedRun { arm, seed, cfg: self.cfg.clone(), model: self.lm.name.clone(), cohort: cohort.clone(), n_items: n_items.clone(),
            massed: massed.clone(), pool_hash: ph, base: self.base.clone(), tests: Vec::new(), nights: Vec::new() };
        let (mut run, mut st) = match ckpt.and_then(load_ckpt) {
            Some(ck) => {
                let r = &ck.run;
                assert!(r.arm == arm && r.seed == seed && r.cfg == self.cfg && r.model == fresh.model && r.cohort == cohort && r.n_items == n_items,
                    "checkpoint {} is from a different run (arm/seed/config/model/cues)", ckpt.unwrap().display());
                assert_eq!(r.pool_hash, ph, "checkpoint {}: the recomputed item pool / initial bank is not bit-identical to the saved run's; resuming would diverge", ckpt.unwrap().display());
                eprintln!("{} seed {seed}: resuming after night {} ({} tests)", arm.label(), r.nights.len(), r.tests.len());
                (ck.run, ck.state)
            }
            None => (fresh, fresh_st),
        };
        let tag = |day: usize| format!("{} seed {seed} night {day}", arm.label());
        let save = |run: &SeedRun, st: &MemState| {
            if let Some(p) = ckpt { save_ckpt(p, &Ckpt { version: CKPT_VERSION, run: run.clone(), state: st.clone() }); }
            if let Some(p) = out_json {
                if let Some(d) = p.parent() { std::fs::create_dir_all(d).expect("out dir"); }
                let tmp = p.with_extension("tmp");
                std::fs::write(&tmp, serde_json::to_string_pretty(run).unwrap()).expect("write json");
                std::fs::rename(&tmp, p).expect("rename json");
            }
        };
        while !run.done() {
            let day = run.nights.len() + 1;
            assert_eq!(run.tests.len(), day - 1, "history out of step");
            let test = self.test(day, &st);
            eprintln!("{} seed {seed} day {day} test: {} | control cue {:.1} para {:.1} | drift {:+.4} ({:.0}s)", arm.label(), day_line(&test, &cohort, day),
                test.ctrl_cue * 100.0, test.ctrl_para * 100.0, test.drift, test.secs);
            let failed: Vec<bool> = test.cue.iter().zip(&test.para).map(|(c, p)| !c || !p).collect();
            run.tests.push(test);
            if run.done() { save(&run, &st); break; }
            let plan = plan_night(arm, day, &cohort, &failed, &n_items, self.cfg.steps, &massed);
            if plan.fallback { eprintln!("{} seed {seed} day {day}: CORRECT fallback: no introduced fact failed today; tonight is STUDY-ALL", arm.label()); }
            let list = night_list(&plan.mult, &ranges, replay.clone());
            let n_facts = plan.mult.iter().filter(|&&m| m > 0).count();
            eprintln!("{} seed {seed} night {day}: {} updates, {n_facts} facts in material ({} failed of {} introduced), list {}",
                arm.label(), plan.updates, failed.iter().zip(&cohort).filter(|(f, c)| **f && introduced(**c, day)).count(),
                cohort.iter().filter(|&&c| introduced(c, day)).count(), list.len());
            let t0 = Instant::now();
            let mut rng = night_rng(seed, day);
            let (train_read, rows) = variant.night(day, self.cfg.m);
            let (ml, mk) = self.night_with(&mut st, &pool, &list, plan.updates, &mut rng, &tag(day), train_read, rows);
            run.nights.push(NightLog { day, plan, list_len: list.len(), mean_latent: ml, mean_kl: mk, secs: t0.elapsed().as_secs_f32() });
            save(&run, &st);
            if stop_after_nights == Some(run.nights.len()) { break; }
        }
        (run, st)
    }
}

fn day_line(t: &DayTest, cohort: &[usize], day: usize) -> String {
    (0..COHORTS).map(|c| {
        let ix: Vec<usize> = (0..cohort.len()).filter(|&f| cohort[f] == c).collect();
        let pick = |v: &[bool]| frac(&ix.iter().map(|&f| v[f]).collect::<Vec<_>>()) * 100.0;
        format!("{}{} cue {:.0} para {:.0}", (b'A' + c as u8) as char, if introduced(c, day) { "" } else { "(new)" }, pick(&t.cue), pick(&t.para))
    }).collect::<Vec<_>>().join(" | ")
}

// ---------------------------------------------------------------- analysis (spec §3, §4)

/// Cohort recall (cue or para) at test `day` (1-based).
pub fn cohort_recall(r: &SeedRun, c: usize, day: usize, para: bool) -> f32 {
    let t = &r.tests[day - 1];
    let v = if para { &t.para } else { &t.cue };
    let ix: Vec<bool> = (0..r.cohort.len()).filter(|&f| r.cohort[f] == c).map(|f| v[f]).collect();
    frac(&ix)
}

/// All trained facts' recall at test `day`.
pub fn all_recall(r: &SeedRun, day: usize, para: bool) -> f32 {
    let t = &r.tests[day - 1];
    frac(if para { &t.para } else { &t.cue })
}

/// Nights a fact took to be recalled (cue and question both) on two
/// consecutive tests, counted from its arrival to the first test of the
/// pair (its arrival test counts: 0 nights). None if never within the run.
pub fn nights_to_criterion(r: &SeedRun, f: usize) -> Option<usize> {
    let a = arrival(r.cohort[f]);
    let ok = |d: usize| r.tests[d - 1].cue[f] && r.tests[d - 1].para[f];
    (a..r.tests.len()).find(|&d| ok(d) && ok(d + 1)).map(|d| d - a)
}

/// E19's counting rule: the gain clears `th` and twice the pooled std.
pub fn verdict_word(g: f32, s: f32, th: f32) -> &'static str {
    if g >= th && g > 2.0 * s { "YES" } else if g < th { "NO" } else { "INCONCLUSIVE" }
}

/// Spec §3 tables and §4 verdict lines from the per-seed runs found (any
/// subset of arms; claims needing a missing arm are skipped).
pub fn report(runs: &[SeedRun]) -> Vec<String> {
    let mut out = Vec::new();
    let by = |a: Arm| -> Vec<&SeedRun> { let mut v: Vec<&SeedRun> = runs.iter().filter(|r| r.arm == a && r.done()).collect(); v.sort_by_key(|r| r.seed); v };
    let pct = |x: f32| x * 100.0;
    for arm in Arm::ALL {
        let rs = by(arm);
        if rs.is_empty() { continue; }
        let days = rs[0].cfg.days;
        out.push(format!("{} ({} seeds: {:?})", arm.label(), rs.len(), rs.iter().map(|r| r.seed).collect::<Vec<_>>()));
        for para in [false, true] {
            for c in 0..COHORTS {
                let row: Vec<String> = (1..=days).map(|d| format!("{:5.1}", pct(mean_std(&rs.iter().map(|r| cohort_recall(r, c, d, para)).collect::<Vec<_>>()).0))).collect();
                out.push(format!("  {} cohort {} by test day 1..{days}: {}", if para { "para" } else { "cue " }, (b'A' + c as u8) as char, row.join(" ")));
            }
        }
        let ctrl: Vec<String> = (1..=days).map(|d| {
            let cc = mean_std(&rs.iter().map(|r| r.tests[d - 1].ctrl_cue - r.base.ctrl_none_cue).collect::<Vec<_>>()).0;
            let cp = mean_std(&rs.iter().map(|r| r.tests[d - 1].ctrl_para - r.base.ctrl_none_para).collect::<Vec<_>>()).0;
            format!("{:+.0}/{:+.0}", pct(cc), pct(cp))
        }).collect();
        out.push(format!("  control − NONE (cue/para) by day: {}", ctrl.join(" ")));
        let drift: Vec<String> = (1..=days).map(|d| format!("{:+.4}", mean_std(&rs.iter().map(|r| r.tests[d - 1].drift).collect::<Vec<_>>()).0)).collect();
        out.push(format!("  calibration NLL drift by day: {}", drift.join(" ")));
        // Retention: last test against the best test after a night and before it.
        for c in 0..COHORTS {
            let a = arrival(c);
            if a + 1 >= days { continue; }
            for para in [false, true] {
                let v: Vec<f32> = rs.iter().map(|r| {
                    let best = (a + 1..days).map(|d| cohort_recall(r, c, d, para)).fold(f32::MIN, f32::max);
                    cohort_recall(r, c, days, para) - best
                }).collect();
                out.push(format!("  retention cohort {} {}: day {days} − best day = {:+.1}", (b'A' + c as u8) as char, if para { "para" } else { "cue" }, pct(mean_std(&v).0)));
            }
        }
        let crit: Vec<Option<usize>> = rs.iter().flat_map(|r| (0..r.cohort.len()).map(move |f| nights_to_criterion(r, f))).collect();
        let reached: Vec<f32> = crit.iter().flatten().map(|&n| n as f32).collect();
        out.push(format!("  nights to criterion (cue and para on 2 consecutive tests): mean {:.2} over {} facts; {} never reached",
            if reached.is_empty() { f32::NAN } else { mean_std(&reached).0 }, reached.len(), crit.len() - reached.len()));
        let falls: usize = rs.iter().map(|r| r.nights.iter().filter(|n| n.plan.fallback).count()).sum();
        if arm == Arm::Correct { out.push(format!("  CORRECT fallback nights: {falls}")); }
        // Interference: cohort A on the tests after nights 2 and 3 against after night 1.
        if days >= 4 {
            for para in [false, true] {
                let base: Vec<f32> = rs.iter().map(|r| cohort_recall(r, 0, 2, para)).collect();
                for d in [3, 4] {
                    let (g, s) = gain(&rs.iter().map(|r| cohort_recall(r, 0, d, para)).collect::<Vec<_>>(), &base);
                    out.push(format!("  interference cohort A {} test {d} − test 2: {:+.1} (pooled std {:.1}){}", if para { "para" } else { "cue" },
                        pct(g), pct(s), if g < -0.10 { " → OVERWRITING (> 10 point drop)" } else { "" }));
                }
            }
        }
    }
    // §4 verdict, on the last test day, paired by seed.
    let paired = |a: &[&SeedRun], b: &[&SeedRun]| -> Vec<(usize, usize)> {
        a.iter().enumerate().filter_map(|(i, x)| b.iter().position(|y| y.seed == x.seed).map(|j| (i, j))).collect()
    };
    let study = by(Arm::Study);
    if !study.is_empty() && study[0].cfg.days >= 2 {
        let days = study[0].cfg.days;
        let (g, s) = gain(&study.iter().map(|r| cohort_recall(r, 0, days, false)).collect::<Vec<_>>(), &study.iter().map(|r| cohort_recall(r, 0, 2, false)).collect::<Vec<_>>());
        let g0 = mean_std(&study.iter().map(|r| cohort_recall(r, 0, days, false) - cohort_recall(r, 0, 1, false)).collect::<Vec<_>>()).0;
        out.push(format!("GROWS: STUDY-ALL cohort A cue, test {days} − test 2 (after night 1) = {:+.1} (pooled std {:.1}) → {} [vs test 1 (before any night): {:+.1}]",
            pct(g), pct(s), verdict_word(g, s, 0.10), pct(g0)));
        let days_ok = |r: &&SeedRun| r.cfg.days == days;
        for arm in [Arm::Correct, Arm::Keep] {
            let rs: Vec<&SeedRun> = by(arm).into_iter().filter(days_ok).collect();
            let p = paired(&rs, &study);
            if p.is_empty() { continue; }
            let a: Vec<f32> = p.iter().map(|&(i, _)| all_recall(rs[i], days, true)).collect();
            let b: Vec<f32> = p.iter().map(|&(_, j)| all_recall(study[j], days, true)).collect();
            let (g, s) = gain(&a, &b);
            let last = |r: &SeedRun| r.tests[days - 1].clone();
            let cc = mean_std(&p.iter().map(|&(i, _)| last(rs[i]).ctrl_cue - rs[i].base.ctrl_none_cue).collect::<Vec<_>>()).0;
            let cp = mean_std(&p.iter().map(|&(i, _)| last(rs[i]).ctrl_para - rs[i].base.ctrl_none_para).collect::<Vec<_>>()).0;
            let dr = mean_std(&p.iter().map(|&(i, _)| last(rs[i]).drift).collect::<Vec<_>>()).0;
            let within = cc.abs() <= 0.10 && cp.abs() <= 0.10 && dr.abs() <= 0.05;
            let w = verdict_word(g, s, 0.05);
            let w = if w == "YES" && !within { "NO (control or drift outside E19's limits)" } else { w };
            out.push(format!("CORRECTION HELPS ({} − STUDY-ALL, para, all facts, test {days}, {} paired seeds): {:+.1} (pooled std {:.1}); control {:+.1}/{:+.1}, drift {:+.4} → {w}",
                arm.label(), p.len(), pct(g), pct(s), pct(cc), pct(cp), dr));
        }
        let massed: Vec<&SeedRun> = by(Arm::Massed).into_iter().filter(days_ok).collect();
        let p = paired(&study, &massed);
        if !p.is_empty() {
            for para in [false, true] {
                let a: Vec<f32> = p.iter().map(|&(i, _)| all_recall(study[i], days, para)).collect();
                let b: Vec<f32> = p.iter().map(|&(_, j)| all_recall(massed[j], days, para)).collect();
                let (g, s) = gain(&a, &b);
                out.push(format!("SPACING HELPS (STUDY-ALL − MASSED, {}, all facts, test {days}, {} paired seeds): {:+.1} (pooled std {:.1}) → {}",
                    if para { "para" } else { "cue" }, p.len(), pct(g), pct(s), verdict_word(g, s, 0.05)));
            }
        }
    }
    out
}

pub fn load_runs(out_dir: &Path) -> Vec<SeedRun> {
    let mut v = Vec::new();
    for arm in Arm::ALL {
        let Ok(rd) = std::fs::read_dir(out_dir.join(arm.name())) else { continue };
        let mut paths: Vec<_> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
        paths.sort();
        for p in paths {
            if let Ok(r) = serde_json::from_str::<SeedRun>(&std::fs::read_to_string(&p).unwrap()) { v.push(r); }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    #[test]
    fn e23_variants_and_partition() {
        assert_eq!((0..3).map(|c| partition_rows(c, 64)).collect::<Vec<_>>(), vec![0..21, 21..42, 42..64]);
        assert_eq!(Variant::None.night(2, 64), (true, None));
        assert_eq!(Variant::FreezeRead.night(1, 64), (true, None));
        assert_eq!(Variant::FreezeRead.night(2, 64), (false, None));
        assert_eq!(Variant::Partition.night(1, 64), (true, Some(0..21)));
        assert_eq!(Variant::Partition.night(3, 64), (false, Some(42..64)));
        assert_eq!(Variant::Partition.night(4, 64), (false, None));
        // MASSED night d trains exactly cohort d - 1, so a partition night's rows are that cohort's.
        for c in 0..COHORTS { assert_eq!(arrival(c), c + 1); }
    }

    use super::*;
    use crate::bench::{fact_set_large, DISTRACTORS};
    use modgrad_io::tokenizer::HfTokenizer;
    use modgrad_lm_memory::keys::LayerStats;
    use modgrad_transformer::dims::{HeadDim, SeqLen};
    use modgrad_transformer::rope::RotaryEmbedding;
    use std::collections::BTreeMap;

    fn e19_facts() -> (Vec<Fact>, Vec<Fact>, Vec<usize>) {
        let all = fact_set_large(0);
        let trained: Vec<(usize, Fact)> = all.iter().enumerate().filter(|(i, _)| i % 15 < 5).map(|(i, f)| (i / 15, f.clone())).collect();
        let control: Vec<Fact> = all.iter().enumerate().filter(|(i, _)| (5..10).contains(&(i % 15))).map(|(_, f)| f.clone()).collect();
        (trained.iter().map(|x| x.1.clone()).collect(), control, trained.iter().map(|x| x.0).collect())
    }

    #[test]
    fn cohort_split_is_deterministic_and_balanced() {
        let (_, _, rel) = e19_facts();
        assert_eq!(rel.len(), 30);
        for seed in 0..5 {
            let c = cohorts(&rel, seed);
            assert_eq!(c, cohorts(&rel, seed), "same seed, same split");
            for k in 0..COHORTS { assert_eq!(c.iter().filter(|&&x| x == k).count(), 10, "seed {seed}: cohort {k} not 10"); }
            for r in 0..6 {
                let per: Vec<usize> = (0..COHORTS).map(|k| (0..30).filter(|&f| rel[f] == r && c[f] == k).count()).collect();
                assert!(per.iter().max().unwrap() - per.iter().min().unwrap() <= 1, "seed {seed} relation {r}: {per:?}");
            }
        }
        assert_ne!(cohorts(&rel, 0), cohorts(&rel, 1), "seeds give different splits");
    }

    fn setup() -> (Vec<usize>, Vec<usize>) {
        // 30 facts, cohort f % 3, 3 or 6 items each (1 or 2 cues).
        let cohort: Vec<usize> = (0..30).map(|f| f % 3).collect();
        let n_items: Vec<usize> = (0..30).map(|f| if f % 4 == 0 { 6 } else { 3 }).collect();
        (cohort, n_items)
    }

    fn items_by_cohort(cohort: &[usize], n_items: &[usize]) -> [usize; COHORTS] {
        let mut v = [0; COHORTS];
        for f in 0..cohort.len() { v[cohort[f]] += n_items[f]; }
        v
    }

    /// Expected fact-item draws per fact for one night: updates × batch ×
    /// (fact share of the list) × (fact's share of the fact half).
    fn expected_per_fact(p: &NightPlan, n_items: &[usize], batch: usize) -> Vec<f64> {
        let tot: f64 = p.mult.iter().zip(n_items).map(|(&m, &n)| m as f64 * n as f64).sum();
        p.mult.iter().zip(n_items).map(|(&m, &n)| if tot == 0.0 { 0.0 } else { p.updates as f64 * batch as f64 * 0.5 * m as f64 * n as f64 / tot }).collect()
    }

    #[test]
    fn arm_allocation_matches_the_spec() {
        let (cohort, n_items) = setup();
        let steps = 600;
        let massed = massed_updates(&items_by_cohort(&cohort, &n_items), 6, steps);
        let failed: Vec<bool> = (0..30).map(|f| f % 5 == 0).collect();
        for day in 1..=6 {
            let intro = |f: usize| introduced(cohort[f], day);
            let s = plan_night(Arm::Study, day, &cohort, &failed, &n_items, steps, &massed);
            let c = plan_night(Arm::Correct, day, &cohort, &failed, &n_items, steps, &massed);
            let k = plan_night(Arm::Keep, day, &cohort, &failed, &n_items, steps, &massed);
            let m = plan_night(Arm::Massed, day, &cohort, &failed, &n_items, steps, &massed);
            for f in 0..30 {
                assert_eq!(s.mult[f], intro(f) as u32);
                assert_eq!(c.mult[f], (intro(f) && failed[f]) as u32);
                assert_eq!(k.mult[f], if !intro(f) { 0 } else if failed[f] { 2 } else { 1 });
                assert_eq!(m.mult[f], (arrival(cohort[f]) == day) as u32);
            }
            assert!(!c.fallback);
            // The same night budget (updates × batch) in the three daily arms.
            assert_eq!((s.updates, c.updates, k.updates), (steps, steps, steps), "day {day}");
            // Spec: KEEP gives a failed fact exactly twice a passed fact's draws
            // (when they have the same number of items).
            let e = expected_per_fact(&k, &n_items, 8);
            let (fi, pi) = ((0..30).find(|&f| intro(f) && failed[f] && n_items[f] == 3).unwrap(), (0..30).find(|&f| intro(f) && !failed[f] && n_items[f] == 3).unwrap());
            assert!((e[fi] - 2.0 * e[pi]).abs() < 1e-9);
            // Fact half of the draws equals the replay half in every arm.
            for p in [&s, &c, &k, &m] {
                let ranges: Vec<std::ops::Range<usize>> = { let mut o = 0; n_items.iter().map(|&n| { let r = o..o + n; o += n; r }).collect() };
                let end = ranges.last().unwrap().end;
                let list = night_list(&p.mult, &ranges, end..end + 7);
                assert_eq!(list.iter().filter(|&&i| i >= end).count() * 2, list.len());
            }
        }
        // Week totals: every arm makes the same updates (MASSED's nights differ in length).
        let week = |a: Arm| (1..=6).map(|d| plan_night(a, d, &cohort, &failed, &n_items, steps, &massed).updates).sum::<usize>();
        for a in Arm::ALL { assert_eq!(week(a), 6 * steps, "{a:?}"); }
    }

    #[test]
    fn correct_falls_back_to_study_when_nothing_failed() {
        let (cohort, n_items) = setup();
        let none = vec![false; 30];
        let p = plan_night(Arm::Correct, 2, &cohort, &none, &n_items, 600, &[]);
        assert!(p.fallback);
        assert_eq!(p, NightPlan { fallback: true, ..plan_night(Arm::Study, 2, &cohort, &none, &n_items, 600, &[]) });
        // Failures only among not-yet-introduced facts, or facts without items, also fall back.
        let mut only_new = vec![false; 30];
        only_new[2] = true; // cohort C, not introduced on day 2
        assert!(plan_night(Arm::Correct, 2, &cohort, &only_new, &n_items, 600, &[]).fallback);
        let mut no_items = n_items.clone();
        no_items[0] = 0;
        let mut f0 = vec![false; 30];
        f0[0] = true;
        assert!(plan_night(Arm::Correct, 2, &cohort, &f0, &no_items, 600, &[]).fallback);
    }

    #[test]
    fn massed_front_loading_sums_to_study_per_cohort() {
        let (cohort, n_items) = setup();
        let items = items_by_cohort(&cohort, &n_items);
        for steps in [600usize, 20, 7] {
            let m = massed_updates(&items, 6, steps);
            assert_eq!(m.len(), 6);
            assert_eq!(m.iter().sum::<usize>(), 6 * steps, "same total updates as the other arms");
            assert_eq!(&m[3..], &[0, 0, 0], "nothing after the arrivals");
            // Per cohort: MASSED's expected fact draws on its arrival night equal
            // STUDY-ALL's expected draws for that cohort summed over the week
            // (within one update's rounding).
            let failed = vec![false; 30];
            for c in 0..COHORTS {
                let study: f64 = (1..=6).map(|d| {
                    let p = plan_night(Arm::Study, d, &cohort, &failed, &n_items, steps, &m);
                    expected_per_fact(&p, &n_items, 8).iter().enumerate().filter(|(f, _)| cohort[*f] == c).map(|x| x.1).sum::<f64>()
                }).sum();
                let p = plan_night(Arm::Massed, arrival(c), &cohort, &failed, &n_items, steps, &m);
                let mass: f64 = expected_per_fact(&p, &n_items, 8).iter().sum();
                assert!((study - mass).abs() <= 4.0 + 1e-9, "steps {steps} cohort {c}: STUDY {study} vs MASSED {mass}");
            }
        }
        // Equal items per cohort: 600 × (1 + 1/2 + 1/3 + 1/3·3) etc.
        let m = massed_updates(&[30, 30, 30], 6, 600);
        assert_eq!(m, vec![1700, 1100, 800, 0, 0, 0]);
        // Fewer nights than arrivals: only cohorts with a night get one.
        assert_eq!(massed_updates(&[30, 30, 30], 1, 20), vec![20]);
    }

    /// The tiny Llama-family model with a word-level tokenizer over the
    /// fact, filler and calibration words.
    fn tiny_lm(trained: &[Fact], control: &[Fact]) -> FrozenLm {
        let mut model = modgrad_transformer::seq::tiny_llama_model(7);
        model.config.max_seq_len = SeqLen::new(512);
        model.rope = RotaryEmbedding::new(HeadDim::new(8), SeqLen::new(512), model.config.rope_base);
        let mut vocab: BTreeMap<String, usize> = BTreeMap::new();
        vocab.insert("[UNK]".into(), 0);
        let mut add = |s: &str| for w in s.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()) {
            let n = vocab.len();
            vocab.entry(w.to_string()).or_insert(1 + n % 49);
        };
        for f in trained.iter().chain(control) { add(&f.statement); add(&f.question); f.candidates.iter().for_each(|c| add(c)); }
        for s in CALIBRATION.iter().chain(DISTRACTORS) { add(s); }
        add("Q A");
        let json = serde_json::json!({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,
            "pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,
            "model":{"type":"WordLevel","vocab":vocab,"unk_token":"[UNK]"}});
        static N: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = N.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path = std::env::temp_dir().join(format!("fc1_tok_{}_{n}.json", std::process::id()));
        std::fs::write(&path, json.to_string()).unwrap();
        let tok = HfTokenizer::from_file(path.to_str().unwrap()).unwrap();
        FrozenLm { model, tok, name: "tiny".into() }
    }

    /// The real session machinery on the tiny model (read after block 0,
    /// latent at block 2), 9 trained and 3 control facts, synthetic cues
    /// (prefix cue, plus a question for every other fact), no cue check.
    fn with_tiny_session<R>(steps: usize, days: usize, f: impl FnOnce(&Session) -> R) -> R {
        let (trained, control, rel) = e19_facts();
        let pick: Vec<usize> = (0..30).step_by(10).flat_map(|s| s..s + 3).collect();
        let trained: Vec<Fact> = pick.iter().map(|&i| trained[i].clone()).collect();
        let relation: Vec<usize> = pick.iter().map(|&i| rel[i]).collect();
        let control: Vec<Fact> = control[..3].to_vec();
        let lm = tiny_lm(&trained, &control);
        let d = lm.model.config.model_dim.get();
        let (layer, latent) = (0usize, 2usize);
        let calib: Vec<f32> = CALIBRATION.iter().flat_map(|t| lm.token_hidden(&lm.encode(t), latent)).collect();
        let dcfg = DistillConfig { latent: LayerStats::from_rows(latent, &calib, d), w_latent: 3.0, w_kl: 1.0 };
        let ad0 = MemoryAdapter::from_heads(&lm.model, layer, &[0, 1], 0.0);
        let bank_pool: Vec<f32> = DISTRACTORS[..4].iter()
            .flat_map(|t| lm.token_hidden(&lm.encode(t), layer).chunks(d).flat_map(|r| ad0.normalise(r)).collect::<Vec<_>>()).collect();
        let texts: Vec<Vec<String>> = trained.iter().enumerate().map(|(i, f)| {
            let mut v = vec![cue_prompt(f)];
            if i % 2 == 0 { v.push(format!("Q: Where is {} from?\nA:", last_anchor(&f.statement))); }
            v
        }).collect();
        let fact_cues = cue_targets(&lm, &trained, &texts, &dcfg);
        let base = Session::baseline(&lm, &trained, &control);
        let cfg = Fc1Config { layer, heads: vec![0, 1], m: 8, batch: 4, bank_lr: 3e-3, read_lr: 5e-4, steps, days };
        let s = Session { lm: &lm, cfg, dcfg, trained: &trained, control: &control, relation, fact_cues,
            fillers: DISTRACTORS[4..8].to_vec(), bank_pool, ad0, base };
        f(&s)
    }

    fn bits(st: &MemState) -> Vec<u32> {
        let mut v: Vec<u32> = st.bank.iter().chain(&st.m1).chain(&st.m2).map(|x| x.to_bits()).collect();
        let r = &st.read;
        v.extend(r.wq.iter().chain(&r.wk).chain(&r.wv).chain(&r.wo).chain(&r.b).map(|x| x.to_bits()));
        v.extend(bincode::serialize(&st.read_opt).unwrap().chunks(4).map(|c| c.iter().fold(0u32, |a, &b| (a << 8) | b as u32)));
        v.push(st.t as u32);
        v
    }

    #[test]
    fn checkpoint_resume_equals_a_straight_run() {
        // 3 nights straight vs 2 nights, reload from disk, 1 more night (KEEP:
        // its plan depends on each day's test, so the history must carry).
        let dir = std::env::temp_dir().join(format!("fc1_resume_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        with_tiny_session(6, 4, |s| {
            let (a_run, a_st) = s.run_seed(Arm::Keep, 1, None, None, None);
            assert!(a_run.done() && a_run.nights.len() == 3 && a_run.tests.len() == 4);
            let ck = dir.join("keep_seed1.bin");
            let (b1, _) = s.run_seed(Arm::Keep, 1, Some(&ck), Some(2), None);
            assert_eq!((b1.nights.len(), b1.tests.len()), (2, 2), "stopped after night 2");
            let (b_run, b_st) = s.run_seed(Arm::Keep, 1, Some(&ck), None, Some(&dir.join("keep/seed1.json")));
            assert!(b_run.done());
            assert_eq!(bits(&a_st), bits(&b_st), "resumed state differs from the straight run");
            let tests = |r: &SeedRun| r.tests.iter().map(|t| (t.day, t.cue.clone(), t.para.clone(), t.ctrl_cue.to_bits(), t.ctrl_para.to_bits(), t.drift.to_bits())).collect::<Vec<_>>();
            assert_eq!(tests(&a_run), tests(&b_run), "per-fact history differs (timing excluded)");
            let strip = |n: &[NightLog]| n.iter().map(|x| (x.day, x.plan.clone(), x.list_len, x.mean_latent.to_bits(), x.mean_kl.to_bits())).collect::<Vec<_>>();
            assert_eq!(strip(&a_run.nights), strip(&b_run.nights));
            // A finished checkpoint resumes to a no-op.
            let (c_run, c_st) = s.run_seed(Arm::Keep, 1, Some(&ck), None, None);
            assert_eq!(bits(&c_st), bits(&a_st));
            assert_eq!(c_run.tests.len(), 4);
            // The JSON the verdict reads round-trips.
            assert_eq!(load_runs(&dir).len(), 1);
        });
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn nights_move_the_memory_and_massed_skips_late_nights() {
        with_tiny_session(3, 5, |s| {
            let (r, st) = s.run_seed(Arm::Massed, 0, None, None, None);
            let total: usize = r.nights.iter().map(|n| n.plan.updates).sum();
            assert_eq!(total, 4 * 3, "MASSED makes the week's updates");
            assert_eq!(r.nights[3].plan.updates, 0, "night 4: no cohort arrives");
            assert_eq!(st.t as usize, total, "bank Adam steps are cumulative");
            assert_ne!(st.bank, s.start(0).0.bank);
            let (rs, _) = s.run_seed(Arm::Study, 0, None, None, None);
            assert!(rs.nights.iter().all(|n| n.plan.updates == 3));
            let lines = report(&[r, rs]);
            assert!(lines.iter().any(|l| l.starts_with("SPACING HELPS")), "{lines:#?}");
        });
    }
}

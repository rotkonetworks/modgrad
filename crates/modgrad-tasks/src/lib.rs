//! modgrad-tasks: one shared core, several verifiable task families.
//!
//! The common interface is "tokens in -> think K ticks -> one answer class":
//!
//! * a [`Task`] samples a problem, encodes it to a fixed-length token
//!   sequence, names the target class and exactly checks any answer;
//! * [`AnyTask`] is the object-safe view the trainer uses (it turns a problem
//!   into an [`Example`] with its accept set precomputed);
//! * models implement [`model::Model`]: per-task input encoder + per-task
//!   output head around ONE shared core ([`ctm_core::CtmModel`] or the
//!   parameter-matched [`transformer::TransformerModel`]).
//!
//! Train/eval disjointness is by content hash: every problem has a `key`
//! (hash of everything the answer depends on); `split_of(key)` decides the
//! split, and `sample` rejects problems that fall in the other split. So no
//! eval problem can ever be produced by the train sampler.

pub mod model;
pub mod nn;
pub mod tasks;
pub mod ctm_core;
pub mod ctm_inspect;
pub mod transformer;
pub mod stats;
pub mod experiment;
pub mod episode;
pub mod episode_model;

use rand::RngCore;

/// Which side of the hash partition a problem must come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    Train,
    Eval,
}

/// Fraction of hash space reserved for eval: `key % EVAL_MOD == 0`.
pub const EVAL_MOD: u64 = 8;

pub fn split_of(key: u64) -> Split {
    if mix64(key) % EVAL_MOD == 0 { Split::Eval } else { Split::Train }
}

/// Static description of a task's interface.
#[derive(Clone, Debug)]
pub struct TaskSpec {
    pub name: String,
    /// Token ids are `0..vocab`.
    pub vocab: usize,
    /// Every encoded problem has exactly this many tokens.
    pub seq_len: usize,
    /// Answer classes `0..n_classes`.
    pub n_classes: usize,
}

/// A task family. `difficulty` is a per-task size knob set at construction.
pub trait Task: Send + Sync {
    type Problem: Clone + Send + Sync;
    fn spec(&self) -> TaskSpec;
    /// Draw one problem from `split` (hash-partitioned; see crate docs).
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> Self::Problem;
    /// Fixed-length token encoding (`spec().seq_len` tokens, each `< vocab`).
    fn encode(&self, p: &Self::Problem) -> Vec<u32>;
    /// The training target class.
    fn target(&self, p: &Self::Problem) -> u32;
    /// Exact verifier: 1.0 if `answer` is correct, else 0.0 (or partial).
    fn check(&self, p: &Self::Problem, answer: u32) -> f32;
    /// Content hash of everything the answer depends on.
    fn key(&self, p: &Self::Problem) -> u64;
}

/// A problem ready for a model: tokens, target, and the classes `check`
/// accepts (score > 0.5), precomputed so the trainer needs no `Problem` type.
#[derive(Clone, Debug)]
pub struct Example {
    pub tokens: Vec<u32>,
    pub target: u32,
    pub accept: Vec<u32>,
    pub key: u64,
    /// Task-specific scalar (maze path length, addition length, sudoku
    /// blanks, ...) for slicing results; not seen by models.
    pub tag: u32,
}

impl Example {
    pub fn correct(&self, answer: u32) -> bool {
        self.accept.contains(&answer)
    }
}

/// Object-safe task view.
pub trait AnyTask: Send + Sync {
    fn spec(&self) -> TaskSpec;
    fn sample_example(&self, rng: &mut dyn RngCore, split: Split) -> Example;
}

/// Tasks that can report a per-problem tag for result slicing.
pub trait Tagged: Task {
    fn tag(&self, _p: &Self::Problem) -> u32 { 0 }
}

impl<T: Tagged> AnyTask for T {
    fn spec(&self) -> TaskSpec { Task::spec(self) }
    fn sample_example(&self, rng: &mut dyn RngCore, split: Split) -> Example {
        let p = self.sample(rng, split);
        let n = Task::spec(self).n_classes as u32;
        let accept: Vec<u32> = (0..n).filter(|&a| self.check(&p, a) > 0.5).collect();
        Example {
            tokens: self.encode(&p),
            target: self.target(&p),
            accept,
            key: self.key(&p),
            tag: self.tag(&p),
        }
    }
}

/// Sample a fixed, deduplicated eval set (distinct keys) from the eval split.
pub fn eval_set(task: &dyn AnyTask, n: usize, seed: u64) -> Vec<Example> {
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(n);
    let mut tries = 0usize;
    while out.len() < n && tries < n * 50 {
        tries += 1;
        let ex = task.sample_example(&mut rng, Split::Eval);
        if seen.insert(ex.key) { out.push(ex); }
    }
    out
}

/// splitmix64 finaliser — used for keys and the split hash.
pub fn mix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Order-sensitive hash of a byte/word sequence.
pub fn hash_seq<I: IntoIterator<Item = u64>>(salt: u64, it: I) -> u64 {
    let mut h = mix64(salt);
    for x in it { h = mix64(h ^ x.wrapping_mul(0x100_0000_01B3)); }
    h
}

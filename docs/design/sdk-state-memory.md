# State memory in the SDK: moving the proven mechanisms out of the experiment binaries (2026-11-13)

The experiments RW-3c, EP-1c, JOIN-1, JOIN-2 and BP-1 each carry their own copy of the same mechanisms inside one-off binaries. This is the plan for moving what has been shown to work into SDK crates, so that the experiment binaries become thin callers and the mechanisms are tested once.

## What has earned a place

| mechanism | evidence | where it lives now |
|---|---|---|
| State written per key, overwritten on change (slots) | RW-3 86.6 vs 42.0 similarity read; RW-3c 92.7 | `modgrad-lm-memory-bench::slots`, bins |
| A chain per key: every write kept in order, read by time | EP-1 76.5 vs 4.2; EP-1c 85.6 | `ep1_episodes.rs`, copied into `join1/2`, `ent1` |
| A fixed budget with a drop decision at overflow | FEEL-3/4, JOIN-1 (97.4% of unlimited at 2× slots) | `feel3.rs`, `join1.rs`, `join2.rs`, `ent1.rs` (four copies) |
| Keep-score as a linear function of entry features, trained on reward by CEM | FEEL-4 0.946 > hand rule 0.891; JOIN-1 +12 over hand rule | same four copies |
| Tags on entries from a probe; "latest tagged" protected | JOIN-2 +8.3 | `join2.rs` |
| Carried state at hard addresses, updated per input, read by attention | BT-1; BP-1 early (board exact 0.80 blind) | `bp1_play.rs`, `bt1` bins |

Not moved: anything that failed or is unsettled (single-vector pooling, similarity read of the latest change, the label-free outcome signal, the pair-state writer at 0.674).

## Rules this follows

- **Task-neutral.** No type or function in an SDK crate names a benchmark, a domain, a person, a chess square or a question type. Keys, payloads and tags are generic; the task supplies them.
- **Mechanism only.** SDK code is data structure, forward computation and a policy interface. Training loops, datasets, reward definitions and logging stay in the caller.
- **Traits only where there are implementors today.** `Retention` has three (oldest, keep-heads, linear keep-score). No trait is added for a single implementor.
- **Plug in, do not edit core types.** New modules beside `episode`, `entity`, `routed_slots`; none of those is changed.
- **Refactor under a golden output.** Each binary that is ported must write byte-identical result rows to its committed registered run before the port is accepted.

## Layout

### `modgrad-memory::chains` (slice 1)

```rust
/// One write to a key. `P` is the caller's payload (an event id, a vector, a text span).
pub struct Entry<P> { pub time: u64, pub payload: P, pub confidence: f32, pub tag: Tag }
pub struct Tag(pub u8);                       // 0 = untagged; meaning is the caller's

/// Ordered writes per key, under an optional budget on the total number of entries.
pub struct ChainMemory<K, P> { .. }           // K: Eq + Hash + Ord + Clone
impl<K, P> ChainMemory<K, P> {
    pub fn new(budget: Option<usize>) -> Self;
    pub fn write<R: Retention<K, P>>(&mut self, key: K, entry: Entry<P>, now: u64, policy: &R) -> Vec<Dropped<K, P>>;
    pub fn write_batch<R: Retention<K, P>>(&mut self, writes: impl IntoIterator<Item = (K, Entry<P>)>, now: u64, policy: &R) -> Vec<Dropped<K, P>>;
    pub fn head(&self, key: &K) -> Option<&Entry<P>>;             // what is true now
    pub fn previous(&self, key: &K) -> Option<&Entry<P>>;         // the entry below the head
    pub fn before(&self, key: &K, time: u64) -> Option<&Entry<P>>; // what was true then
    pub fn chain(&self, key: &K) -> &[Entry<P>];
    pub fn latest_where(&self, keys: impl Fn(&K) -> bool, entry: impl Fn(&Entry<P>) -> bool) -> Option<(&K, &Entry<P>)>;
    pub fn len(&self) -> usize;  pub fn keys(&self) -> impl Iterator<Item = &K>;
}

/// The decision at overflow: which entry leaves. Sees only the memory as it is now.
pub trait Retention<K, P> { fn evict(&self, view: &View<'_, K, P>, now: u64) -> EntryRef; }

pub struct Oldest;                             // recency only
pub struct KeepHeads;                          // oldest non-head, else oldest
pub struct LinearKeep<F> { pub weights: Vec<f32>, pub features: F }   // lowest w·f leaves; ties to the older entry

/// The feature set the experiments used, as a function the caller can replace.
pub fn standard_features<K, P>(view: &View<'_, K, P>, now: u64, group: impl Fn(&K) -> u64) -> Vec<[f32; STANDARD_FEATURES]>;
```

- `standard_features` gives, per entry: head, below-head, 1/(1+depth), recency, chain length over the longest, context (the share of other chains whose head's time this entry is the latest before), confidence, tagged, latest-of-its-tag in its group for each of tags 1 and 2. `group` maps a key to the unit that "latest tagged" is taken over (the entity, when a key is entity × attribute).
- Batch writes exist because all writes of one input arrive together and the drop decision runs after them (JOIN-1's order).
- Serialisation with serde, as the other stores.

### `modgrad-training::cem` (slice 1)

A plain cross-entropy-method optimiser: `Cem { population, elite, generations, init_mean, init_sd, sd_floor, seed }` and `fn maximise(&self, dim, reward: impl Fn(&[f64]) -> f64 + Sync, on_generation: impl FnMut(&Generation)) -> Vec<f64>`. No knowledge of memory. An active-dimension mask covers JOIN-2's RL-7 against RL-10.

### `modgrad-memory::probe` (slice 2)

The linear softmax probe used for tags (JOIN-2) as parameters + forward; training stays with the caller through the autograd tape or a closed-form step.

### Write gate (slice 2)

The write decision stays a model the caller owns (today an MLP over frozen hidden states). The SDK gives the contract only once there are two gates in use: `fn decide(&self, candidate_features: &[f32]) -> impl Iterator<Item = (AttributeId, f32)>`. Until then the binaries pass decided writes to `ChainMemory`.

### Addressed carried state (slice 3)

The per-square state of BT-1/BP-1 as a differentiable layer on the autograd tape, in `modgrad-memory` beside `routed_slots`: a fixed set of N addressed rows of width d, an update that rewrites the rows an input names (hard addresses given by the caller) through a learned cell, and a readout over all rows. Named by what it is (`AddressedState`), with the address meaning left to the caller. Moves in after BP-1's result is recorded, together with checkpoint, resume and best-step selection in the trainer.

## Slices and acceptance

1. **`chains` + `cem`, and `join1` ported.** Unit tests cover every self-check assertion of `join1`/`join2` (oldest drops the oldest; keep-heads never drops a head while a non-head exists; no budget drops nothing; ties; feature values on a hand-built memory). Acceptance: the ported `join1` writes a `rows.jsonl` byte-identical to `benchmarks/join1/run/rows.jsonl` and identical `weights.json`.
2. **`join2` and `ent1` ported; probe.** Same acceptance against their registered runs.
3. **Addressed state + trainer robustness**, after BP-1.
4. **A hidden-state cache** in `modgrad-lm-memory` keyed by (model, layer, text hash), so runs stop re-encoding the same sentences.

Each slice: I write the spec, a subagent writes the code and runs unit tests and a smoke, I review the diff and run the golden comparison.

## Slice 2 acceptance (2026-11-20, bkk07)

- **ENT-1:** the ported `ent1` writes `rows.jsonl` and `weights.json` byte-identical to the registered run (`benchmarks/ent1/run/`). Accepted.
- **JOIN-2:** the ported `join2` differs from the registered run (3,300 of 14,880 rows), **but so does the pre-port `join2` built from 6d34c46^ on the same machine, and the pre-port and ported outputs are byte-identical to each other** (rows and weights). The port preserves behaviour exactly; the registered JOIN-2 run does not reproduce across machines (workstation nightly rustc against bkk07's 1.97). ENT-1, which shares the hidden-state features and the write policy, does reproduce, so the sensitive part is JOIN-2-specific (the outcome-tag probe or the clause features); not investigated further. Accepted on the port-equality criterion.
- **JOIN-2's registered verdicts hold on the server's run:** primary RL-10 − RL-7 = +8.44 (s.e. 0.50) against +8.31 registered; RL-10 − SYM-FELT +5.71 against +5.63; same verdicts.
- Left local, as reported: `KeepHeadsAndTagged` (one binary), `OracleDrop` (hindsight, three copies), the probe's Adam loop. Connecting `modgrad-memory::entity` needs its own golden check (slot ids change) and is not done.

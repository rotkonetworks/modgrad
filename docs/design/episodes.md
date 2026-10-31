# Episodes: multi-step, typed-question domains for modgrad-tasks

Status: design, 2026-10-31. Branch `tasks-episode`. Prior art: `osolmaz/switch`
(MIT, TypeScript; read at 7c5b6b9, cloned in `~/rotko/switch`), Queen
(arXiv 2610.03695), `docs/design/harness.md`.

## 1. Problem

`modgrad_tasks::Task` is one step: a fixed-length token sequence in, one
class of a fixed `n_classes` out, checked exactly. That covers maze, sudoku,
addition and chess best-move. It does not cover:

* **episodes**: a chess game, a maze walked step by step, a memory dialogue;
  the state moves on from the model's own answers;
* **offered options**: the answer set changes per state (legal moves, open
  directions, candidate memories);
* **typed questions**: yes/no, one-of, subset-of, a number on a scale (the
  Queen curriculum asks all four);
* **traces**: a record of every state, question and answer, that can be
  replayed and *forked* at step n with another decider: the mechanism behind
  search distillation (harness.md) and Queen's self-distillation.

## 2. Shape

One new module, `modgrad_tasks::episode`, with no dependency on the CTM,
the transformer, chess or any task. Domains live with the tasks
(`tasks/chess_game.rs`, `tasks/chess_qa.rs`). Deciders live with what they
wrap (a CTM decider beside `ctm_core`, a policy decider beside the chess
domain).

```
episode::{Domain, Decider, Question, Answer, Space, run, Trace, replay}
   ^            ^
tasks::*     ctm_core / chess policies / recorded traces
```

`Task` stays. Every `Task` is a one-step `Domain` through a blanket
adapter (`OneShot<T>`), so nothing that exists changes and the trainer can
move over one task at a time.

## 3. Types

```rust
/// A named answer space of fixed size: what a model's head is sized by.
/// Options of a question are classes of one space, so a head over the space
/// scores them with a mask (no pointer network in v1).
pub struct Space { pub name: &'static str, pub n: u32 }

pub struct Opt {
    /// Unique among a question's options; stable across runs (e.g. a UCI move).
    pub key: String,
    /// What a text model reads; ignored by the brain.
    pub text: String,
    /// Index in the question's space: what the brain reads.
    pub class: u32,
}

pub enum Question {
    /// p(true).
    Bool { prompt: String },
    /// Exactly one of `options`.
    Choice { prompt: String, space: Space, options: Vec<Opt> },
    /// Any subset of `options` (set-valued answers: squares, move lists).
    Subset { prompt: String, space: Space, options: Vec<Opt> },
    /// A level `0..levels`, lowest first (counts, binned values).
    Score { prompt: String, levels: u32 },
}

pub enum Answer {
    Bool { p: f32 },
    /// `probs[i]` belongs to `options[i]`; `pick` indexes `options`.
    Choice { pick: usize, probs: Vec<f32> },
    /// Independent p(in) per option.
    Subset { probs: Vec<f32> },
    Score { level: u32, probs: Vec<f32> },
}

/// Questions of one state, in order; an empty list ends the episode.
pub type Questions = Vec<(String, Question)>;
pub type Answers = Vec<(String, Answer)>;
```

```rust
pub trait Domain: Send + Sync {
    /// Fixed data of one episode (start position, opponent, seed).
    type Case: Clone + Send + Sync + Serialize + DeserializeOwned;
    /// Everything that changes. JSON, so a trace keeps every one.
    type State: Clone + Send + Sync + Serialize + DeserializeOwned;
    /// What a model reads (tokens for the brain; the domain decides).
    type View;

    fn name(&self) -> &'static str;
    fn version(&self) -> &'static str;
    /// The spaces this domain's questions draw from (heads are sized by them).
    fn spaces(&self) -> Vec<Space>;

    /// A case from `split`; train/eval disjoint by `key`, as `Task::sample`.
    fn sample(&self, rng: &mut dyn RngCore, split: Split) -> Self::Case;
    fn key(&self, case: &Self::Case) -> u64;

    fn initial(&self, case: &Self::Case) -> Self::State;
    fn questions(&self, case: &Self::Case, s: &Self::State) -> Questions;
    fn transition(&self, case: &Self::Case, s: &Self::State, a: &Answers) -> Result<Self::State, EpisodeError>;
    fn view(&self, case: &Self::Case, s: &Self::State) -> Self::View;
    /// The verifier: how the episode ended, in [0, 1], plus domain facts.
    fn outcome(&self, case: &Self::Case, s: &Self::State, ended: Ending) -> Outcome;
}

pub trait Decider<V> {
    fn name(&self) -> String;
    fn decide(&mut self, view: &V, q: &Questions) -> Result<Answers, EpisodeError>;
}

pub enum Ending { Done, StepLimit, Failed }
pub struct Outcome { pub score: f32, pub facts: serde_json::Value }
```

`run(domain, case, decider, limits, trace) -> RunResult { steps, ended, state, outcome }`
loops: questions → (empty: Done) → decide → validate answers against
questions → transition → repeat, until the step limit.

## 4. Invariants

1. **Determinism.** `initial`, `questions`, `transition`, `view` and
   `outcome` are pure functions of `(case, state, answers)`. Randomness
   (an opponent's move) is drawn from a seed in the case, mixed with the
   ply, never from a live RNG. This is what makes replay and fork exact.
2. **Answers fit questions.** `run` refuses (Ending::Failed) an answer
   list whose ids, variants, option counts or probabilities (finite, in
   [0,1]; a Choice's sum within 1e-3 of 1) do not fit; domains never see
   malformed answers.
3. **Options are a set.** Keys unique, classes unique and `< space.n`, at
   least one option; `questions` breaking this is a domain bug (panic in
   debug, Failed in release).
4. **The module is task-neutral.** No task, encoder or model name in
   `episode` (`feedback_sdk_task_neutrality`).
5. **`Task` ⊂ `Domain`.** `OneShot<T>`: case = problem, one `Choice` over
   all `n_classes`, view = `encode`, outcome = `check`. A test runs every
   existing task through it and gets the same accuracy as the old path.

## 5. Trace

JSONL, one entry per line, in switch's schema (`src/core/trace.ts`) so its
viewer opens our runs: `start {domain, version, definition, case, model,
limits}`, `state {step, state}`, `questions {step, questions}`, `answers
{step, answers, repeated?}`, `ended {ended, steps, error}`, `note`.

Mapping to switch's question shapes: `Bool` → `bool` (criteria true/false);
`Choice` → `choice` with labels `o1..oN`, criteria = option text, and
`data.choices = {label: {key, class}}`; `Score` → `score` with one
criterion per level; `Subset` (not in switch) → one `bool` per option, ids
`<id>/<label>`, so switch tools still read it. Our reader maps them back.
Answers likewise (`choice`, `probabilities` by label, `confidence` = max).

`replay(trace, fork: Option<(usize, &mut dyn Decider)>)`: re-runs the case
from the trace, feeding recorded answers (`repeated: true`) up to step n,
then the fork decider. Recorded states are checked against recomputed
ones: a mismatch is an error (it means a domain broke invariant 1).

## 6. Training from traces

`fn step_examples(trace) -> Vec<StepExample { view_tokens, question, target }>`
turns a teacher's trace (Stockfish, Leela, the rules) into supervised
steps: the behaviour-cloning input for the brain, and the substrate for
fork-and-check distillation (harness.md, Queen §3.3). v1 extracts; the
trainer change that consumes `StepExample` with masked heads is slice 3.

## 7. First domains

* `chess_game`: case = (start FEN, side, opponent kind + seed, max plies);
  state = (FEN, UCI moves, status); one `Choice` per own move in space
  `chess_move` (1858, the POV vocabulary; options = legal moves); the
  opponent moves inside `transition` from `case.seed ^ ply`; view = the
  69-token board; outcome = 1 / 0.5 / 0 for win / draw / loss.
* `chess_qa`: one-step, from `curriculum::QaItem`: `is_checkmate` → Bool;
  `piece_on_square` → Choice over 13 (`piece_or_empty`); `piece_count` →
  Score; the list-valued tasks → Subset over squares (64) or moves (1858);
  outcome = `curriculum::grade`. Material/attacker tasks (two-part answers)
  are two questions in one step.
* `PolicyDecider(Box<dyn Policy>)`: any chess policy (random, greedy,
  engine) answers `chess_move` choices: the teacher for traces.

## 8. Not in v1

Pointer heads over option embeddings (options beyond a fixed space); text
deciders (a TypeScript `Decider` for switch that calls our server comes
after); RL; the CTM decider and masked-head training (slice 3); Leela as
the view (needs the BT5 net).

## 9. Slices

1. `episode` core: types, `run`, answer validation, trace writer/reader in
   switch's schema, `replay`/fork, `OneShot<T>`; tests: determinism,
   malformed answers refused, round-trip trace, OneShot parity, fork.
2. Chess: `chess_game`, `chess_qa`, `PolicyDecider`, a bin that plays
   random vs greedy and writes traces; tests: legal-only options, replay of
   a full game matches, QA answers graded by `curriculum::verify`.
3. Brain: masked-head `Decider` over `ctm_core`, `step_examples`
   behaviour cloning from greedy/engine traces, K-tick vs 1-tick
   pre-registration.

# Brain graph: one block first, compose on evidence

Status: implemented 2026-10-10 (`crates/modgrad-ctm/src/cmm/`), decision taken by measurement.

## Rule
Start from the smallest object that should have the property, prove the property, then compose. A composition must beat the single object on a pre-registered, parameter-matched, multi-seed test before it is used.

## 1. The block (`cmm::Ctm<M: WorkingMemory>`)
One CTM block, written once over `autograd::Ops` (Eager evaluates, Tape trains), with `init`/`step` so a graph can drive it. `Ctm<NoMemory>` is the CTM; `Ctm<CmmMemory>` adds CMM working memory.

Executable invariants (`tests/block_invariants.rs`, plus the FD unit test in `cmm::ctm`):

| Invariant | Test |
|---|---|
| output depends on input | `a_output_depends_on_input` |
| gradients pass finite differences (plain + CMM) | `cmm::ctm::tests::gradients_match_finite_differences` |
| sync pairs distinct (no self-pairs, no repeats) | `c_sync_pairs_are_distinct`; `distinct_pairs` guarantees it |
| running longer doesn't degrade; the tick map contracts (measured, 3 seeds) | `d_running_longer_does_not_degrade_and_ticks_contract` |
| exports reproduce bit-identically | `e_export_reproduces_bit_identically`; deployed /play brains: modgrad-wasm golden test |

Making the run-longer invariant hold required four mechanism fixes, each measured: sync readout α/β (a weighted mean, not a raw sum); layer norm on the synapse output (z grew without bound otherwise); inclusive clamp gradient (decays initialised at the bound never learned); and training with a random answer tick in [4, 32] plus `settle_penalty` μ·mean((z_k − z_{k−1})²). Result: ρ_z 0.92–0.98 on all seeds, 100% parity at 1×, 2× and 4× the trained horizon.

## 2. The graph (`cmm::Graph`)
`GraphSpec { blocks, edges, readout, min_ticks }`, `Edge { from: Observation | Block(i), to, kind: Fixed | Routed }`.
- One clock (Jacobi): each tick every block's input = Σ incoming edges from the observation and the previous tick's states; then every block steps once.
- One edge type: Routed = the Fixed projection scaled by a learned gate on the target's previous state.
- Checked at construction: valid indices, an observation edge, every block reachable from the observation, `min_ticks ≥ diameter`.

## 3. Roles
`BlockKind::{Plain, Memory(CmmConfig)}`, the only role that changes the mechanism. Names are plain strings. (The legacy `graph::RegionalConfig` still matches region names by string; it is superseded by this design for new work.)

## 4. Evidence (`tests/graph_vs_block.rs`, pre-registered)
Two-stream composition task (parity of fixed bits + recall of a delayed symbol), 3-block graph vs one block with ≥ its parameters, 3 seeds.

| Version | Graph | Single block | Verdict |
|---|---|---|---|
| v1: 6 bits, delay 6 | 96.5 ± 4.5 | 99.8 ± 0.3 | no difference (single near ceiling) |
| v2: 10 bits, delay 12 | 23.4 ± 2.9 | 20.5 ± 7.0 | no difference |

**Decision: the single block is the brain.** Graphs are kept as a tested type; adding one to a model requires a new pre-registered comparison it wins.

Related: CMM vs CTM (`tests/cmm_vs_ctm.rs`): no difference on delayed recall at this scale.

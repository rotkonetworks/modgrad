# Design notes

One note per concern, one source of truth each. If two notes disagree, that's a bug in the notes.

| Note | Concern |
|---|---|
| [`../AFFECT_AND_EPISODIC.md`](../AFFECT_AND_EPISODIC.md) | clocks, affect, episodic store, the bus, plasticity (§0–§10) |
| [`memory-tiers.md`](memory-tiers.md) | every memory in the system, one row each: timescale, owner, write rule, reset |
| [`perception.md`](perception.md) | perception by querying, two-timescale sync, predictive glimpses, transsaccadic memory, depth |
| [`sdk.md`](sdk.md) | SDK layers, one owner per primitive, features/tests, migration phases (draft) |
| [`inventory-2026-10-09.md`](inventory-2026-10-09.md) | factual survey the SDK design is based on |
| [`cmm-repro.md`](cmm-repro.md) | pre-registered CMM synthetic reproduction (sort length-generalisation PASS, recall FAIL) |
| [`em0-felt-episodic.md`](em0-felt-episodic.md) | pre-registered 3-seed felt episodic memory (`Ctm<CmmMemory>` + `FeltEpisodicMemory` + `modgrad-mouth`): Q1–Q3 PASS, Q4 no benefit |
| [`../research/warlok-cmm.md`](../research/warlok-cmm.md) | exploratory 20–60 Hz RL CMM findings & 39-arm ablations (`warlok`), GLM-5/Kimi K3 negative results, `modgrad-mouth` bridge |
| [`../research/loop-spatial-ctm.md`](../research/loop-spatial-ctm.md) | 4-arm controlled ablation of `LoopSpatialCtm` on frozen `DINOv3` (`16.42° → 11.72°`, `T=8` stability, Ouro Q-Exit) |

## Rules every note follows

1. **Types first.** Every claim ends in a type, an invariant, or a test.
2. **Illegal states unrepresentable.** Prefer enums and missing fields over flags and runtime checks.
3. **Invariants are tests.** A property not tested is a hope.
4. **One owner per primitive.** One optimizer, one attention, one gradient story (`Vjp` per op + tape). No copies.
5. **Earned names.** A biological name requires a consumer and an ablation that hurts. Otherwise name it for what it does.
6. **Cost is API.** Every component reports compute, state bytes and peak backward memory; budgets for our platforms (8 GB GPU, CPU, wasm) are asserted in tests.
7. **Measurement hygiene.** Held-out sets hash-disjoint from training; ≥3 seeds that change initialisation; effect sizes pre-registered.
8. **Biology is motivation, not evidence.** A parallel goes in a *Motivation* line; the claim is carried by a test.

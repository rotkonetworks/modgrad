# Perception by querying

The brain never consumes its input. Its **action-sync** state forms queries over a bank of features (a frozen encoder, or `ExpertMemory` tokens on the bus). What it reads each tick is what it chose to look at. What persists is its own model of the scene, not the input.

## 1. Primitives

```rust
enum SyncSets { Split /* action → queries, out → outputs (default) */, Shared /* ablation */ }
enum SyncNorm { LegacySqrt /* old checkpoints only */, Linear /* CMM App. A.3, default */ }

struct Glimpse { key: Vec<f32> /* where (attention target) */, predicted: Vec<f32>, read: Vec<f32> }
// one tick: query ← action-sync; predicted ← predict(query, memory); read ← attend(bank, query);
//           surprise = ‖read − predicted‖ → Interoception.prediction_error
```

- **Sink:** attention always includes a sink key with no value parameter, so "look at nothing" is representable and single-token attention still trains the query path.
- **One focus per tick** by default (k foci is a config, not an accident).

## 2. Hypothesis: two timescales of synchronisation

The query is driven by a **short-horizon** summary of neural state and the readout by a **long-horizon** one (fast-decaying action pairs, slow-decaying output pairs). This is a claim about r_ij, how far back each pair's correlation estimate integrates, not "attention is fast".

**Evidence required** (run on sort/recall, not maze at 3 seeds):
1. Init identical across sets, then diverging; |Δr| from init reported (weak gradients → no claim).
2. `Shared` self-specialises: bimodal r, fast pairs weight the query projection, slow pairs the output projection.
3. Interventions in `Split`: tying or swapping decays degrades looking (attention-centroid movement) and output stability in the predicted directions.
4. Total pair count fixed across arms, identical pair draws, both arms under `SyncNorm::Linear`.

*Motivation:* fixations last a few hundred ms; transsaccadic integration builds one stable percept across many of them.

## 3. Transsaccadic memory

A `WorkingMemory` that bridges glimpses. The name is earned only by the properties below, each mapped to a primitive and a test.

| Biology | Primitive | Test |
|---|---|---|
| Capacity ≈ 3–4 items | K slots (default 4) | performance vs number of objects drops past K |
| Abstract, sparse object representation, not image-like | slots hold encoder-space vectors, never pixels | — (by type) |
| Identity and relations retained; absolute position poorly | slot = (identity, relation-to-others, coarse location) | same/different identity across glimpses ≫ chance; exact position at chance-ish |
| Slow decay | per-slot strength with decay | retention vs ticks since read |
| Maskable: a new strong input overwrites | write gate overwrites the weakest or most-similar slot on high-salience input | a "mask" input mid-sequence erases prior items |
| Remapping: receptive fields shift ~80 ms before the saccade (LIP) | **predict before reading** (`Glimpse.predicted`) | surprise low on revisits, high on true changes |
| Attention precedes the saccade and selects what is encoded | encoding is gated by the attention target of the current query | items near the attended target are retained better |
| Saccadic suppression → stability; change blindness | reduced write gain while the query moves fast | small displacements during large query shifts go undetected; target-only change detected more than whole-scene shift (Irwin & McConkie) |
| PPC disruption cuts capacity 4 → 1 | ablate slots to 1 | the capacity curve collapses |
| Superior colliculus: map of saccade targets | the action-sync query over the bank | — (the query is the target map) |

**Earned-name test (gate):** with memory, glimpse-prediction error falls as a scene is explored and stays low on revisits; ablating the memory makes revisits as surprising as first looks.

## 4. Depth: a consequence of prediction, not a head

Depth is learned by predicting the next view from the brain's own motion (Monodepth-style self-supervision): predict depth + ego-motion, warp the last view, penalise the mismatch. That is the predictive `Glimpse` with a 3D model inside it.

- **Metric scale comes from action:** monocular depth is scale-ambiguous; an agent that knows how far it moved (it chose the action) gets absolute scale. *Motivation:* humans calibrate depth through motion parallax and reaching.
- **No retina/V1–V4 for this:** fixed filters don't learn geometry. Early vision = a frozen encoder, or features learned by this prediction loss.
- **Baseline / bootstrap:** a frozen depth expert (e.g. Depth Anything V2 small) on the bus.
- **Evaluation:** synthetic worlds first (exact depth from the renderer, used only to check, never to train). Real world: Pumpire (arXiv 2610.12423; tape-measured point-pair distances, needs depth + intrinsics, report normal/challenging splits, AE/RE/δ1.05 and cross-view RSD).

## 5. Order
`SyncNorm::Linear` + sink (`feat/cmm` part 1) → CMM `WorkingMemory` + reproduction gate → Split vs Shared study (§2) → `TranssaccadicMemory` on a synthetic glimpse world (objects + occluders, rendered frames) → video bank with Sheaf consistency.

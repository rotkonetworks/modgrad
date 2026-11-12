# HEBB-1: pair-state memory with sparse wide keys as the binder (pre-registered 2026-11-12, before any code or run)

**Why.** Two from-scratch writers failed the same way on JG-0's two-person world: they know the candidate values and cannot say whose is whose (JG-0: 20.8 against a bag-of-words 33.3; RW-1: rows 0.321, pooled 0.295, bag 0.390). Both had to *discover* where to put a fact. RW-3 then showed that state per entity works when the entity structure is given.

Adopted from the Dragon Hatchling papers (Kosowski et al., arXiv 2509.26507; BDH-CQ, arXiv 2608.09888, read on 2026-11-12, agreed with the user): keep the memory as **pair state**. A fact is written as a strengthened link between a key ("who, and what about them") and a value, by an outer product, and read back by a key. The write binds by construction: nothing chooses a slot. Different facts are kept apart by keys that are **positive, sparse and very wide**. If this binds, the entity list of RW-3 need not be handed over.

This is the SDK's fast-weight tier (`GatedDeltaMemory`, memory-tiers.md) made wide, sparse and persistent over the text.

## Task, test and bar: RW-1's, unchanged

JG-0's world, renderings, splits and 1,000 test worlds; M1 raw; the same reader input (frozen SmolLM2-360M input embeddings); the same training budget (20,000 steps, batch 16 worlds, Adam lr 1e-3, clip 1, seeds 0/1/2). See [rw1-routed-rows.md](rw1-routed-rows.md). The bag-of-words floor measured there is **0.390**, so the bar is **0.590**.

## Memory

- The same GRU controller reads the tokens. At each token it emits a **key** k, a **value** v (64 floats) and a write gate g.
- **Write:** σ ← σ + g · k̂ vᵀ, with k̂ the normalised key. **Read:** a = σᵀ q̂ for a query key q made from the question. The state σ is never pooled and no slot is chosen.
- Implemented in the equivalent linear-attention form, a = Σ over tokens g (k̂ · q̂) v, so σ is not materialised.
- The reader is RW-1's, with the attention over rows replaced by this read: [a; question features] → MLP → 64 classes.

| arm | key |
|---|---|
| **HEBB-SPARSE** | 4,096 wide, positive: k = ReLU(W h + b), and the query likewise from the question features. Biases start at 0; no sparsity penalty (as BDH). The measured active fraction is reported |
| HEBB-DENSE | 64 wide, signed, no ReLU: the same write and read with a small dense key |
| ROWS, POOLED, BAG | RW-1's measured results on the same test worlds (0.321 / 0.295 / 0.390); not rerun |

## Rules

- **Primary:** HEBB-SPARSE M1 raw, mean over 3 seeds, against the bar JG-0 and RW-1 missed.
  - **BINDS:** ≥ 0.590 (the floor + 20 points).
  - **NO:** < 0.490 (under floor + 10).
  - **INCONCLUSIVE:** otherwise.
- **Secondary:** HEBB-SPARSE − HEBB-DENSE, paired by test world (≥ +10 points: the wide sparse key matters; otherwise the outer-product write is what matters, or neither).

## Diagnostic, adopted from BDH-CQ's "short against supported" design: where does it fail?

RW-1 could not say whether its writers failed to bind at all or failed only on names and templates they had not seen. Each new arm is therefore also scored on three more sets of 1,000 fresh worlds (fixed seeds, never trained on):

| set | names | templates |
|---|---|---|
| TEST (the registered one) | held out | held out |
| A | training pool | training |
| B | training pool | held out |
| C | held out | training |

- A high and TEST low: it binds, and does not generalise. B and C say which of the two is the obstacle.
- A low: it does not bind even in distribution.

## Predictions

My forecasts for new mechanisms were poor all day (RW-1 rows 0.75 predicted, 0.32 measured), so these are deliberately cautious.

| M1 raw | TEST | A | B | C |
|---|---|---|---|---|
| HEBB-SPARSE | 0.47 | 0.80 | 0.65 | 0.55 |
| HEBB-DENSE | 0.44 | 0.75 | 0.60 | 0.52 |

- Primary about 0.47 → **NO**, narrowly. I expect it to bind in distribution (set A) and to lose most of that on held-out names, because the write key has to carry a never-seen name through the pronoun sentences inside a 128-float controller state. About a 30% chance of BINDS.
- The feeling stays near chance (0.25–0.30).
- Active fraction of the sparse key: about 30% (ReLU with no penalty is not very sparse at this size; BDH reports 5% at much larger n).

## What follows

- **BINDS →** the pair-state write replaces the given entity list in RW-3's stream (with an overwrite when a key gets a new value), and becomes the row store of [memory-review.md](memory-review.md) §4.1.
- **Binds in A, fails on held-out names →** the key must be built from the name's own tokens on both sides (write and read), not carried through the controller; that is one change, tested next.
- **Fails in A →** the binder is not the problem this writer has; the controller is, and the next candidate writer is the BDH-GPU core itself (its listing is public).

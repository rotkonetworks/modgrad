# E25: retrieval keys for the episodic tier (pre-registration)

Written 2026-11-09, **before any code or run**. Follows [e24-episodic.md](e24-episodic.md): the episodic tier matches the fully rehearsed bank with no training. Its only gap is retrieval@1 on the reworded question: **66.7%** on trained facts, and 78.3% on the 60 held-out facts with the E24 key.

## 1. Candidates (task-neutral; none uses relation, name lists or templates)

| key | rule |
|---|---|
| K0 | E24's key: block-8 states, mean over tokens after the first, minus the calibration mean; cosine |
| K1 | K0 with **IDF-weighted** mean: token weight log(N / (1 + df)), with df over the calibration sentences plus every stored statement (the store's own corpus, updated as it grows) |
| K2 | **max-pool** of the centred block-8 states over tokens after the first; cosine |
| K3 | **BM25** over token ids (k1 = 1.2, b = 0.75, df from the store's statements) |
| K4 | **hybrid:** z-scored K0 cosine + z-scored BM25 over the stored set, equal weights |
| K5 | **two layers:** K0 + block-28 last-token cosine, summed. Block 28 last token gave 85.0 on held-out reworded questions but 36.7 on cues |

## 2. Selection (on held-out facts only, as E24 amendment 1)

- The 30 distractor and 30 control facts are stored together, and each is queried with its own cue and reworded prompt.
- **Rule:** the highest held-out reworded retrieval@1 among keys with held-out cue retrieval@1 ≥ 90. Ties go to the simpler key, in table order.
- No trained fact's retrieval or recall is read before the choice.

## 3. Confirmation (on trained facts, E24's harness unchanged except the key)

- E24's schedule, three seeds (cohort splits), ALWAYS read, test 7.
- **Primary:** reworded-question recall over 30 trained facts against E24's **70.0**.
- **BETTER:** Δ ≥ +5 and > 2 × pooled std, with control within ±10.
- **NO:** |Δ| < 5.
- **WORSE:** Δ ≤ −5.
- **Reported:** retrieval@1 for cue and question, cue recall, control, interference.

**Predictions (now):**
- BM25 (K3) or the hybrid (K4) wins the selection. Each fact names its person, an exact token match that BM25 rewards and a mean of hidden states blurs.
- Held-out reworded retrieval ≈ 95 with K4.
- Confirmed PARA ≈ 88 (0.95 × 93 + 0.05 × 30), so BETTER (+18).
- **If so, this benchmark is solved by lexical retrieval.** That shows its limit rather than a capability: names are unique here. The harder retrieval tests are people with shared names or updated facts (state-tracking PEOPLE, E8) and LoCoMo. E25's job is to fix the key so those tests measure the tier, not a bad key.

## 4. Build

- `bin/e24_keys` gains K1–K5.
- `bin/e24_episodic` gains `--key K`; its default stays K0, so E24 reproduces.
- **Compute:** CPU minutes.

## RESULT (2026-11-09): K5 selected; confirmed BETTER (+16.7 on the reworded question)

**Selection on held-out facts** (`benchmarks/e25_keys/selection.txt`, retrieval@1 of 60):

| key | cue | reworded |
|---|---|---|
| K0 (E24) | 95.0 | 78.3 (reproduces E24 amendment 1) |
| K1 IDF mean | 98.3 | 75.0 |
| K2 max-pool | 96.7 | 38.3 |
| K3 BM25 | 100.0 | 63.3 |
| K4 hybrid | 100.0 | 83.3 |
| **K5 K0 + block-28 last token** | 95.0 | **90.0** (selected) |

**Confirmation on trained facts** (E24's harness, `--key K5`, `benchmarks/e25_keys/k5_stdout.txt`), test 7:

| | E25 (K5) | E24 (K0) | STUDY-ALL bank | MASSED bank |
|---|---|---|---|---|
| reworded question | **86.7** | 70.0 | 66.7 | 54.4 |
| cue | **100.0** | 96.7 | 95.6 | 57.8 |
| retrieval@1, cue / reworded | 96.7 / 93.3 | 90.0 / 66.7 | — | — |

- **Primary: Δ vs E24 = +16.7.** The per-seed values are identical (86.7 ×3 vs 70.0 ×3, pooled std 0), so **BETTER.**
  - **Caveat:** at test 7 every fact is stored whatever the cohort order, and nothing is random, so the three seeds are not independent replicates. The verdict rests on one deterministic comparison of 30 facts.
- Control −6.7 / +0.0, within ±10. Interference 0.
- With K5, the episodic tier now beats the fully rehearsed bank by +20.0 on the reworded question (E24's own verdict line: REFERENCE HOLDS), with no training.

**Predictions:** I predicted BM25 or the hybrid would be selected; it was the two-layer key; BM25 alone reached only 63.3 on held-out reworded questions. I predicted PARA about 88; it was 86.7.

**Reading.**
- With a key that reads both the middle-layer content (block-8 mean) and the late-layer summary of the whole text (block-28 last token), the episodic tier finds the fact for a reworded question 93% of the time. Recall then sits near the in-context ceiling: 86.7 against 93.3 with the statement in context.
- The statement→question gap that resisted E20, E21, E22 and FC-1 is closed on this benchmark by retrieval, not by training.
- **Limit (as §3 said):** unique names make this set easy. The next tests of the tier are:
  - shared names and updated facts (state-tracking PEOPLE, E8's supersession);
  - scale (thousands of episodes);
  - LoCoMo.
- The keys should then move into the SDK. `EpisodeStore` gains a two-layer dense `what` facet; one implementation per tier.

## K5 in the SDK store (2026-11-09; `benchmarks/e25_keys/k5_via_store_*`)

- **The key now runs through `EpisodeStore`.** The `what` facet is K5's fixed vector `[unit(block-8 mean, centred) ; unit(block-28 last token)]`, 2·d wide, `EncoderId` version 3 (`KeyIndex::facet`). The ALWAYS read is `EpisodeStore::nearest_dense`. Its cosine is half the K5 score, so the ranking is the same.
- **`e24_episodic --key K5 --via-store` reproduces the confirmation exactly:**
  - reworded question 86.7, cue 100.0;
  - the same Δs against STUDY-ALL and MASSED;
  - retrieval@1 on every test of every seed identical to the `KeyIndex` run.
- No new SDK method was needed: dense recall over a two-part facet is K5.
- **Not covered by a fixed facet:** keys that depend on the store's statistics (K1's IDF, BM25, the token keys K6/K7). They would need a store-side scorer, which E27/E28 give no reason to build yet.

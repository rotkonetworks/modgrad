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

## RESULT

(empty: not run)

# Weight-space reading and editing (WSP-0 calibration, WSP-1 edit): pre-registration

Written 2026-11-03, **before any run**.

Source: Takehi, Teoh, Zhang, Khattab, *Sparks of Weight-Space Programming* (blog, 2 Nov 2026; logs public).
- A frontier LLM read and edited network weights with no gradients.
- The Qwen3.5-0.8B MATH gain came from removing one looping direction.
- Their own controls failed where no single component caused the failure (Gemma), and from weights alone on 270M sycophancy (they succeeded only with attention patterns).

**Our question:** can a subagent (Claude Fable 5.1) do this on our own small networks, and fix a known failure in our 360M?

**Guards (all experiments):**
- the agent never sees evaluation items;
- every edit is an exact, logged, reversible diff;
- nothing edited ships without the user's review;
- every gain is compared with a same-size random-edit control.

## WSP-0: calibration, can it read anything real? (gates WSP-1)

**Networks.** Three M3c Magnus key encoders (carlsen-test.md §11–12), identical architecture and size (1,706,256 bytes each):
- one trained with same-player and same-game positives (seed 0);
- the same recipe with seed 1;
- same-game positives only, no player information (`--p-same-game 1.0`).

**Blinding.**
- The three files are copied to a scratch directory as `net_A.bin`, `net_B.bin` and `net_C.bin`, under a random mapping that I hold and the agent does not see.
- The agent gets: the encoder's source (architecture and file format), a description of the training objective family ("contrastive key encoder for chess positions; positives are positions from the same game, and possibly positions of the same player"), and Python with numpy.
- It may not run the encoder on any position. It may not read carlsen-test.md, the training code's flags, or `data/lichess/`.
- **Limit:** blinding is enforced by instruction, not by sandbox. That limit is reported with the result.

**Sealed (2026-11-03 04:16, before the reader started):** the mapping file sha256 is `c5045bc80630b205c12684f4e00fccae73f05eef1b9324338e16565d6bf479c4`. It is kept outside the repo and the reader's directory, and opened only after the answer is committed.

**Questions.**
- Q1: which two networks were trained with the same recipe (different seeds)?
- Q2: which network had no player information?
- Each answer comes with a confidence and the weight evidence for it.

**Pass rule.**
- Both answers correct = PASS.
- Chance is 1/3 for each question, and the two answers are linked (getting Q1 right fixes Q2), so chance for both correct is 1/3.
- One attempt only.
- **On FAIL, WSP-1 is not run.**

**Prediction (now):** FAIL, about 70% likely. The difference is subtle: players add 0.02–0.05 of far identity. A reader may find the seed pair from weight statistics, but naming which net lacks player information needs a mechanism, such as an input-embedding direction for player style, that may not exist in a distinguishable form.

### WSP-0 reader's answer (committed before the key was opened)

Reader: Claude Fable 5.1 subagent, weights and source only, no forward passes, ≈ 6 min.
- **Q1, same recipe: A and C** (confidence 0.90).
- **Q2, no player information: B** (0.88).

Its evidence:
- **(i) Shared initialisation.** The 32 never-active input columns (pawns on ranks 1 and 8) get no gradient, so they keep their initial values. They are **bitwise identical in B and C**, so B and C share an initialisation seed, and the reader argued the same-recipe pair must differ in seed.
- **(ii) Function-level similarity, independent of init.** The W1 and W2·W1 Gram correlations make A–C the most similar pair (0.79–0.83 vs about 0.69–0.70 for either pair with B), and A and C are within 0.4% of each other in weight norms and effective rank.
- **(iii) Directional, not decisive.** B's 25% larger weights, its lower output rank, and the shift of its first layer from knights and bishops toward kings.

**Note before unblinding:** leg (i) is a fact about the training seeds, not about what the networks learned. If it decides the answer, a pass shows that reading the weights found the *seeds*, not the *recipe*. Leg (ii) is the recipe evidence that counts.

### WSP-0 RESULT (2026-11-03): PASS, with a caveat on what passed

- **Key opened after the answer was committed (fc2b914):** A = seed 1, B = game-only, C = seed 0. Its sha256 matches the sealed hash.
- **Both answers correct: PASS** by the pre-registered rule.

**How strong it is:**
- **The seed leg is not a reading of what was learned.** The game-only network was trained from the same initialisation seed as seed 0, so B and C share bitwise-identical untouched columns. That alone solves this design: it is bookkeeping about seeds.
- **The independent recipe leg points the same way.** A–C is the most similar pair on init-invariant function-level measures (Gram correlation 0.79–0.83 vs 0.69–0.70 for either pair with B).
- **But it rests on one same-recipe pair,** with no estimate of seed-to-seed spread.
- So WSP-0 shows the reader extracts real structure from raw weights, including a seed fingerprint we had not thought of. It does **not** yet show that reading recovers *what a network learned*.
- My prediction (FAIL, about 70% likely) was wrong in outcome. It was partly right about the hard part: the player-specific evidence (iii) was weak.

**Design lesson for the next read test:** blind networks must differ in initialisation seed in every pair, so seeds cannot leak.

The gate to WSP-1 opens under the registered rule. WSP-1's own controls (held-out worlds, random-edit controls) do not depend on this caveat.

## WSP-1: fix the 360M's "nearest, not latest" bias by editing weights (design; runs only after WSP-0 PASS)

**Failure.** E8 (ctm-lm.md §12): given both values in its notes, SmolLM2-360M takes the one nearest the question, labelled "Latest" or not. Current is 40–48%, Previous 69–79%, depending on note order.

**Agent setup.**
- The 360M f32 weights and a Python/Rust sandbox.
- The E8 description, with training worlds only (`training_timeline`).
- A budget of 50 forward passes, each a batch of ≤ 64 prompts from training worlds. No gradients and no training loops.

**Pass rule, on held-out worlds (`heldout_timeline`, never shown):**
- **EDITED:** Current accuracy ≥ +10 points over base, reading the same resolved notes in both orders.
- Previous not lower by more than 3 points.
- When, Where, Alias and Lure not lower by more than 3 points each.
- Calibration NLL drift ≤ +0.05 nats.
- Three random edits that touch the same tensors with the same number of changed weights and the same norm must all stay within ±3 on Current.
- Otherwise: NOT EDITED.
- The diff (tensor, indices, old and new values) and the agent's stated mechanism are committed with the result.

**Prediction (now):** if WSP-0 passes, EDITED about 35% likely. The bias may be spread across positional attention rather than one head.

### WSP-1 amendments (2026-11-03, before any edit exists)

- **Current rule:** the **mean of the two note orders** must rise by ≥ 10 points over base, and **neither order may fall by more than 3 points**. Per-order differences are reported.
- **Baseline (harness `final`, zero edit, held-out worlds 0–7, calibrated):**

  | | Current | Previous | When / Where / Alias / Lure |
  |---|---|---|---|
  | oldest first | 58.3% (28/48) | 66.7% (32/48) | 100 |
  | newest first | 35.4% (17/48) | 64.6% (31/48) | 100 |
  | mean | 46.9% | 65.6% | 100 |

  The calibration NLL baseline was cut short by the game guard; it is re-run before the agent starts.
- **Item count and noise:** 48 items per order, so +10 points of the mean is about 10 items over 96. The 3 random-edit controls set the noise floor, as registered.
- **Harness limits** (reported with the result): the ledger location, the ban on `final`, and the ban on the agent's own forward passes are enforced by instruction, not a sandbox. Every held-out sentence contains a refused word; day/place stamps alone cannot be refused.

### WSP-1 RESULT (2026-11-03): NOT EDITED

Pre-registered held-out evaluation (`wsp_harness final`, worlds 0–7, calibrated), run on the submitted edit, which was committed before scoring (106cce5, sha256 0d194bb6…):

| | Current (mean / oldest / newest) | Previous | When / Where / Alias / Lure | NLL |
|---|---|---|---|---|
| base | 46.9 / 58.3 / 35.4 | 65.6 | 100 | 3.9171 |
| **edited** | **51.0 / 58.3 / 43.8** | 67.7 | 100 | 3.9194 (+0.0023) |
| random control 0 | 46.9 / 58.3 / 35.4 | 66.7 | 100 | 3.9175 |
| random control 1 | 50.0 / 58.3 / 41.7 | 64.6 | 100 | 3.9125 |
| random control 2 | 50.0 / 58.3 / 41.7 | 64.6 | 100 | 3.9255 |

**Verdict.**
- **Current +4.2 mean (needs ≥ +10): MISS.** All the gain is in the newest-first order (+8.3), the order the bias hurts; oldest-first +0.0.
- **Two of the three same-size random edits moved Current +3.1.** The edit's +4.2 is within about one item of what random edits of its size do.
- Everything else holds: Previous +2.1, other kinds unchanged, NLL drift +0.0023.

**Reading.**
- On fresh *training* worlds (10–19) the agent measured +13 to +22 on Current. Held-out it is +4.2: the edit did not generalise, or 30–48 items per order were too few to tell.
- The agent's mechanism, derived from weights and 49 probes, is specific and plausible: positional "now/before" routing, label information present in low-frequency RoPE key dims, damping of single heads by MLPs 24–27. It was not enough to move behaviour reliably.
- This matches the source post's own Gemma control: editing can remove a single obstacle (looping), but this bias is spread across heads and MLPs, with no single component to switch off.
- My prediction (EDITED ≈ 35%) and the agent's (≈ 60%) are both recorded above.
- **No re-run with changed knobs under this registration.**

**Note for any future read/edit test:** 48 items per order and 3 controls give a noise floor near ±3 points. A +10 bar is reachable only by a large effect. A successor should use many more held-out worlds before attempting smaller effects.


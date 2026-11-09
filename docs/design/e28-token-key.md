# E28: a token-level key for the latest change (pre-registration, reader-free)

Written 2026-11-09, **before any code or run**. Follows [e27-latest.md](e27-latest.md). E27 found that sentence keys find the event that last changed the asked key at top-1 only 25% of the time, against 87% at top-20. The misses are later events about *other* entities (Train: 135 of 142 on INVENTORY, 65 of 105 on PEOPLE). A sentence vector carries an event's topic, not whose state it changes.

**Question.** Does a token-level key (late interaction: every question token finds its best-matching event token) put the latest change on top? Alone and with E27's recency prior. Same harness, store, ground truth and splits as E27.

## 1. Keys (added to `keys25`; task-neutral, no names or templates)

| key | score of a stored event for a question |
|---|---|
| **K6** MaxSim | mean over the question's tokens (after the first) of the max over the event's tokens (after the first) of the cosine between centred block-8 states (K0's rows) |
| **K7** IDF-MaxSim | K6 with each question token weighted by its IDF (K1's weights: calibration texts plus the stored events), normalised by the sum of weights |

## 2. Rules and selection (E27's harness)

- **Rules:** TOP1 and RECENCY-λ (λ ∈ {0.25, 0.5, 1, 2, 4}, z over the episode's events) for each of K6 and K7: 12 rules. E27's SIM-TOP1 (K5) and RECENCY-1 (K5) are reported as references.
- **Selection:** on E27's Train split (seed 1, 40 units), highest pooled exact retrieval@1, ties to table order (K6 before K7, TOP1 before RECENCY-λ in increasing λ). No Test number is read before the choice.
- **Primary (Test, E27's 120 units):** the selected rule − K5 SIM-TOP1, pooled exact, paired per episode, s.e. over episodes.
  - **YES:** ≥ +20 and > 2 × s.e.
  - **NO:** < +20.
  - **INCONCLUSIVE:** otherwise.
- **Reported:** per domain and age bin; value hit; recall@{1, 5, 10, 20} for K6 and K7. On Train only, the same miss diagnostic as E27 (different entity vs the subject in another role).

**Predictions (now):**
- **K7 is selected,** with recency (RECENCY-1 or 2). IDF removes "Where", "is", "now" and "?", which every question shares, and leaves the name.
- **Test exact:** PEOPLE about 40 (role confusions remain, e.g. "Ravi is now Sanna's manager" for "Where is Ravi?"), INVENTORY about 60 (items are named once per event, and an event names its item).
- **Pooled about 50,** +25 over K5 SIM-TOP1 → **YES.**
- **What remains wrong on Train:** most misses on PEOPLE name the subject in another role; on INVENTORY, mostly a near tie between the latest change and an older change of the same item, which recency resolves only partly.
- **If NO:** retrieval by similarity of any granularity does not solve supersession on these worlds. The "now" must come from a state written per entity (consolidation), and the next test trains it.

## 3. Build and compute

- `keys25`: `Key::K6`, `Key::K7` in a separate `Key::TOKEN` list. `Key::ALL` stays E25's six candidates, so E25 reruns unchanged.
- `bin/e27_latest --keys k6k7` runs E28's rule set, writing to its own directory. E27's default rule set is unchanged.
- **Compute:** as E27, plus a 20×40-token max-cosine per question-event pair: seconds. Local CPU.

## Selection (2026-11-09, Train, seed 1, 40 units, 443 questions; `benchmarks/e28_token_key/train/summary.txt`), recorded before any Test number

- **Regression:** E27's Train run through the generalised binary reproduces every number (only the recall label read "K3" for "BM25", fixed).
- **Selected: K7-RECENCY-2,** pooled exact **45.1** (K7-RECENCY-4 ties at 45.1; table order picks λ = 2). The K5 references: SIM-TOP1 28.9, RECENCY-1 31.8. So **+16.2 on Train**, below the +20 bar there.

| Train, exact | TOP1 | RECENCY-1 | RECENCY-2 | RECENCY-4 | recall@1/5/10/20 |
|---|---|---|---|---|---|
| K6 PEOPLE / INVENTORY | 12.2 / 35.4 | 23.9 / 48.8 | 24.9 / 50.0 | 21.8 / 50.8 | 12.2/49.7/71.1/86.3 · 35.4/72.0/88.6/94.7 |
| K7 PEOPLE / INVENTORY | 16.2 / 37.0 | 22.8 / 52.0 | **26.4 / 60.2** | 24.9 / 61.4 | 16.2/56.9/78.7/92.4 · 37.0/77.6/91.1/96.3 |

- The token keys alone (TOP1) are no better than K5 (27.8 vs 28.9 pooled). What changes is that **recency now helps a lot** (+17 for K7 against +3 for K5). The token key ranks the asked entity's events together, so a recency prior picks the newest among *them*, not among neighbours.
- PEOPLE stays low (26.4): the role confusions, as predicted.

## RESULT (2026-11-09, Test, seed 0, 120 units, 1,323 questions; `benchmarks/e28_token_key/test/summary.txt`): **NO** (+15.4 against a bar of +20)

**Primary:** K7-RECENCY-2 − SIM-TOP1 = **+15.4** per episode (sd 20.5, s.e. 1.9). Pooled, it is 42.0 vs 25.3 (+16.7). Clearly positive (8 s.e.), but under the registered +20, so **NO**.

| Test, exact | SIM-TOP1 (K5) | K7-TOP1 | **K7-RECENCY-2** | K7 recall@1/5/10/20 |
|---|---|---|---|---|
| PEOPLE (593) | 18.4 | 17.0 | **23.6** | 17.0 / 56.5 / 76.1 / 92.9 |
| INVENTORY (730) | 31.0 | 41.0 | **56.8** | 41.0 / 78.4 / 90.4 / 96.6 |
| pooled | 25.3 | 30.2 | **42.0** | 30.2 / 68.6 / 84.0 / 94.9 |

**By age, K7-RECENCY-2 vs SIM-TOP1:**

| age | PEOPLE | INVENTORY |
|---|---|---|
| 0 | 33.2 vs 14.2 | 45.4 vs 12.4 |
| 3+ | **9.6 vs 22.3** | 65.9 vs 40.9 |

On PEOPLE, recency *hurts* the oldest facts, and at λ = 4 their score falls to 2.1.

**Predictions:**

| | predicted | measured | |
|---|---|---|---|
| K7 with recency selected | K7, RECENCY-1 or 2 | K7-RECENCY-2 | right |
| Test exact, PEOPLE | about 40 | 23.6 | wrong |
| Test exact, INVENTORY | about 60 | 56.8 | about right |
| pooled | about 50, YES | 42.0, NO | wrong |

**Reading.**
1. **The token key fixes INVENTORY's "different entity" problem.** INVENTORY exact goes 31 → 57, and at age 3+ 41 → 66. An event that does not name the asked item now ranks low.
2. **PEOPLE barely moves (18 → 24).** Its events name several people in different roles: "Q joins P at T", "Ravi is now Sanna's manager". Matching tokens cannot tell the person whose state changes from a person merely mentioned.
3. **A recency prior is a trade, not a fix.** It helps facts changed recently and hurts facts that last changed long ago, because there is almost always a newer event *mentioning* the entity. The same λ helps age 0 by +19 and costs age 3+ −13 on PEOPLE. A store read that ranks by similarity and time cannot know which events *change* the asked thing.
4. **Over E26–E28,** retrieval from an append-only store (sentence keys, token keys, BM25, recency) reaches 42% exact on "what is true now". The latest event is in the top 20 95% of the time, but only knowledge of what each event *changes* picks it out. That is structure at write time, not a better read.
5. **Next, as §2 said for NO:** a state written per entity, i.e. consolidation. The episodic tier keeps every event (cheap; good for "what happened"). A second store keeps, per entity and attribute, the latest value, and each new event *overwrites* its slot. The open question is who decides the slot. Candidates:
   - (a) the frozen LM, prompted to name the subject and attribute of an event (a reader-free check against the simulator's log);
   - (b) the CTM, trained to update a state from events, with ORACLE-STATE as the target.

   (a) is cheap and measurable now on the 360M and 3B; (b) is the real goal. The next pre-registration is (a) as the baseline for (b).

**Train miss diagnostic (registered in §2; K7-RECENCY-2, `train/rows.jsonl`):**

| misses | pick names the subject, later event | pick names the subject, earlier event | other entity |
|---|---|---|---|
| PEOPLE (145) | 83 | 54 | 8 |
| INVENTORY (98) | 10 | 84 | 4 |

- With the token key, almost every miss is an event **about the asked entity** (E27's K5 misses were mostly about other entities).
- **PEOPLE, later:** the subject in another role or attribute: "Ana's new manager is Ifeoma." for "Where is Ana now?"; "Ravi is now Ifeoma's manager." for "Who manages Ravi now?".
- **PEOPLE, earlier:** an older change of the same person scored higher: "Ana was at home, and Sanna came along there." over "Sanna is at the gym now…".
- **INVENTORY, earlier:** an older move of the same item outscored the latest: "…moves the pen from the cupboard to the red box." over "Ben throws the pen away."
- **Caveat:** the subject test is a substring match, so "cup" also matches "cupboard"; a few INVENTORY "names subject" rows are really about the cupboard.
- **The two remaining failures are role and recency within one entity's events,** which matches reading 2–3: knowing *which* events change the asked attribute is the missing piece.

## Check before the next design: ORACLE-SLOT (registered 2026-11-09, before the run)

- **Question:** can the 360M answer from the single right event? E26 found it cannot use the 10-entity ORACLE-STATE string, but E24/E25 show it reads one sentence near ceiling.
- **Setup:** E27's Test questions that have a `last_event`, at age ≥ 1. E26's scoring (options prompt, log-prob, calibrated against NONE).
- **Contexts:**
  - NONE;
  - **ORACLE-SLOT:** the opening plus "Events:\n{the last_event sentence}";
  - ORACLE-STATE (E26's, for reference).
- **Rule:** ORACLE-SLOT − NONE on the raw sum ≥ 20, pooled → the 360M is a valid reader *for one retrieved event*. The next test of this line (write-time slots) can then have a recall primary on the 360M. Otherwise any recall claim needs the 3B.
- **Prediction:** valid on both domains, about +35 pooled raw.

**ORACLE-SLOT RESULT (2026-11-09, Test, 120 units, 927 questions at age ≥ 1; `benchmarks/e28_token_key/oracle_slot/oracle_slot.txt`): INVALID by the registered rule.**

| raw / calibrated | NONE | ORACLE-SLOT (the one right event) | ORACLE-STATE (the whole state) | slot − NONE, raw |
|---|---|---|---|---|
| PEOPLE (382) | 17.5 / 14.9 | 24.6 / **50.5** | 17.0 / 28.3 | +7.1 |
| INVENTORY (545) | 24.0 / 23.7 | 42.6 / **53.9** | 28.1 / 31.4 | +18.5 |
| pooled (927) | 21.4 / 20.1 | 35.2 / **52.5** | 23.5 / 30.1 | **+13.8** |

- **The rule (raw ≥ +20) fails:** +13.8 pooled, so the 360M is not a valid reader for a recall primary on this line. My prediction (+35, valid) was wrong.
- **Reported, not deciding:** the calibrated score more than doubles with the single right event (20.1 → 52.5), and beats the whole true state (30.1) by 22 points. Given one sentence, the 360M does use it; its raw choice is dominated by its prior over the candidate names, which calibration removes.
- **Consequence:**
  - a recall test of write-time slots on this line needs the 3B (state-tracking item 5, the user's decision), or a registered calibrated primary;
  - reader-free tests (slot assignment against the simulator's log, as E27/E28) stay valid with any model.

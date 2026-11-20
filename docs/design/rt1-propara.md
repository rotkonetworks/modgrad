# RT-1: the state memory on real text (ProPara) (pre-registered 2026-11-20, before any code or run)

Every memory test so far used a synthetic stream with five event types. RT-1 runs the memory on **human-written text**: ProPara (Dalvi et al., NAACL 2018; github.com/allenai/propara, Apache-2.0), paragraphs describing processes (photosynthesis, fossil formation, erosion …) where crowdworkers labelled, after every sentence, each participant's location, or `-` (does not exist) or `?` (unknown). The text has what our stream lacks: pronouns (`it`), descriptions, and sentences that change a participant without naming it (`Is buried in mud and silt.`).

## Task, in our memory's terms

- **Entities:** the paragraph's participants (given, as GIVEN-LIST; a participant like `plant; animal` has several names).
- **A change** of participant p at sentence k: its label after sentence k differs from its label before (move, creation `-`→x, destruction x→`-`, `?`→x and x→`?` count).
- **The memory writes** (p, k) entries; a chain per participant, in sentence order.
- **Questions (reader-free, as before):** for every participant p and every step k = 1 … n: *which sentence last changed p, at or before step k?* (answer: a sentence index, or "none yet"). NOW = the question at k = n; PAST = all k < n. Scored exact, per paragraph (mean over its questions), then mean over paragraphs.
- **Out of scope:** the location *value* (a span that is often not in the sentence). RT-1 measures whether the memory knows *when* each entity changed, which is what the chains, budget and drop policy work on.

Data: `data/emnlp18/grids.v1.{train,dev,test}.json` (391 / 43 / 54 paragraphs), read from a read-only clone. Test is scored once.

## Arms

| arm | write decision |
|---|---|
| MENTION (rule baseline) | p changes at k iff one of p's names (any of its words, lower-cased, whole word) occurs in sentence k |
| **SYN** (zero-shot transfer) | VAR-3's DISCOVERED-WIDE-V2 write policy, trained only on our synthetic stream (seeds 0/1/2), run on each sentence with ENT-1's candidates (every word, block 22 + line end, z-scored with its own Train statistics); a write under the location attribute under a word that is one of p's names is a write for p |
| **PP** (trained on ProPara train) | a query-conditioned MLP (below), trained SUP on the 391 train paragraphs' changes, seeds 0/1/2, 30 epochs, model chosen at the last epoch (no dev selection) |
| ORACLE | the gold changes |

**PP's features**, per (p, k), from the frozen SmolLM2-360M at block 22, bf16, CPU: encode `sentence 1 … sentence k` + `\n` + `p`'s first name as one text; take (1) the hidden state at the last token (the name read after the paragraph so far), (2) the hidden state at the end of sentence k, (3) the mean hidden state of p's mention in sentence k if one of its names occurs, else zeros, and (4) a mention flag. RW-3's MLP shape, sigmoid output, threshold 0.5; z-scored with Train statistics.

No budget: paragraphs are short (≈ 6–10 sentences, ≈ 4–6 participants), so m = ∞ only; the drop policy is not exercised by RT-1.

## Rules

- **Validity:** ORACLE scores 100. MENTION is computed by a stdlib script independently of the Rust binary and must agree with it exactly.
- **Primary (does the memory work on real text?):** PP − MENTION, combined (all questions), paired by paragraph, mean of seeds: **WORKS ON REAL TEXT** if ≥ +10 points and > 2 s.e.; **NO** if ≤ 0.
- **Secondary (does the synthetic training transfer?):** SYN − MENTION, same cell: **TRANSFERS** if ≥ +5 and > 2 s.e.; **NO** if ≤ 0.
- **Reported:** change detection precision / recall / F1 per arm; by change kind (move, create, destroy); and by whether p is named in sentence k (named vs not: pronoun, description or elided). The not-named cell is where MENTION scores zero recall by construction and is the measure of co-reference.

## Predictions

| arm | combined | change recall, named / not named |
|---|---|---|
| MENTION | 52 | 75% / 0% |
| SYN | 40 | 45% / 5% |
| PP | 66 | 80% / 40% |
| ORACLE | 100 | |

- Primary +14 → WORKS ON REAL TEXT. Secondary −12 → NO: a writer trained on five synthetic event types does not transfer to science prose (different verbs, implicit subjects), which is the lesson of every VAR test.
- MENTION over-writes (a participant named in a sentence that does not change it), so its precision is low (≈ 45%) and its recall on named changes high.

## Code and compute

- `crates/modgrad-lm-memory-bench/src/bin/rt1.rs`: data loading (paths as flags; the data stays outside the repo, only aggregate results are committed), the four arms, chains, questions, scoring, rows/summary; SYN reuses the VAR-3 run's write policy by retraining it with the registered VAR-3 arguments if its weights are not saved. `benchmarks/rt1/primary_rt1.py` and `benchmarks/rt1/mention_check.py` (stdlib).
- Runs on bkk07 under the watchdog.

## RESULT (2026-11-20, bkk07, ProPara test, 54 paragraphs; `benchmarks/rt1/summary.txt`, `run/`): **INCONCLUSIVE** on the primary (PP − MENTION +0.1); SYN **NO** (−8.6)

**Validity:** PASS. ORACLE 100 on dev and test; MENTION equals the independent `mention_check.py` on every field of every paragraph. The retrained SYN writer reproduces VAR-3's Train write counts for all three seeds (PASS).

| arm | NOW | PAST | combined | change precision / recall / F1 | recall named / **not named** |
|---|---|---|---|---|---|
| ORACLE | 100 | 100 | 100 | 100 / 100 / 100 | 100 / 100 |
| MENTION | 51.6 | 67.9 | **65.4** | 52.5 / 76.3 / 62.2 | 100 / 0 |
| SYN | 40.8 | 59.8 | 56.8 | 55.6 / 47.5 / 51.1 | 62.3 / 0 |
| PP | 46.5 | 68.8 | **65.4** | 65.6 / 59.3 / 62.2 | 72.0 / **18.2** |

- **Primary:** PP − MENTION = **+0.09** (s.e. 2.2; seeds +1.4 / −0.9 / −0.2) → INCONCLUSIVE by rule (above 0, far below +10). In plain terms: on real text, the trained writer is no better than writing whenever the participant's name appears.
- **Secondary:** SYN − MENTION = **−8.6** (s.e. 1.7) → **NO**: the writer trained on our synthetic stream does not transfer to science prose (recall 47.5%, 62% even on named changes).
- **Where it stands:** about a quarter of real changes (23.7%) happen in a sentence that does not name the participant ("Is buried in mud", "it", "the remains"). MENTION gets none of them by construction; PP gets 18%. On named changes PP trades recall for precision (72% / 72.7% against 100% / 52.5%), so F1 ends up identical (62.2). PP's training loss fell to 0.05: with 391 paragraphs and 2,881 features per pair, it fits train and does not generalise past the name rule.

**Predictions, recorded honestly:** MENTION 52 predicted, got 65.4; SYN 40, got 56.8; PP 66, got 65.4; primary +14 predicted, got +0.1. SYN NO was predicted. PP's not-named recall predicted 40%, got 18%. I under-estimated the trivial rule (most ProPara questions are answered by "the last sentence that names it", which is the PAST-heavy part of the metric) and over-estimated what 391 paragraphs teach a 2.9k-feature MLP.

**What it says about the algorithm:** the chain memory and the questions are fine (ORACLE 100); on real text the write decision is the whole problem, and it splits in two: (1) **named changes:** knowing that a named participant actually changed (MENTION's precision is 52%), and (2) **unnamed changes (24%):** co-reference and implicit subjects. Our writer was built and tested only on lines where every change names its entity; real text breaks that in a quarter of the cases.

**Next:** co-reference is now measured on real text, not guessed: (a) the pronoun/description test in the synthetic stream (CO-1) with Train variety, so the mechanism can be built where labels are free; (b) for real text, PP with far more training signal: generated process paragraphs with gold change labels from the same writer/checker/veto pipeline, scored on ProPara test, which stays untouched.

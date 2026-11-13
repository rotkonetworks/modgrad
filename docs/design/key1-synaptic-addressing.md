# KEY-1: chains addressed by a sparse latent key, aliases bound in a synaptic matrix (pre-registered 2026-11-13, before any code or run)

The joined memory (JOIN-1/2, ENT-1) finds a chain by an exact key: an entity index or a word. That cannot know that "Mira" and "the warden" are one person. KEY-1 replaces the exact key by a **sparse code computed from the mention's hidden state**, finds a chain by code overlap, and stores "these two codes are the same entity" as a **Hebbian outer product between the two codes in one association matrix**. This is the pair-state (synapse) memory of the BDH line, used where the table memory is blind, while the chains keep the order, time and budget that the table does well.

KEY-1 isolates addressing. Which event writes which attribute, and where the mention is in the sentence, come from the log. Who the mention refers to is not given.

## Stream

- JOIN-1's units (PEOPLE and INVENTORY, no outcome clauses). Test entities renamed as in ENT-1 (unseen names).
- **Aliases.** Each entity gets one alias, a single noun used as "the X". Train aliases and Test aliases are disjoint word lists (PEOPLE: occupations; INVENTORY: generic nouns such as "heirloom"); no alias word may occur anywhere else in any line (asserted).
- **Binding lines.** Before the events of a unit, one line per entity states the binding, e.g. "Mira is also known as the warden." Train uses six wordings; Test uses one held-out wording. Binding lines are read by the memory before the events and are not events.
- **Alias use.** In event lines every mention of an entity is replaced by its alias with probability 0.5 (separate RNG `unit.seed ^ 0xA11A5`; worlds and logs unchanged). The same in question texts.
- **Control stream:** the same units with no aliases and no binding lines.

## Addressing

- **Mention state:** mean hidden state over the mention word's tokens at layer L, the line encoded alone; centred by the mean over all Train mention states.
- **Code:** `kWTA(P · state)`, P a fixed random projection to 4,096 units, 64 active (the store's existing `IndexProjection`). Nothing in the code map is trained.
- **Layer and threshold are chosen on Train only:** L ∈ {0 (embeddings), 2, 6, 12, 22}, by the AUROC of code overlap separating same-word mention pairs from different-word pairs within a unit (control stream, 40 Train units). τ = the overlap threshold with the best balanced accuracy at that L. Both are fixed before any Test unit is read.
- **Finding a chain:** an address is the code of the first mention written under it. A mention goes to the existing address with the highest overlap if that is ≥ τ, else it opens a new address. A slot is (address, attribute).

## Synaptic binding

- **Matrix:** A, 4,096 × 4,096, starts at zero for each unit. A bind of codes a and b adds a·bᵀ + b·aᵀ.
- **Resolve:** a mention with code c first looks for an address by overlap. If none reaches τ, it reads r = kWTA(A·c) and looks again with r. If that also fails, it opens a new address under c.
- **Bind gate (learned):** for every ordered pair of distinct mentions in a line, an MLP (RW-3's, on [state of a, state of b, line-end state]) gives the probability that the two are the same entity. Trained on Train: positives are the two mentions of a binding line; negatives are all mention pairs of event lines. A bind is written when the probability is > 0.5. The gate runs on every line, events included.

## Arms

| arm | identity of a mention |
|---|---|
| ORACLE-ID | the true entity |
| WORD | the lower-cased word (ENT-1's key) |
| LATENT | code overlap only |
| **LATENT+BIND** | code overlap + the matrix, learned bind gate, seeds 0/1/2 |
| LATENT+BIND, true binds | the matrix written exactly at binding lines (separates gate errors from memory errors) |

No budget (m = ∞): addressing is the question. Questions and scoring as JOIN-1 (NOW and PAST, reader-free except that the asked entity is addressed by the code of its mention in the question text). The harness accepts either surface form when it looks for the other party of an AT-TIME question in a line.

## Rules

- **Validity:** ORACLE-ID is 100 / 100 on both streams. WORD on the control stream is 100 / 100.
- **Primary (alias stream, Test, combined = mean of NOW and PAST per unit, mean over gate seeds):** LATENT+BIND ≥ 80 and LATENT+BIND − WORD ≥ +20 with > 2 × s.e. → **SYNAPTIC ADDRESSING CARRIES ALIASES**. LATENT+BIND − WORD < +10 → **NO**. Otherwise INCONCLUSIVE.
- **Second (control stream):** LATENT ≥ 95 → SOFT ADDRESSING IS SAFE; < 85 → NOT SAFE.
- **Reported:** every arm on both streams, NOW and PAST, by domain; the chosen L and τ with the AUROC of each layer; the number of addresses opened per unit against the true number of entities; false merges and splits; bind gate precision and recall on Test (held-out wording, unseen names and aliases).

## Predictions

| combined | control | alias stream |
|---|---|---|
| ORACLE-ID | 100 | 100 |
| WORD | 100 | 40 |
| LATENT | 93 | 38 |
| LATENT+BIND, true binds | 93 | 87 |
| LATENT+BIND, learned gate | 93 | 82 |

- Primary: 82 against a bar of 80, +42 over WORD → **CARRIES ALIASES**, at about 55%. The likeliest failure is the code map, not the matrix: if the same word in different sentences does not give overlapping codes, everything built on it splits.
- Second: 93 → between the bars. A name at the start of a sentence and inside it are different tokens, so layer 0 should be worse than a middle layer; I expect L = 6 or 12.
- WORD on the alias stream: an entity's writes are split over two chains, so NOW is right about half the time and PAST less.
- The matrix itself should not be the limit: 8 to 12 binds of 64-of-4,096 codes barely interfere.
- The learned gate loses about 5 points to the held-out binding wording.

## What follows

- If it passes: the learned write gate of ENT-1 on top (mentions no longer given), then the budget and drop policy, then pronouns (bind from co-reference, not from a stated alias).
- If the code map fails: a trained key projection (HEBB-1's sparse key) in place of the fixed one.

## Amendments before the run (2026-11-13, from the code and its smoke; no Test number seen)

- **Layers** are block indices {0, 2, 6, 12, 21} (state after that block); "embeddings" is block 0's output.
- **Centring during layer selection** uses the mean over the 40 selection units' mention states at each layer (one pass per layer over 40 units, not over all of Train). After the layer is chosen, the centring vector is recomputed over all Train mention states and τ is re-derived with it on the same 40 units; that τ is used.
- `kWTA(A·c)` keeps only strictly positive entries (at most 64). Question lookups never open an address. Only the target entity's mention in a question is alias-substituted; the reference entity is named.
- Alias lists, the six Train binding wordings and the held-out Test wording ("Remember: {N} is identical to {A}.") are in `key1.rs`.
- **Train-side warning from the smoke (12 Train units):** the best layer separates same-word from different-word mention pairs with AUROC about 0.78 only, and the deep layers about 0.57 with codes overlapping almost completely. If the registered selection looks the same, the fixed code map is not a usable address and the second rule will read NOT SAFE. I run the registration unchanged; the trained key projection named under "What follows" is then the next test.

## Code

- `crates/modgrad-lm-memory-bench/src/bin/key1.rs`, `benchmarks/key1/primary_key1.py`.

## RESULT (2026-11-13, Test seed 0, 120 units; `benchmarks/key1/summary.txt`, `run/rows.jsonl`, `run/selection.json`): **NO**, and soft addressing with a fixed code is **NOT SAFE**

**Validity:** ORACLE-ID 100 / 100 on both streams; WORD on the control stream 100 / 100.

| combined (NOW / PAST) | control | alias stream |
|---|---|---|
| ORACLE-ID | 100 | 100 |
| WORD | 100 | 36.7 (48.3 / 25.2) |
| LATENT | 26.4 (33.2 / 19.6) | 15.9 |
| LATENT+BIND, learned gate (all three seeds identical) | 26.4 | 29.0 (35.9 / 22.0) |
| LATENT+BIND, true binds | 26.4 | 29.0 |

**Primary:** LATENT+BIND − WORD on the alias stream = **−7.8 points** (s.e. 1.7); 29.0 against a bar of 80. **Second:** LATENT on the control stream 26.4 against a bar of 95.

- **The fixed code is not an address.** Layer selection on Train: AUROC of code overlap for same word against different word 0.74 (block 0), 0.77 (block 2), 0.57 / 0.57 / 0.55 (blocks 6, 12, 21). At the chosen layer and threshold the same word is recognised 49% of the time and different words are told apart 93% of the time. Per unit that is 9.0 splits and 3.3 false merges for 8.6 entities. A random projection with kWTA keeps the sentence the word is in, not which word it is.
- **Everything built on the address worked.** The bind gate is perfect on Test (2,400 of 2,400 binds, no false bind, with unseen names, unseen aliases and an unseen binding wording; identical to true binds). The matrix adds +13 points on the alias stream (15.9 → 29.0; PEOPLE 19.5 → 40.9, above WORD's 35.3) in spite of the broken address under it.
- **WORD on the alias stream** is 36.7, as predicted (40): each entity is split in two chains.

**Predictions, recorded honestly:** LATENT on control predicted 93, got 26.4; LATENT+BIND on aliases predicted 82, got 29.0. I named this failure as the likeliest one and gave the pass 55%; the size of the failure I did not foresee. The Train-side warning recorded before the run (AUROC about 0.78) was the result. I expected a middle layer to be best; the earliest layers were.

**What follows: KEY-1b, a trained key.** Same stream, same matrix, same gate. The code becomes kWTA(W · state) with W trained on Train so that two mentions of one word have overlapping codes and two different words do not (contrastive, on Train words only; Test names and aliases stay unseen). The question is then whether a key trained on one set of names addresses names it has never seen.

## KEY-1b: a trained key (pre-registered 2026-11-13, before any code or run)

Everything as KEY-1 (streams, matrix, bind gate, arms, questions, rules, bars) except the code map.

- **Code:** kWTA(W · state), W a 4,096 × 960 matrix without bias, 64 active; state = the mention's centred block-2 state (KEY-1's chosen layer, not re-selected).
- **Training W uses no entity labels.** Every word occurrence in the Train control-stream event lines is a sample; two occurrences of the same lower-cased word in different lines are a positive pair, occurrences of different words are negatives. So the key is trained on the whole vocabulary of the stream (places, verbs, function words), not on the forty entity words; ENT-1 showed what a narrow word set does.
- **Loss:** in-batch InfoNCE on z = W·state normalised to unit length, temperature 0.1, symmetric; 64 words per batch, two occurrences each; Adam, lr 1e-3, 3,000 steps; W initialised N(0, 1/960); seeds 0/1/2.
- **Held-out words:** the Train vocabulary is split 80 / 20 by a hash of the word. W is trained on the 80%. τ is the overlap threshold with the best balanced accuracy on same-word against different-word pairs among the held-out 20% (within-unit pairs, first 40 Train units). Reported: that AUROC, and the fixed code's AUROC on the same pairs.
- **Arms:** KEY-1's, with LATENT, LATENT+BIND (learned gate, gate seed = key seed) and LATENT+BIND-TRUE under each key seed. WORD and ORACLE-ID as before.
- **Rules:** KEY-1's, unchanged. Primary: LATENT+BIND ≥ 80 on the alias stream and ≥ +20 over WORD with > 2 s.e. Second: LATENT ≥ 95 on the control stream (SAFE), < 85 NOT SAFE.

**Predictions:** held-out-word AUROC 0.99 (fixed code about 0.75). LATENT on control 95. LATENT+BIND on the alias stream 90, true binds the same. → **CARRIES ALIASES**, about 70%. The way it fails: Test names are split into several sub-word tokens whose mean state the key has not learned to tie together, so unseen names split even though held-out Train words do not.

Code: `crates/modgrad-lm-memory-bench/src/bin/key1b.rs`, `benchmarks/key1/primary_key1b.py`.

**KEY-1b amendments before the run (from the code and its smoke; no Test number seen):** the centring vector is the mean over all Train control-stream word states, used for every code; batch sampling uses its own RNG; τ-selection pairs include two occurrences of a held-out word in the same line; the bind gate is trained once per seed as in KEY-1 and paired with the key seed. Smoke on 12 Train units with 300 key steps: held-out-word AUROC 0.88 to 0.89 against the fixed code's 0.68. That is below my 0.99 prediction; the registered run has 16 times the units and 10 times the steps.

### KEY-1b RESULT (2026-11-13; `benchmarks/key1/summary_b.txt`, `run_b/`): **NO**, and still **NOT SAFE**

**Validity:** ORACLE-ID 100 / 100 on both streams, WORD on control 100 / 100.

| combined | control | alias stream |
|---|---|---|
| WORD | 100 | 36.7 |
| LATENT, trained key (seeds 29.7 / 29.0 / 27.2) | 28.6 | 15.3 |
| LATENT+BIND, trained key (seeds 17.6 / 19.5 / 27.1) | 28.6 | 21.4 |
| LATENT+BIND, fixed key (KEY-1) | 26.4 | 29.0 |

**Primary:** LATENT+BIND − WORD = −15.3 (s.e. 1.4). **Second:** LATENT on control 28.6.

- **The trained key is better at the pair task and no better as an address.** Held-out-word AUROC 0.90 to 0.91 against the fixed code's 0.67; at the threshold the same word is recognised 79% of the time and different words told apart 88%. But an address needs both near 100%: with 8.6 entities and about 50 mentions per unit, 12% confusions between different words merge chains (3.2 false merges per unit) and 21% misses split them (5.1 splits).
- **It trained on 135 words.** The stream's whole vocabulary is 164 words, so "which word is this, whatever the sentence" was learned from 135 examples of a word. Training loss went to 0.01 to 0.04; the held-out words did not follow. The narrow-training-set pattern again, and here the generator cannot supply the variety: a key of this kind has to be trained on ordinary text.
- With aliases the trained key is worse than the fixed one under the matrix (21.4 against 29.0): more false merges (4.2 per unit) once binding joins codes that already confuse words.

**Predictions, recorded honestly:** held-out AUROC predicted 0.99, got 0.90; LATENT control predicted 95, got 28.6; LATENT+BIND predicted 90, got 21.4; I gave the pass 70%. The smoke's 0.89 was the warning and I under-weighted it. The failure I named (sub-word names) is not the cause: held-out Train words fail the same way.

**What the two results say together**
- A sparse code read off a contextual hidden state is not an address for exact identity, fixed or trained at this scale. Exact identity is what the word (its token ids) already gives for free.
- The part of the synaptic idea that worked both times is the association: the bind gate was perfect on unseen names, aliases and wording, and the matrix resolved every bound pair.
- So the next arm is the one this registration lacks: **the address is a sparse code of the word itself** (a hash of its token ids, so identical words give identical codes and different words nearly orthogonal ones), **and aliases are joined in the matrix.** KEY-1c below.

## KEY-1c: lexical sparse address + synaptic binding (pre-registered 2026-11-13, before any code or run)

Everything as KEY-1 except the code map: code = the 64-of-4,096 sparse code of the mention's lower-cased word (`IndexProjection::code_active` over 64 hashed positions of the word's bytes; no hidden state in the address). Lookup by overlap ≥ 48. The bind gate (hidden states, as before), the matrix and the resolve step are unchanged.

- **Arms:** WORD (no binding), **LEX+BIND** (learned gate, seeds 0/1/2), LEX+BIND-TRUE, ORACLE-ID.
- **Rules:** KEY-1's primary, with LEX+BIND in place of LATENT+BIND: ≥ 80 on the alias stream and ≥ +20 over WORD with > 2 s.e. → **SYNAPTIC BINDING CARRIES ALIASES**. Control stream: LEX+BIND ≥ 95 (the gate must not bind things that are not aliases).
- **Predictions:** LEX+BIND 99 on the alias stream, 100 on control. This is close to a check that the parts already measured compose; the information in it is whether anything is lost in the composition (binding order, alias mentioned before the binding is read, crosstalk in the matrix with 8 to 12 pairs).

Code: `crates/modgrad-lm-memory-bench/src/bin/key1c.rs`, `benchmarks/key1/primary_key1c.py`.

**KEY-1c amendment before the run (no Test number seen):** the hash is `fmix64(fnv1a64(word ++ [i])) % 4096`, not plain FNV-1a. Plain FNV-1a's low 12 bits depend only on the low bits of its state, and the self-check found two different words ("ana", "ring") with identical codes. With the finalizer the largest overlap between different words' codes over 80 words is 6 of 64 (threshold 48). Hidden states are computed for binding and event lines only (questions are addressed lexically).

### KEY-1c RESULT (2026-11-13; `benchmarks/key1/summary_c.txt`, `run_c/`): **SYNAPTIC BINDING CARRIES ALIASES**

**Validity:** ORACLE-ID 100 / 100 on both streams; WORD on control 100 / 100; LEX equals WORD on every unit.

| combined | control | alias stream |
|---|---|---|
| WORD / LEX (no binding) | 100 | 36.7 |
| **LEX+BIND, learned gate** (all three seeds) | 100 | **100.0** |
| LEX+BIND, true binds | 100 | 100.0 |

**Primary:** LEX+BIND − WORD on the alias stream = **+63.3 points** (s.e. 0.9); 100.0 against a bar of 80. Control stream 100: the gate binds nothing that is not an alias. Addresses opened per unit equal the true number of entities (8.6), with no false merge and no split, with Test names, aliases and binding wording all unseen.

- Predicted 99 and 100; got 100 and 100. As the registration said, this is mostly a check that the measured parts compose, and nothing is lost in the composition: one 4,096 × 4,096 Hebbian matrix holds a unit's 8 to 12 bindings without crosstalk, and the order of binding and mention does not matter.
- **What is and is not shown.** Shown: stated aliases ("X is also known as the Y") are detected from hidden states on unseen wording and joined in a synaptic matrix, and the chains then behave as if the identity were given. Not shown: aliases that are never stated (pronouns, descriptions), which need the bind decision to come from context, and the mention spans and write events, which are still given by the log here.

**Where the KEY line stands:** the address is lexical and sparse; association is synaptic and learned-gated; a code read from a contextual hidden state is not an address (KEY-1, KEY-1b). Next: the gate deciding binds from co-reference (pronouns) rather than from a stated alias, and the join with ENT-1's learned write gate so mentions are no longer given.

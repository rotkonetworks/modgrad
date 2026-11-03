# JEPA-CMM, test JG-0: does a good-view objective make a CMM store facts instead of wording? (pre-registration)

Written 2026-11-02, **before any code or run**. Design only: it stops for review. It runs only after the CMM reproduction gate ([cmm-repro.md](cmm-repro.md)) passes recall. If that gate FAILs, JG-0 is re-registered on `Ctm<NoMemory>` (e = the sync vector); it is not run on an unreproduced CMM.

Source: Balestriero & LeCun, *Proving and Improving the Platonic Representation Hypothesis with JEPAs*, arXiv 2610.39302 v1 (29 Oct 2026).
- **Good views.** A JEPA whose positive pairs are two different observations of one world state learns a function of the state alone (their Prop. 3(i)).
- **Bad views.** Positives that are corruptions of one observation spend embedding directions on that observation's wording (Prop. 3(ii), Thm. 3).
- **Next-token prediction** has the form of a bad-view JEPA (Prop. 4).
- **Their text-only evidence** (Table 5): caption→caption R@1 on Flickr, good .606 / bad .381 / next-token .331 / TF-IDF .442. Their Table 1 control: next-token prediction on *pairs* of captions of one image barely moves (.042 → .043), so seeing paraphrases is not what helps. The objective is.

## 0. Why this test, and what it does not claim

- **Our measured gap.** S1 (ctm-lm.md §15): 98.4% of written facts are kept, but only 15–18% answer a question about them (chance 10). The memory stores the sentence it was written with.
- **Prior attempts.** Night-0 (§11) trained memory by latent-state prediction, not tokens: +14.4 points on never-trained paraphrase questions, below its bar. E19 (bin/e18_dream, read trained with the bank) passed that bar: cue +34.4, paraphrase +26.7, drift +0.015. Both use one statement per fact as the teacher's context, i.e. one view. JG-0 asks whether many views of a world do better than that, inside the CMM.
- **What is new here:** positives from *different renderings of one world*, the paper's anti-collapse (SIGReg) and excerpt cropping, inside our CMM.
- **Not claimed: the paper's "42×".** That is sample efficiency on cross-modal alignment (WIT mutual 10-NN with DINOv2). Nothing in the paper measures recall. No efficiency claim is registered here.
- **The theory does not cover this setup exactly.** It assumes injective renderings, population optima, an identity predictor and second-order anti-collapse. A pass or fail here tests the mechanism, not the theorem.
- **Paraphrases are weak good views in their own data.** Text-only paraphrases of an alt-text keep its nuisance: .060 vs .055 bad, WIT, their Table 7. Our renderings are therefore generated so that wording is independent of the world by construction (§2). That is the setting their Prop. 3 describes.

**Reproduce-first.** We do not rerun their Flickr experiment: their code, GPU, 200 epochs, image data. Instead JG-0 carries their two controls inside our model:
- bad views on the same texts;
- next-token prediction on one rendering and on pairs of renderings.

If our CMM does not show good > bad ≈ next-token, the idea does not transfer to it, whatever the paper found.

## 1. Two risks built into the design

1. **Gist, not exact values.** A representation trained for agreement may keep "Kalin has a cat" and lose "Mochi". The primary metric is therefore **exact-value answers** (§4), not retrieval or alignment.
2. **The views decide what memory keeps.** Whatever differs between two positives is discarded. Identity, day and place are part of the world state, so they are **identical in every view of a world** and rendered in every rendering. Only wording, order, framing and filler vary.

## 2. Worlds and renderings (bench crate; nothing task-specific in the SDK)

**World state z.** Two synthetic people, each with:
- a name (`synthetic_name`, disjoint train and held-out pools);
- the day (of 6) and place (of 4) they were met;
- 3 facts drawn from S1's 5 relations (cat, job, city, car, instrument; 10 values each, distinct first tokens);
- **how the meeting felt:** one of pleased, worried, annoyed, relieved (added 2026-11-03, before any run; §2.1).

**Both people get the same 3 relations, with different values, different days, different places and different feelings.** Every asked attribute then has exactly two candidates in the text, one per person, so a bag of words is at 50% and **binding is required**. If the relations could differ, an attribute held by only one person would be answerable lexically.

NTP-2 (§3) is a real memory competitor, not a straw man: in the second rendering every value is predictable only from what the first one stored.

**Rendering g(z, ν).** Every rendering states every field of z exactly once. The nuisance ν is sampled independently of z:
- template per fact: **6 per relation**, 4 used for training views, 2 held out;
- stamp template: 4, 3 + 1 held out;
- narrator frame: 4, 3 + 1 held out ("Notes:", "My friend told me that", diary, plain);
- order of people and of facts;
- 0–2 filler sentences from `TRAIN_FILLER`.

Every template is checked by a unit test: it renders each field once and contains no other field's value.

**Questions** ask one (person, attribute). Attributes are the 3 relations, the day, the place and the feeling. There are 4 question templates per attribute: 2 train, 2 held out. A question never contains the answer.

### 2.1 Feelings (amendment, 2026-11-03, before any run)

**Why:** a memory that stores states rather than words might keep what the words only imply: how something felt. A good-view JEPA keeps whatever is shared across views and drops whatever differs. So a feeling survives only if it is part of the world state z, the same in every view and phrased differently. This field makes that so, and asks whether good views keep it better than next-token training, which tends to learn how a feeling is phrased.

**Rendering:**
- The feeling is never named by its label or the label's stem.
- It is shown through **8 descriptions per feeling: 6 train, 2 held out.** For example, pleased: "was beaming the whole time" or "said it had made their day"; worried: "kept checking the time and barely touched the coffee".
- Each rendering attaches one description to that person's meeting sentence.
- Unit tests:
  - no rendering contains any of the four labels or their stems;
  - every description is used for exactly one feeling;
  - held-out descriptions share no content word (len ≥ 4) with that feeling's training descriptions.

**Question:** "How did {P} feel when you met?" (2 train and 2 held-out templates), 4-way over the labels. The readout head of §4 answers with a label, so labels appear only as answer classes, never in the text the writer reads.

**Splits.**
- Training worlds: drawn fresh each step from the train name pool, training templates only.
- Test: 1,000 fixed held-out worlds, held-out names, rendered **only with held-out templates, stamps and frames**.
- Dev: 500 more such worlds, for anything chosen during training (no test-set selection).

## 3. Model and arms

**Writer.** `Ctm<CmmMemory>` with `CoreOptions::cmm_paper()` and the cmm-repro recall memory sizes (M_S 10, M_L 32, J 1, 4 heads, Plain residual), at ≈ 0.5M parameters.
- One token per input step, one tick per step, as in cmm-repro.
- Input: the frozen SmolLM2-360M **input embedding** of each token (960-d lookup, no LM forward), through the core's input projection.
- The LTM resets to B⁰ per rendering, as in the paper.

**Memory embedding e.** The mean of the 32 LTM rows after the last input step. It has no parameters, so it is identical for every arm, including the arms whose loss never touches it.

| Arm | Objective (all: AdamW lr 5e-4, wd 0.05, global-norm clip 1.0, same steps and batch of worlds) |
|---|---|
| **GV** good views | Per world: 2 global views and 6 local views (excerpts, §3.1). **Each view comes from its own rendering of the same world.** 15% of kept tokens are replaced by a **zero** vector. LeJEPA loss on a projector of e (MLP d→512→512): every view's embedding to the mean of the 2 globals, plus λ·SIGReg with λ = 0.02 and 1,024 slices. This follows the paper's recipe (their §3, App. B) with a smaller projector: theirs is 384→512→2048→2048→512. |
| **BV** bad views | Identical, but all 8 excerpts are cut from **one** rendering. |
| **NTP** | The same CMM predicts the next token from its sync output via a linear head over the generator's closed vocabulary (≈ 600 tokens). One rendering per world per step. |
| **NTP-2** | NTP on two renderings of the same world, concatenated with a separator. The paper's caption-pairs control: renderings of one world, next-token objective. It reads 2 renderings per world per step against GV's 8. Renderings and tokens per step are reported for every arm. |
| SUP (reference) | Writer and readout head trained end to end on the question loss of §4. The task's practical ceiling. |
| BAG (reference) | No writer: the readout head attends directly over the context-free token embeddings of the rendering. Lexical floor: it sees every value but cannot bind it. |

Collapse watch: the effective rank of e on dev is logged every 500 steps.

### 3.1 Excerpts: cut only the wording, keep the content

The paper's crops are arbitrary token spans (50–100% global, 15–50% local). Here that would attack the primary metric. With two people per world, a 50% span can drop a whole person, and the invariance term would pull embeddings of different exact content toward one target. That is risk 1 built into the objective. So:
- **Global views** keep every field of z. The cut removes only wording: the narrator frame and the filler sentences, each dropped with probability 0.5. Order and templates already differ between renderings.
- **Local views** are 1–3 whole consecutive sentences from a rendering, always including at least one name. A fragment of a world is pulled toward that world's memory, which is what a cue should do; it is never cut mid-fact.
- The paper's own 2 + 2-view variant with gradient clipping (.262, their Table 8) shows the view count can change without leaving the recipe. We keep 2 + 6.
- This is a departure from the paper's trimming, which it found to be the main lever (−25% without it). Arbitrary token spans are **not** run under this registration.

## 4. Metrics

**M1, primary: exact answers from a frozen memory.**
- After each arm finishes, its writer is **frozen**.
- One readout head, the same architecture and budget for every arm, is trained on training worlds (training templates and questions), then tested on held-out worlds, templates and questions.
- The head is a query from the question's frozen token embeddings (mean, then MLP) cross-attending over the 32 LTM rows, then a softmax over the attribute's values (10, 6 or 4).
- Fixed head budget: 3,000 steps, AdamW lr 1e-3.
- **M1 = mean over the six attributes of accuracy** (3 relations, day, place, feeling), also reported chance-corrected, (acc − chance)/(1 − chance). The primary contrast uses the chance-corrected mean.

This mirrors the paper's captioner: a frozen encoder, and only a small reader fitted on top.

**Loss target vs readout target.** The JEPA loss acts on e, the mean of the rows, through the projector. M1's head reads the 32 rows individually. This is deliberate: the paper puts the loss on the projector and evaluates the backbone. To tell "the rows carry it but the mean does not" from "neither carries it", **M1-e** (secondary) is the same test with a head that reads only e: an MLP on [e; question query].

**M2, secondary: near-twin retrieval, fit-free.**
- Each test world gets 3 siblings that differ in exactly one field: a value, the day or the place of one person.
- R@1 of a held-out rendering's e against another held-out rendering of the same world, among the 4.
- References: TF-IDF and BAG mean-embedding.

**M3, secondary: the paper's scene-explained fraction ρ** (their Thm. 3, App. C), computed from 5 held-out renderings per test world, k = 32.

## 5. Verdict (3 seeds, paired: the same worlds, data order and head seed per seed across arms)

Let Δ = M1(GV) − max(M1(BV), M1(NTP), M1(NTP-2)), on the chance-corrected mean, per seed.

- **YES:** mean Δ ≥ 10 points, Δ > 0 in all 3 seeds, and M1(GV) ≥ M1(BAG) + 10.
- **NO:** mean Δ ≤ 2.
- **INCONCLUSIVE:** otherwise.
- **VOID** if any of these holds:
  1. SUP fails to beat BAG by 20 points (task or reader broken);
  2. a JEPA arm's (GV or BV) final e has effective rank < 10% of d (collapse; the paper's own failure mode). NTP's e is not trained toward full rank, so the rule does not apply to it;
  3. a template unit test fails after the run.

M2 and M3 are reported and do not decide the verdict.

**Predictions, written now:**

| | BAG | NTP | NTP-2 | BV | GV | SUP |
|---|---|---|---|---|---|---|
| M1 accuracy, raw mean | ≈ 50 | ≈ 55 | ≈ 65 | ≈ 52 | ≈ 70 | ≈ 95 |

- The deciding contrast is **GV vs NTP-2**. NTP-2 has a real reason to store values (they recur in its second rendering), so I expect it well above NTP, and the margin of GV over it is the least certain number here.
- I expect GV > BV on M2 and M3 with more confidence than on M1.
- The most likely failure: GV keeps identity and stamp well but exact values poorly (risk 1). It would show as GV winning on day and place and losing on relation values. M1 is reported per attribute for this reason.
- **Feelings (secondary, reported, not deciding):** I predict GV − NTP-2 is **larger on the feeling than on the relation values**. A feeling is expressed in varied words and never in one fixed token, which is the case good views are built for. Predicted feeling accuracy: BAG ≈ 50, NTP ≈ 55, NTP-2 ≈ 60, BV ≈ 52, GV ≈ 72, SUP ≈ 95.

## 6. What must be built (each piece gradchecked)

- **SDK (`modgrad-training` or `modgrad-ctm`, task-neutral):**
  - SIGReg (Epps–Pulley statistic on random 1-D projections against N(0,1)) with backward;
  - the LeJEPA invariance term;
  - the projector;
  - a `Views` trait: given a world id, sample k observations.
- **Bench (`modgrad-lm-memory-bench`, binary `jg0_views`):** the world and rendering generator with its template tests, the arms, the readout head, the metrics, and `--ckpt` resume as in cmm_repro.
- **Compute:** CPU (`MODGRAD_BACKEND=cpu`), on pct 977 under the watchdog.
  - A speed probe (s/step only) runs first. The step count is fixed from it **before any training run** and written into this file, dated: the same for all arms, each arm ≤ 8 h. That entry is the only edit permitted after this registration and before RESULT.
  - Tokens read per step differ by arm and are reported. The paper matched samples too, not tokens.

## 7. If YES / if NO

- **YES → JG-1.** Put the GV writer behind CTM-LM-0's frozen read and test questions about facts written in other wording, against an NTP-trained CMM, RMT and the wrong-document control. Natural-text good views (several translations of one book, chapter/summary pairs) come only after JG-1, and need a go for the data download.
- **NO →** written up as is. The good-view mechanism did not transfer to a CMM writer at this scale. No re-run with changed knobs under this registration.

## Amendments after the build (2026-11-03, before any training run; only the speed probe and 3-step smoke runs have executed)

1. **Invariance term reduction: per dimension.** The registration says "mean squared distance", and the build read it literally as summed over the 512 projector dimensions. In the real-embedding smoke run that made λ·SIGReg ≈ 0.3% of the loss (invariance 93.6 vs 0.28), and the effective rank fell to 4.5 of 96 within 3 steps. LeJEPA's code averages over dimensions, which is what λ = 0.02 was set for. JG-0 uses `InvReduce::PerDim` (invariance ≈ 0.18 vs λ·SIGReg ≈ 0.28 in the same smoke run). This corrects my wording to the source recipe. It is not a tuned choice.
2. **Core order:** JG-0 runs **first on the plain CTM** (`--core ctm`: `Ctm<NoMemory>`, `ctm_paper()` options, e = the sync vector after the last step, read as 32 rows).
   - The CTM verified itself on the CMM gate's recall task: 99.85% bit accuracy or better on all 3 seeds, above the paper's CTM.
   - This replaces "only after the CMM gate". The CMM-core run follows **only if the gate passes**, under the same rules.
   - CTM width: d = 96 (sync splits into 32 rows), **414K parameters** vs the CMM core's 476K. Every contrast is between arms on one core, so the gap biases no verdict. It is reported.
3. **Steps** (the one post-registration entry §6 allows), fixed from the speed probe (`--probe 3 --threads 16`, release build, a loaded machine): the GV arm took 1.25 s/step on the CTM core and 6.95 s/step on the CMM core.
   - **CTM core: 15,000 writer steps for every arm** (GV ≈ 5.2 h, within §6's 8 h).
   - **CMM core: 4,000 writer steps.**
   - Heads: 3,000 steps as registered.
4. **Spec readings taken by the build, accepted as implemented:**
   - The day-naming filler sentence is dropped, so each field is stated once.
   - Held-out frame: diary.
   - Facts refer to their person by pronoun after the stamp names them.
   - Masking: exactly round(15%) of tokens.
   - No stop-gradient on the global mean (LeJEPA).
   - Batch: 32 worlds.
   - **M3 ρ is our own definition:** between-world over total variance in the top 32 principal directions. The paper's App. C exact form was not available offline. It is secondary.

## RESULT (2026-11-04): VOID, on seed 0, by both registered VOID rules; seeds 1–2 stopped

CTM core, 15,000 writer steps, seed 0, all six arms finished. M1 = the mean over the six attributes (raw accuracy; chance ≈ 16%):

| arm | M1 raw | M1 chance-corrected | M1-e raw | effective rank of e |
|---|---|---|---|---|
| BAG (lexical floor) | 33.3 | 0.204 | 41.4 | — |
| SUP (end-to-end, the ceiling) | 20.8 (e2e head 22.6) | 0.053 (e2e 0.081) | 35.9 | 13.0 / 96 |
| NTP | 16.9 | 0.011 | — | — |
| NTP-2 | 19.5 | 0.040 | — | — |
| BV | 16.1 | 0.000 | — | — |
| GV | 17.8 | 0.022 | 21.4 | **2.8 / 96 (3%)** |

**VOID rule 1:** SUP must beat BAG by 20 points. It is *below* BAG: a 414K CTM writer trained directly on the questions does not learn the two-person binding task in 15k steps. The task, at this size and budget, is not learnable by the writer at all, so no comparison between objectives means anything.

**VOID rule 2:** a JEPA arm's final effective rank must be ≥ 10% of d. GV collapsed to 3%, even with the per-dimension invariance amendment.

The feeling attribute is at chance in every arm (raw 25–27%, 4-way).

**Stopping early (a deviation, disclosed).** The registration fixes 3 seeds. Seed 0 meets both VOID conditions by wide margins: SUP 12 points *under* BAG where +20 over was required; GV rank 3% against 10%. Seeds 1–2 (≈ 20 CPU-hours) were stopped, because a void test stays uninformative with more seeds. Seed 1's finished arms (`ctm_*_s1`) and seed 2's BAG are kept but not reported.

**What it means.**
- This test cannot say whether good views help memory. The failure is upstream: the writer cannot learn the task.
- A successor would need: a writer or budget that SUP shows can learn the task (SUP ≥ BAG + 20 in a pilot, before any objective comparison); collapse checked in a short pilot; and possibly a simpler world (one person) before binding.
- The good-view question moves to E21, which tests it inside the night recipe that works (E19), rather than from scratch.

My predictions (SUP ≈ 95, GV ≈ 70) were badly wrong, about the feasibility of the task, not about the objectives.


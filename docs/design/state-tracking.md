# Carried state outside chess: inventory, files, people (pre-registration)

Written 2026-11-03, **before any code or run**. Design only.

This is the non-chess twin of [blindfold-chess.md](blindfold-chess.md): **the same chunked, cross-context format, the same conditions, the same age bins.** Two uses:
1. **CR-1's primary transfer measure** ([chess-rl.md](chess-rl.md) §5). If chess RL makes a model better at tracking state, it should show here, on worlds that are not chess.
2. **A memory benchmark in its own right.** Its third domain is the who/where-now problem E8 failed on (Current 40–48%, ctm-lm.md §12), at scale and with exact answers.

## 1. Domains (each a seeded simulator with exact state)

| Domain | State | Events (one line of text each) | Questions |
|---|---|---|---|
| **INVENTORY** | 12 items in 6 containers ("the red box", "the shelf", …) | "Ana moves the lamp from the shelf to the red box." / "Ben puts the key in the drawer." / "The cup is thrown away." | Where is the lamp? (7-way: 6 containers or gone) / Is the key in the drawer? (yes/no, balanced) / How many items are in the red box? (0–5+) |
| **FILES** | a directory tree, 3 levels, ≤ 20 files | Shell commands as text: `mv a/notes.txt b/`, `rm b/old.log`, `cp a/x.md c/x.md`, `mkdir c/d` | Does `b/notes.txt` exist? (yes/no) / Which folder holds `x.md`? (n-way over folders; copies make this "all folders holding it", scored exact-set) / What does `ls c` show? (4-way over listings: the true one and 3 that each differ by one file added, removed or swapped, so log-prob scoring applies; amended before any code) |
| **PEOPLE** | 8 people, each with a place (6 places), a role, and a companion | "Mira left the office and went to the café." / "Kalin is now Mira's manager." / "Tomas joined Ana at the gym." | Where is Mira now? (6-way) / Who manages Mira? (8-way) / Where was Mira before the café? (6-way: the previous value, E8's Previous) |

**Rendering:**
- Every domain has 4 surface templates per event type: 3 train, 1 held out.
- Narration can be first person, third person or a log. The held-out template is used only in test chunks.
- Only the chunked format matters for this registration. The template split exists for later trained systems.

**Episodes:**
- 40, 60 or 80 events, in chunks of 10 events, read in fresh contexts.
- 200 episodes per domain, fixed by seed.
- Questions at the end: 20 per episode, stratified by **age**, meaning the number of chunks since the asked-about entity last changed: bins 0, 1, 2, 3+, plus **untouched** (never changed; answerable from the opening description, which is given as chunk 0).

**Lures, built in:**
- In INVENTORY and PEOPLE, every asked entity has changed at least twice in ≥ 50% of items, so a stale value is always available as a wrong answer.
- "Previous" questions in PEOPLE ask for exactly that stale value.

## 2. Conditions and systems

Identical to blindfold-chess §2–§3:
- **Conditions:** MEMORY, LAST-CHUNK, NONE, FULL, ORACLE-STATE (the true state as a compact list, in the role of FEN), WRONG-EPISODE.
- **Systems:** NOTES (96-token budget, greedy) and NOTES-ORACLE (the true state as the note).
- **Readers:** SmolLM2-360M and SmolLM3-3B, frozen. Log-prob scoring, raw scores decide.

## 3. Metrics and rules (as blindfold-chess, per domain)

- **Primary per system:** Δ_mem = MEMORY − LAST-CHUNK at age ≥ 1. Specificity: MEMORY − WRONG-EPISODE.
- **Stale-value rate:** among wrong answers on entities that changed ≥ 2 times, the share that name a **previous** value. This is E8's supersession failure, measured directly.
- **Reader validity:** ORACLE-STATE − NONE ≥ 20 points at age ≥ 1, and NOTES-ORACLE − NONE ≥ 15. A reader that fails makes no memory claim.
- **NOTES:** YES / NO / INCONCLUSIVE at 10 / 2 points, as in blindfold-chess §5.

## 4. Predictions (written now)

- **Both readers are valid on INVENTORY and PEOPLE.** These are plain language, much easier to read than FEN. On FILES, 360M is valid only for the yes/no questions.
- **3B NOTES:** Δ_mem ≈ +12 on INVENTORY and PEOPLE (YES), ≈ +5 on FILES.
  - Frozen models summarise people and objects far better than chess boards.
  - That would make the chess-to-language gap itself a finding: the writing debt is domain-specific.
- **Stale-value rate under NOTES ≈ 40%** of wrong answers: notes keep old values next to new ones, as E8 saw.
- **360M NOTES:** NO on all three.

## 5. Build

- Bench crate: `src/state_track.rs` (the three simulators, renderers, question generation with exact truth) and `bin/state_track`, sharing the condition, NOTES and scoring code with `bin/bf_chess`. That code is factored into a common module when the second user arrives, not before.
- **Unit tests:**
  - truth replayed from events;
  - age bins checked;
  - no answer in its own context under NONE or MEMORY;
  - the lure share holds;
  - held-out templates never appear in train chunks.
- **Compute:** as blindfold-chess. Nothing runs while the user is on the machine.

## Open before any registered run (found by the runner build and 3-episode smoke, 2026-11-03)

1. **Calibration was biased (resolved in code, 2026-11-03, before any run).** Questions now list every candidate, sorted (`carried::options_prompt`), in the scored context and the calibration base alike. The issue as found: "Calibrated" = Σ log p(answer | context) − Σ log p(answer | opening only). It favours candidates absent from the opening. 85 of 89 wrong `folder` answers named a later-created subdirectory, and `folder` scored 9% even under ORACLE-STATE. A candidate-symmetric base is needed, e.g. listing the options in the question, or calibrating against a content-free prompt holding every candidate equally. **To be decided and re-registered before a run.**
2. **The validity rule needs restating.** Under the calibrated score, NONE is identically 0. The build applies the rule on raw sums; the spec must say so, or define NONE as chance.
3. **The simulators under-fill some age bins:** bin 0 holds 40–55% of items; INVENTORY has only 22 untouched items in 4000; `count` and `ls` are almost all bin 0; the PEOPLE `manager` lure share is 35%. Re-balance the simulators or relax the ≥ 400-per-bin target per question kind.
4. **NOTES-ORACLE can exceed the 96-token budget at 80 events.** Truncate it, or state the exception.
5. **Smoke (3 episodes per domain, 40 events, SmolLM2-360M, CPU; not evidence at n = 3):**
   - the 360M is INVALID as a reader in all three domains;
   - its notes copy the opening and never reach the events;
   - NOTES Δ_mem is −20.8 / 0.0 / −3.8 (INVENTORY / FILES / PEOPLE);
   - stale-value rate under MEMORY NOTES is 45% (INVENTORY) and 83% (PEOPLE).
   - Full 360M CPU run ≈ 72 h, a lower bound. The 3B needs the GPU.

## Amendments resolving items 2–4 (2026-11-04, before any registered run; only the 3-episode smoke has executed)

1. **Validity (item 2):** reader validity (§3) is judged on the **raw summed** log-prob. Under the calibrated score NONE is identically 0, so the calibrated score is used for every other metric but not for validity. This is what the build does.
2. **Bin fill (item 3):**
   - Each entity now has an activity window: the last chunk in which it may change, drawn uniformly from 0..=n_chunks. 0 means it never changes, so it is untouched. In each episode, 3 items or files and 2 people per attribute stay active to the end.
   - Events pick only among active entities; when none are active, the event slot is skipped, as PEOPLE already did for no-op events.
   - Measured at the registered scale (200 episodes per domain; 40, 60 and 80 events; seed 0; split Test), every bin reaches ≥ 400 **per domain**:

     | domain | untouched | 0 | 1 | 2 | 3+ | changed ≥ 2 |
     |---|---|---|---|---|---|---|
     | INVENTORY | 779 | 1290 | 466 | 428 | 1037 | 70.5% |
     | FILES | 840 | 1004 | 488 | 547 | 1121 | 66.5% |
     | PEOPLE | 882 | 1128 | 560 | 444 | 986 | 65.8% |

     Before the change: untouched 22 / 112 / 483, and bin 2 had 334 / 357 / 459.
   - **The ≥ 400-per-bin target is per domain, not per question kind.** `count` and `ls` ask about containers and folders, which every move touches, so they sit almost entirely in bin 0 by construction. Their per-bin rows are reported and decide nothing.
   - The lure rule (§1) holds per domain. PEOPLE's `manager` kind has 35% lures (manager changes are 20% of events) and is reported as such.
3. **NOTES-ORACLE length (item 4):** the true-state note lists every entity, so its length does not grow with the event count. Measured over the 600 episodes it is at most 90 tokens on SmolLM2-360M and 89 on SmolLM3-3B, within the 96 budget. No truncation is needed; the run asserts it (the note's token count is logged per unit).

Item 1 was resolved earlier. Items 1–4 are closed; a registered run needs the 3B on the GPU.

**New open item 5 (2026-11-04, a 1-episode 3B probe on the GPU build, stopped early when dota2 started; nothing was scored):**
- SmolLM3-3B given the plain NOTES prompt writes **no notes about the events**. It produced "The state should be written in a way that is easy to understand…", repeated until the 96-token budget ran out.
- It is a chat model, so the NOTES prompt has to go through its chat template (rendered byte-identically, as in queen-q0.md) before the 3B is a fair note-writer. That is a prompt change, so it must be re-registered before the run.
- **Speed:** writing took 143 s for 4 chunks (about 36 s per 96-token note). The 600-episode registration (60 events on average) is about 36 h of writing alone. Either a faster greedy decode (KV-cached on the GPU) comes first, or the registration shrinks. To be decided with the user.

**Item 5, prompt part resolved in code (2026-11-09, before any run of the 3B):**
- For a chat reader (SmolLM3), the NOTES prompt is one user turn of its own chat template, via `carried::for_reader`, which uses `modgrad_chess::queen::render_chat_prompt` (byte-identical to HF's template, queen-q0.md). Thinking is off and the generation prompt is open.
- The trailing base-model cue "Notes:" is dropped, because the assistant turn is the note. It ends at `<|im_end|>`, which is SmolLM3's EOS (id 128012).
- SmolLM2 prompts are unchanged.
- **Question scoring stays raw** (the options prompt, log-prob scoring), as registered, for both readers.
- **Still open:** the note-writing speed. Decide before the registered 3B run.
- **1-episode probe with the chat template** (PEOPLE, 40 events, CPU bf16, 8 threads, 2026-11-09; n = 1, not evidence):
  - The 3B now writes notes about the events: "Here's the current state of the people and their managers: - Joon is at the gym, and his manager is Ana. - Ifeoma is at the station, and her manager is…".
  - The friendly preamble and full sentences use the 96-token budget before all 8 people are covered. The instruction may need "one line per entity, no preamble"; that is a prompt change to register.
  - **Speed on CPU:** about 72 s per note (290 s for 4), against about 36 s per note on the GPU build. Reading takes 65–85 s per condition per episode.
  - At the registered 600 episodes this is on the order of 100 h on the GPU.
  - **Decision for the user:** shrink the registration (e.g. 60 episodes per domain), or first make greedy decoding fast (batched prefill plus GPU KV decode; radiance study items 6 and 8).

## RESULT

(empty: not run)

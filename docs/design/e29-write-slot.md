# E29: per-entity state written at write time (draft, 2026-11-09; not yet pre-registered)

**Why.** E27 and E28 read an append-only store by similarity or recency. The best rule finds the event that last changed the asked key 42% of the time (E28, K7-RECENCY-2, Test). The E28 miss diagnostic shows why:
- the misses are later events about a neighbour or a role ("Mira is now Ravi's manager" retrieved for "Where is Ravi?");
- or earlier events about the same item.

Choosing *what is current* at read time is the failing step. E29 moves it to write time: each event overwrites the slot of every entity it changes, and a question reads the asked entity's slot.

**What E29 measures (reader-free, like E27/E28).**
- The simulator's `Log` already records, for each event, the entities it changes. That is the ground truth.
  - An INVENTORY move changes the item and both containers.
  - A PEOPLE manager change changes the managed person's `manager`, not the new manager's.
- **Per-event assignment:** did the writer route the event to the slots of exactly the entities it changes? Reported as set precision, recall and F1, pooled over events.
- **Per-question exact:** after the whole episode is written, does the asked key's slot hold `last_event`? This is E27/E28's exact measure, so 42% is the number to beat.
- No reader LM is used. The 360M is invalid for state questions (E26; ORACLE-SLOT +13.8 raw against a bar of 20).

## Arms

1. **ORACLE-WRITE.** Slots are written from `Log` itself. This is the ceiling: exact is 100% by construction, so the arm checks the harness, not a method.
2. **SIM-SLOT (control).** Write time uses the same similarity as E28.
   - The event goes to the existing slot whose stored event is most K7-similar, if that similarity is ≥ τ; otherwise it opens a new slot.
   - Read: the question goes to its most K7-similar slot.
   - τ is selected on Train.
   - **Prediction:** about E28's 42%. The neighbour and role confusions of the key move from read time to write time and remain.
   - The arm exists to show that write time alone, with the same key, does not fix it.
3. **CTM-WRITER (test).** A small CTM reads the frozen LM's token states for an event, together with the current slot keys, and outputs, per slot, whether this event writes it (plus a "new slot" option).
   - It is trained on Train episodes toward the `Log` assignment, i.e. toward ORACLE-STATE. It is task-neutral: the SDK sees token states and slots, never names or templates.
   - Test uses held-out templates (Split::Test). The entity names are shared across splits, so the test is the *role* structure: who changed, not who was mentioned.
   - This is the writer the memory organism needs ([[feedback_keep_the_goal]]). E29 tells it what it must learn.

## Rules to fix at pre-registration (open now)

- **CTM-WRITER architecture and training budget.** The slot count is fixed per episode at the number of entities, or learned with a "new slot" option. Pick the simpler one first.
- **Primary.** CTM-WRITER exact − SIM-SLOT exact, per episode, on Test. The bar is to be set before the run (E28's was +20).
- **Validity.** If ORACLE-WRITE is below 100%, the harness is wrong and the run is void.

## Order

E29 runs after D2 (chess) finishes, and only after the CTM-WRITER design has been reviewed against a working recipe ([[feedback_reproduce_first]]).

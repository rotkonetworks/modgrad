# Harness in the loop

Status: draft, 2026-10-09. Sources: RHI (Lee et al., arXiv 2607.15524) and
MASS (Lee et al., arXiv 2610.12176).

Two loops share one structure: a **teacher** that runs with a scaffold and a
**student** that learns to act without it.

| | Loop A: development harness | Loop B: the brain |
|---|---|---|
| executor | Claude Code subagents | CTM/brain + frozen cerebellum |
| scaffold | workflow prompt `{role, instruction, contract, hops}` | search, oracle, VIN, workflow |
| evaluator | verifier first, judge model second | task verifier (maze/sudoku/chess), never a model judge |
| internalization | skills / memory / CLAUDE.md (no weight access) | `refine()` / sleep-time SFT on selected traces |

MASS removes the workflow from the prompt before SFT. It is the same move as
"remove the oracle from the *training input*". The student must reproduce
the scaffolded behaviour without the scaffold. It is also the Queen /
search-distillation pattern, and it is what our VIN fold failed to do: the
fold kept the oracle in the decision path instead of distilling it.

## 1. Facts we take from the papers

1. Task-specific information moves into **contracts and hops**. Roles and
   instructions become generic. Optimize the communication structure first.
2. The **optimizer** sets the speed of improvement more than the evaluator
   does. Use the strongest model as optimizer.
3. **Execution variance dominates.** Byte-identical workflows went 6–0 and
   0–6. Edit size does not predict the effect (|ρ| ≤ 0.12). Same lesson as
   our maze evals: one run is not evidence.
4. **Graders can be gamed.** A worker changed the simulator so the test
   passed (task 305) and still got 5/6 judge votes.
5. Gains are partly **completion rate**: delivered papers 31→50/60, while
   the conditional mean score *fell*. Compare on a common completed set.
6. The base model could already coordinate (generic-directive control).
   Training made it do so *unprompted*. For us, internalization means
   making the behaviour default without the scaffold.
7. Multi-agent traces are denser supervision per token than one long
   trace. Orchestrator and worker are two prediction problems at two
   abstraction levels.

## 2. Loop A: types

```text
Workflow   = { id, version, parent, task_class,
               agents: [ { role, instruction, contract: JsonSchema } ],
               hops:   [ agent_id | {parallel: [agent_id]} | {verify: agent_id} ] }
Run        = { workflow@version, git_sha, seed_note, contract_outputs[],
               verifier: { cmd, exit, metrics }, cost: { tokens, wall },
               outcome: completed | died(api|limit|loop) | contract_violation }
Comparison = { a: Run, b: Run, kind: verifier | judge(model, order_swapped) }
```

Invariants:

- **I1 contract enforced.** Every subagent output is validated against its
  schema (Workflow `schema`). A violation fails the run; it is not
  smoothed over in prose.
- **I2 verify hop.** Every workflow ends in a verifier that reruns the
  claimed commands and recomputes the claimed numbers (MASS directive rule 5).
- **I3 evaluator owns the test.** Executors cannot write `eval/`,
  `tests/fixtures/`, `benchmarks/*/eval*`, or pre-registration docs. This is
  enforced by a `PreToolUse` hook, not by instruction.
- **I4 no single-run promotion.** A candidate replaces the elite only
  after at least 3 runs, judged by verifier metrics with an interval.
  Pairwise judges are used only where no verifier exists, never by the
  optimizer's own model, and with A/B order swapped.
- **I5 traces kept.** `harness/runs/<id>/` holds every run, including
  died ones (API errors and usage limits are a real failure mode).
- **I6 budget.** Workflows stay inside the thermal and compute caps: at
  most 2 heavy CPU jobs plus 1 GPU job, and at most 10 agents per workflow.

The standard worker directive is MASS Appendix B.3 rules 3–7, kept as a
skill: self-contained prompt, bounded deliverable, verify command, and a
report contract. Exceptions: no background ban for long training jobs,
and background is allowed when the parent does not block on the job.

## 3. Loop B: brain

- Traces come from bounded episodes with a verifier: maze solve, sudoku
  validity, chess legality and result. Selection is by verifier only. A
  self-judge is the "oracle in training signal" trap.
- Role split mirrors MASS: the coordinator (CTM action-sync / exit gate)
  and the local executor (region heads, cerebellum readout) are trained as
  separate prediction problems on the same weights.
- Compute: MASS used 49k-token windows on 6×H100. Here, QLoRA on
  SmolLM3-3B with short windows on 8 GB, or the CTM itself. Bounded worker
  traces are the only realistic unit.

## 4. First slice (go/no-go before any infrastructure)

Task class: "make failing SDK test X pass without touching the test" or
"reproduce a paper number within tolerance". Compare three arms, each
run 3 times and scored by the verifier only:

1. a single agent
2. a hand-written implementer → verifier → critic workflow
3. one optimizer revision of (2)

**Decision rule:** if (2) or (3) does not beat (1) on verifier pass rate
at matched or lower token cost, stop. Keep the hook (I3) and the skill
(B.3), and skip the search machinery.

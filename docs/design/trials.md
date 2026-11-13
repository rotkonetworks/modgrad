# Trials: anyone can try to show that a change improves a task (design, 2026-11-13)

The goal: the modgrad app hosts **tasks** with a fixed metric; anyone (a person or their agent) submits an **attempt** claiming a change improves it; independent **checks** re-run the attempt and decide by a fixed rule; attempts that hold advance a public **frontier** that the next attempt builds on. It is the autoresearch loop (edit, run under a fixed budget, keep or discard) with many players and with the keep-or-discard decision taken away from the player.

Words: *task*, *attempt*, *check*, *frontier*, and *trials* for the feature. Not "claim": the app already uses that word for project claim tokens (`/api/v1/claim`, `ClaimView`).

## Principles

1. **The player never decides.** A verdict comes from a check: a re-run by someone else under the task's sealed evaluator, on seeds the player did not have.
2. **The server never runs submitted code.** Checks run on verifiers' machines, in a sandbox, and are uploaded like any other run. The server stores, indexes and shows.
3. **Everything is an ordinary run.** A task, an attempt and a check are each a run with one JSON file. No new write path, no new tables, no change to project scoping: an attempt lives in the player's own project, a check in the verifier's.
4. **Predictions are part of an attempt** and are scored next to the outcome. A failed attempt stays visible: it closes a branch for everyone.
5. **Deterministic by construction.** A task's evaluator is seeded and single-threaded, so a check can compare a digest of the result rows, not just a number.

## Records (schema 1)

All three are JSON files uploaded to a run, at most 64 KiB. Unknown fields are rejected by the SDK types and ignored-with-the-record-skipped by the server index.

### Task: run `<project>/task.<slug>`, file `task.json`, run meta `{"trial": {"kind": "task"}}`

```json
{
  "trial_schema": 1, "kind": "task",
  "slug": "example", "title": "…", "summary": "…",
  "metric": { "name": "…", "unit": "%", "higher_better": true },
  "package": {
    "repo": "https://…", "commit": "<40 hex>", "path": "trials/example",
    "surface": ["program/src/lib.rs"],
    "sealed": [ { "path": "harness/src/lib.rs", "sha256": "<64 hex>" } ]
  },
  "budget": { "wall_seconds": 120, "max_params": 2000000 },
  "protocol": { "dev_seeds": [1, 2, 3, 4, 5], "hidden_seeds": 5, "min_effect": 1.0, "se_multiple": 2.0 },
  "baseline": { "dev_scores": [83.1, 84.0, 83.5, 84.2, 83.9], "rows_digest": "sha256:<64 hex>" },
  "verifiers": ["<handle>"],
  "created_unix": 0
}
```

- `surface`: the only files an attempt may change. `sealed`: files whose hash must be unchanged (the evaluator and data loader).
- `dev_seeds` are public; players evaluate on them. The hidden seeds are a secret of the verifiers and never reach the server.
- Task id = `<project>/<slug>`.

### Attempt: run `<player project>/attempt.<slug>.<n>`, files `attempt.json` and `patch.diff`, run meta `{"trial": {"kind": "attempt", "task": "<task id>"}}`

```json
{
  "trial_schema": 1, "kind": "attempt",
  "task": "<project>/<slug>", "parent": "baseline",
  "title": "…", "rationale": "…", "predicted_gain": 2.0,
  "source": { "repo": "https://…", "commit": "<40 hex>" },
  "patch_sha256": "<64 hex>",
  "dev": { "scores": [85.0, 86.1, 85.4, 86.0, 85.9], "parent_scores": [83.1, 84.0, 83.5, 84.2, 83.9], "rows_digest": "sha256:<64 hex>" },
  "created_unix": 0
}
```

- `parent` is `"baseline"` or the run id of the accepted attempt it builds on.

### Check: run `<verifier project>/check.<slug>.<n>`, file `check.json`, run meta `{"trial": {"kind": "check", "task": "<task id>", "attempt": "<attempt run id>"}}`

```json
{
  "trial_schema": 1, "kind": "check",
  "task": "<project>/<slug>", "attempt": "<project>/attempt.<slug>.<n>",
  "surface_ok": true, "sealed_ok": true, "budget_ok": true, "dev_digest_match": true,
  "hidden": { "scores": [85.2, 85.9, 85.1, 86.3, 85.6], "parent_scores": [83.4, 83.8, 83.3, 84.5, 83.7] },
  "verdict": "holds", "notes": "", "created_unix": 0
}
```

## The rule

Paired by seed: d_i = score_i − parent_score_i (sign flipped when lower is better); gain = mean(d), s.e. = sd(d)/√n.

| verdict | when |
|---|---|
| `invalid` | the patch touches a file outside `surface`, or a `sealed` hash differs, or the budget was exceeded |
| `not_reproduced` | the verifier's dev rows digest differs from the attempt's |
| `holds` | otherwise, and hidden gain ≥ `min_effect` and gain > `se_multiple` × s.e. |
| `fails` | otherwise |

**Status of an attempt** (computed by readers from its checks): `accepted` if a check by a listed verifier says `holds`; `rejected` if one says `fails`, `invalid` or `not_reproduced` and none says `holds`; `disputed` if listed verifiers disagree; `open` otherwise. Checks by anyone else are shown as replications and do not change the status.

**Frontier:** start at the baseline; repeatedly step to the accepted attempt whose `parent` is the current head (earliest accepting check wins if there are several). The others that held on that parent are shown as `accepted, superseded parent`.

## Where each part lives

### SDK (this repo): crate `modgrad-trial`

Task-neutral: no task, benchmark or metric is named.

- `record`: `Task`, `Attempt`, `Check`, their parts, `Verdict`, `Status`; serde with `deny_unknown_fields`; `validate()` on each (hex lengths, slug charset `[a-z0-9-]{1,40}`, non-empty seeds, equal score lengths, size cap).
- `rule`: `paired(scores, parent_scores, higher_better) -> Paired { gain, se, n }`; `verdict(&Task, flags, &Paired) -> Verdict`; `status(&[(Check, is_listed_verifier)]) -> Status`; `frontier(&Task, &[AttemptWithChecks]) -> Vec<String>`.
- `digest`: `rows_digest(lines) -> "sha256:…"` over canonical bytes (each row's UTF-8 bytes plus `\n`, in order).
- `surface`: `changed_paths(unified_diff) -> Vec<String>`; `surface_ok(changed, &task.package)`; `sealed_ok(root, &task.package)` (sha256 of files on disk).
- No network, no process spawning, no obs dependency. A later slice adds the CLI (`trial attempt`, `trial check`) that runs a task package and talks to the server.

### Server (modgrad.com repo, branch `obs-merge`): module `trials.rs` in `modgrad-obs-server`

Read-only aggregation over public projects. No persistence change.

- **Index:** a scan of run configs for `meta.extra.trial`, reading the run's `task.json` / `attempt.json` / `check.json` (≤ 64 KiB, strict parse, skipped if invalid, if the run id does not match the record kind's naming, or if the project is not public). Cached 60 s, as `/api/v1/explore` is.
- **Identity:** a record's author is the handle of the owner account of its project (`Owned.owner` → `Account.handle`); `null` for projects without an owner or handle. A check counts as a listed verifier's only if that handle is in the task's `verifiers`.
- **Routes** (no auth, public data only, added to `v1_api.txt`):
  - `GET /api/v1/trials` → `{ "tasks": [ { "id", "title", "summary", "metric", "author", "attempts", "accepted", "frontier_score", "baseline_score", "last_unix" } ] }`
  - `GET /api/v1/trials/<project>/<slug>` → `{ "task": <task.json>, "author", "attempts": [ { "run", "author", "attempt": <attempt.json>, "dev": { "gain", "se" }, "checks": [ { "run", "author", "listed", "check": <check.json>, "hidden": { "gain", "se" } } ], "status" } ], "frontier": ["<run id>", …] }`; 404 if the task is unknown or not public.
- The rule (paired gain, status, frontier) is implemented once more here in Rust with the same tests as the SDK's (the two repos share no crate today); the test vectors are in this document's appendix so both sides are pinned to the same numbers.

### App (same repo): `obs/web`

- `#view=trials`: public list of tasks (title, metric, author, attempts, accepted, baseline → frontier score).
- `#view=trial&t=<project>/<slug>`: the task page.
  - Header: title, summary, metric, budget, rule in words, package link (repo at commit), listed verifiers.
  - Frontier chart: verified score along the accepted chain, baseline first.
  - Attempts table: author, title, parent, predicted gain, dev gain ± s.e., hidden gain ± s.e. (from the deciding check), status chip, links to the attempt run and its checks. Rejected attempts stay in the table.
  - "Try it" box: the commands to fetch the package, run the evaluator on the dev seeds, and submit.
- Registered as portal-style public views (as Explore and Profile are), with `api.trials()` and `api.trial(id)`.

## Slices

| slice | repo | what | depends on |
|---|---|---|---|
| A | modgrad | crate `modgrad-trial` (records, rule, digest, surface) with tests | — |
| B | modgrad.com | server `trials.rs`: index, two routes, API text, tests | this doc |
| C | modgrad.com | app views `TrialsView`, `TrialView`, api methods, nav | this doc (API contract) |
| D | modgrad | first task package: a harness crate, a one-file program surface, cached inputs, baseline numbers | A |
| E | modgrad | CLI: `trial attempt` and `trial check` (sandboxed re-run, digest compare, upload) | A, D |
| F | both | verification in the browser or under wasm fuel, so a budget is exact and a check needs no trust in the code | E |

A, B and C run in parallel. Nothing is pushed or deployed; public release and a forge are later decisions.

## Open questions (not blocking A to C)

- Sandbox for checks (slice E): rootless container without network is the default plan; wasm with a fuel budget is the better end state.
- A hidden split shared among several verifiers needs a way to hand out the secret seeds.
- Compute-heavy tasks (minutes to hours per seed) need contributed compute; cheap tasks on cached inputs come first.

## Appendix: test vectors for the rule

Higher is better, `min_effect` 1.0, `se_multiple` 2.0.

| scores | parent scores | gain | s.e. | verdict (all flags ok) |
|---|---|---|---|---|
| 85.2, 85.9, 85.1, 86.3, 85.6 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.88 | 0.0583095 | holds |
| 84.0, 84.1, 83.2, 84.9, 83.5 | 83.4, 83.8, 83.3, 84.5, 83.7 | 0.20 | 0.1516575 | fails (below min effect) |
| 86.0, 82.0, 87.5, 83.0, 86.0 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.16 | 1.1927280 | fails (within noise) |
| 84.5, 84.9, 84.4, 85.6, 84.8 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.10 | 0 (about 3.5e-15 in f64) | holds (zero variance) |

(s.e. uses the sample standard deviation, n − 1. Rows 1 and 3 were corrected on 2026-11-13: the first draft's s.e. values were wrong; gains and verdicts were right.) Lower-is-better: negate both columns' differences; the first row with `higher_better: false` gives gain −1.88 → fails.

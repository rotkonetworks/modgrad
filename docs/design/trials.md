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

## Additions after reading Delta League (2026-11-19)

Delta League (deltaleague.ai, CLI at github.com/ilblackdragon/deltaleague) runs the same loop for open weights: a parent version, a submitted change, verified scores, a lineage. Ideas taken, no code copied:

### G1. Weight attempts (schema 2)

An attempt may carry a weight change instead of a code patch. A task opts in with `package.weights`; an attempt then has `weights` and no `patch_sha256` (exactly one of the two).

```json
"package": { …, "weights": { "base_content_hash": "<64 hex>", "formats": ["lora", "sparse-diff", "dense-diff"], "frozen": ["embed."] } }
"weights": { "format": "lora", "parent_content_hash": "<64 hex>", "content_hash": "<64 hex>",
             "artifacts": [ { "name": "weights.safetensors", "sha256": "<64 hex>", "size_bytes": 1024 } ] }
```

- Formats: `lora` (`W + (alpha/r)·B·A` in f32, A `[r, in]`, B `[out, r]`, 1 ≤ r ≤ 256, finite alpha), `sparse-diff` (strictly increasing in-bounds flat indices, values of equal count, operation `add` or `replace`), `dense-diff` (values of the full shape, added). Arithmetic in f32, then cast to the parent's dtype. Tensors not named keep the parent. A change to a tensor whose name starts with a `frozen` prefix is invalid. Safetensors only; no pickle is ever read.
- **Content hash** (`modgrad-content-v1`): SHA-256 over the bytes `modgrad-content-v1\n`, then for each tensor in byte-order of its name: u64-LE length of a JSON header `{"name":…,"shape":[…],"dtype":"…"}` (keys in that order, no spaces), the header, u64-LE length of the raw little-endian data, the data. A check reconstructs the child from the parent and the artifact and compares its content hash with the attempt's (`content_ok`, a fifth flag; a mismatch is `invalid`).
- `parent_content_hash` must equal the parent's content hash: the base for `parent: "baseline"`, else the parent attempt's `content_hash`. So weight attempts form a lineage like code attempts.
- Records with `weights` use `trial_schema: 2`; readers accept 1 and 2; a schema-1 record with `weights` is rejected.

### G2. Item-paired comparison (beside the seed-paired rule)

For tasks whose evaluator scores many items per seed. `compare(groups, resamples, seed)`: each group is a benchmark with items `(id, parent, candidate)`, paired by id; the overall difference is the **equal-weight mean over groups** of each group's mean difference; a 95% interval by percentile bootstrap that resamples items within each group (deterministic splitmix64 stream from `seed`); a two-sided exact sign test over all items pooled (ties dropped); `separable` when the interval excludes 0, sign p < 0.05 and the sign direction agrees with the mean. `separable` is labelled an exploratory screen in every output, never a verdict. The verdict stays the seed rule.

### G3. Tie band

Two verified gains `(g, s)` and the best `(g*, s*)` on the same parent are **tied** when `g* − g ≤ 1.96·√(s² + s*²)`. The frontier still steps to the earliest accepting check (the rule above); the task page marks siblings tied with the chosen step, so a lucky draw is not read as a better idea.

### G4. Sandbox for slice F, made concrete

Pinned CPython for WASI under Wasmtime with fuel, memory, wall-time and output limits, a read-only standard library, no host files, no environment, no network, and a completion marker. An infrastructure failure (missing runtime, failed preflight, no marker) is an error and fails closed, never a model zero. Native Rust tasks compile to wasm32-wasip1 and run under the same limits. The CI of a forge checks paths and file types only and never runs submitted code.

## Appendix: test vectors for the rule

Higher is better, `min_effect` 1.0, `se_multiple` 2.0.

| scores | parent scores | gain | s.e. | verdict (all flags ok) |
|---|---|---|---|---|
| 85.2, 85.9, 85.1, 86.3, 85.6 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.88 | 0.0583095 | holds |
| 84.0, 84.1, 83.2, 84.9, 83.5 | 83.4, 83.8, 83.3, 84.5, 83.7 | 0.20 | 0.1516575 | fails (below min effect) |
| 86.0, 82.0, 87.5, 83.0, 86.0 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.16 | 1.1927280 | fails (within noise) |
| 84.5, 84.9, 84.4, 85.6, 84.8 | 83.4, 83.8, 83.3, 84.5, 83.7 | 1.10 | 0 (about 3.5e-15 in f64) | holds (zero variance) |

(s.e. uses the sample standard deviation, n − 1. Rows 1 and 3 were corrected on 2026-11-13: the first draft's s.e. values were wrong; gains and verdicts were right.) Lower-is-better: negate both columns' differences; the first row with `higher_better: false` gives gain −1.88 → fails.

### Test vectors for G2 and G3

- One group, 10 items, every difference +1: mean 1, interval [1, 1], sign p = 2 · 0.5¹⁰ = 0.001953125, separable.
- One group, items differences +1 × 6, −1 × 4: mean 0.2, sign p = 0.75390625 (two-sided exact), not separable.
- Two groups: A with differences [1, 1] and B with [0, 0, 0, 0, 0, 0]: equal-weight mean 0.5 (the pooled item mean would be 0.25).
- Tie band: (1.0, 0.3) against best (1.5, 0.2): 0.5 ≤ 1.96 · √0.13 = 0.70668 → tied; (0.5, 0.1) against (1.5, 0.2): 1.0 > 0.43827 → not tied.

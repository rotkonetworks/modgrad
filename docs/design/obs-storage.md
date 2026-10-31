# modgrad-obs storage for a public service

Status 2026-10-31: design, nothing built or deployed. Deploying any of it needs the user's
explicit go. Related: `app-modgrad-release.md` (deploy path, §2.5 data volume, §3 auth).

## 0. Where we are

* **modgrad.com/app is live.** `GET https://modgrad.com/app/api/v1/auth/methods` answers 200
  (checked 2026-10-31). Public sign-up (anonymous projects, email, SSH door) writes into the podman
  volume `modgrad-app-data` on a 2-core / ~1 GB host. **No backup exists.** Whatever is there now is
  user data: every change below migrates it, never wipes it.
* The store is local files (`obs-server.md`): `runs/<project>/<run>/{config.json, metrics.jsonl,
  arrays.jsonl, events.jsonl, samples.jsonl, summary.json, files/…}`, one writer (`State`) holding
  the file handles, readers following committed byte lengths (`Snapshot`).
* Accounts, credentials, tokens and project ownership are one JSON file (`.obs-auth.json`); sweeps
  are `.wandb-sweeps/<project>/`; boards are `boards/`. The run index is a directory scan.
* Limits today are per file (64 MiB) and per run (1 GiB of files). Nothing caps runs per account or
  bytes per account; anonymous projects lose their *tokens* after 30 days but their data stays.
  `DeleteProject` removes the project directory.

## 1. What "a service for everyone" adds

1. **Accounts own storage, and storage is metered.** Every byte belongs to one account (an
   anonymous project is a tiny account of its own). A free allowance to start; more later.
2. **Each account has a public face and a private side.** Per project: `private` (owner and
   tokens only, the default), `public` (anyone can read; listed on the account's public page), and
   for later `unlisted` (readable by link, not listed). The account's public page shows its
   public projects, their runs, and its research tracks; the private view is everything.
3. **The research ledger becomes project data,** not a loose static file: a project can carry a
   `research.json` (and tracks), read under the same rule as its runs. A public research project is
   the "lab notebook" page; a private one is visible only to the owner.
4. **Durable and recoverable.** Backups, a restore drill, and storage that outlives one small host.

## 2. Design

### 2.1 Two tiers: hot local files, cold bucket objects

Object stores do not append, and the whole write path (one writer, append-only jsonl, byte-length
snapshots) assumes appendable files. So:

* **Hot tier = today's format on local disk,** for runs that are being written. Nothing about the
  write path, the live SSE stream, the static dashboard or `obs_collect.sh` changes.
* **Cold tier = the bucket,** for finished or idle runs. A run is *sealed* when it finishes (or after
  N hours without a write): its files are packed into immutable objects (`runs/<project>/<run>/
  <file>` as written, plus a small manifest with sizes and a hash), uploaded, verified, and then
  the local copy is dropped (or kept as a cache under an LRU byte budget).
* **`ReadState` resolves both:** hot from disk as now; cold through the bucket with range reads
  (metrics are read whole and cached; arrays by byte range from an index in the manifest).
* A write to a sealed run reopens it: download, unseal, append. Rare (W&B `resume`), so slow is fine.

This keeps the local disk proportional to *active* runs, which is what the 1 GB host can afford.

### 2.2 Metadata in a database

One database, behind a `Meta` trait so the backend is swappable and tests use memory:

* `accounts`, `credentials`, `sessions`, `tokens` (today's `.obs-auth.json`, migrated on first
  start, the JSON kept as a backup),
* `projects (id, owner, visibility, created, bytes_used)`,
* `runs (id, project, state hot|sealed, bytes, created, finished, manifest)` — the run index without
  a directory scan,
* `usage (account, bytes, runs, updated)`, `sweeps`, `boards`.

Candidates: **SQLite in WAL mode** (one file, no daemon, fits the host, backed up by copying a
snapshot) or **Postgres** (needed only for more than one server process or host). A user decision
(§4).

### 2.3 Quotas and the free tier

* Enforced at the write path: `Append`, file `PUT`, artifact upload and run creation check the
  account's `usage` before writing and return `413` with a plain message ("free tier: 2.0 of 2.0 GB
  used; delete runs or upgrade") when over.
* Counted in bytes on disk plus bytes in the bucket, per account; runs-per-account and
  projects-per-account caps too (cheap abuse limits).
* Proposed free tier, to tune with real cost numbers: **5 GB, 100 runs per project, 20 projects,
  files ≤ 64 MiB each**. Anonymous projects (no sign-up): **200 MB, data deleted 30 days after the
  last write** unless claimed by signing in.
* Retention: anonymous projects' data is deleted with their tokens (today only tokens go).
  `DeleteProject` and account deletion also delete the bucket objects.

### 2.4 Uploads with a bucket

Today W&B-style uploads hit our server through URLs it signs. Handing clients presigned bucket
PUTs would skip our size checks (a presigned PUT cannot enforce a length). So **uploads stay
proxied through the server** (it streams to disk, counts bytes against the quota, then the run's
seal moves them to the bucket). Downloads of cold files may redirect to short-lived presigned GETs,
which removes the bandwidth from the small host.

### 2.5 Public and private views

* `projects.visibility` drives every read: `ReadState`, the W&B read door (`wandb.Api`), files,
  boards, research. One check function, tested for each route.
* Account public page: `/@<handle>` lists public projects, their recent runs and their research
  tracks; read-only, no sign-in. The owner sees the same page plus their private projects.
* Defaults: new projects private; anonymous projects unlisted by their unguessable URL (as now).
* Research: `research.json` stored as a project file; the Research tab loads it from the project
  instead of a static path.

### 2.6 Backups

* Bucket objects: versioning on, plus a second bucket or provider for copies.
* The database: a nightly consistent snapshot (SQLite `VACUUM INTO` or `pg_dump`) uploaded to the
  bucket, 30 days kept.
* Hot runs: a nightly `restic` of the hot directory, or rely on sealing idle runs within hours.
* A restore drill, scripted, run once before launch and after every schema change.
* **First action, before any code:** a one-off export of today's `modgrad-app-data` volume. That
  needs host access, so it waits for the user's go.

## 3. Order of work

Progress (2026-10-31, branch `obs-merge` in the modgrad.com repo, local, not pushed):
* Base: the obs work (W&B door, chase replay/live, research tab, board summaries) replayed onto
  `onboarding` (= master + 3); 128 server tests and W&B conformance 25/25 (real SDK) pass.
* Step 2, first half (7b72d69): the auth store is SQLite (`.obs-meta.sqlite`, WAL, 0600, row diffs
  per change); `.obs-auth.json` is imported once and kept as `.migrated`. Checked on a copy of a real
  store (228 runs, tokens, an account, a session). Not done: the run index and sweeps/boards in the DB.
* Step 3, first half (961d723, 1134b38): quotas on the write path (`--quota-account-mb`,
  `--quota-anon-mb`, `--quota-runs-per-project`, off by default), 413 `quota_exceeded`, finishing a
  run never refused; `GET /api/v1/me` reports usage. Checked end to end (1 MiB anonymous limit
  refused at 1.0 MiB; run cap). Not done: retention (deleting anonymous data), projects-per-account.


1. Backup of the live volume (host access; user go).
2. `Meta` trait plus the chosen DB; migrate `.obs-auth.json`; the run index in the DB.
3. Usage accounting and quotas (free tier, anonymous limits, retention).
4. Visibility: `private | public | unlisted` per project, one read check, the `/@handle` page;
   research as project data.
5. Sealing and the bucket tier with range reads; deletes reach the bucket.
6. Backups automated, restore drill.

1–4 run on the current single host with no bucket at all; 5 is what lets data outgrow it.

## 4. Decisions

Decided 2026-10-31 by the user: **SQLite** (WAL, behind the `Meta` trait); **self-hosted bucket**
(Garage or MinIO on our own machines; Garage is the lean default: Rust, S3 API, replicates across
sites); **merge the obs work (obs-wandb-dropin, obs-replay, obs-research) into `product` first**, then
build storage once there; **anonymous projects stay**, small and expiring. Still open: the free-tier
numbers, the bucket hosts, and the go for the live-volume backup.

The questions as asked:


* Database: SQLite (one host) or Postgres (room for several).
* Bucket: Cloudflare R2 (DNS is already on Cloudflare; no egress fees), AWS S3, or self-hosted
  (Garage or MinIO on our own machines).
* Free tier numbers (the proposal in §2.3 is a placeholder).
* Base branch: `product` (what is deployed; has the path-prefix/whoami/rate-limit fixes) or `obs`
  (has the unmerged obs-wandb-dropin, obs-replay and obs-research work). Building storage on one
  and porting to the other doubles the work.
* Whether anonymous (no sign-up) projects stay.

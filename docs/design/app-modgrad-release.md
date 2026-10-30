# app.modgrad.com: release-readiness plan for the modgrad-obs dashboard ("debug panel")

Status 2026-10-30. Read-only investigation: nothing was deployed, pushed, or changed remotely.
Paths: `obs` = /steam/rotko/modgrad (branch `obs`, worktree ~/rotko/modgrad-obs);
`product` = ~/rotko/modgrad.com-product (repo github.com/rotkonetworks/modgrad.com).

## 0. Headline

* **A deploy path already exists, and it is already on `master`.** In the modgrad.com repo,
  `product` == `origin/master` (49ee17b, 2026-10-13). `.github/workflows/deploy.yaml` runs on every
  push to master and starts `modgrad-app` at **https://modgrad.com/app** (a path prefix, not a
  subdomain). So the app is probably already live at modgrad.com/app with public sign-up
  (anonymous projects, SSH door, email sign-in, hosted MCP) unless that workflow run failed. **The
  user should check this first** (Actions tab, or `curl https://modgrad.com/app/api/v1/auth/methods`).
  I did not check, because the brief said not to touch remote hosts.
* `app.modgrad.com` is new work: a DNS record, a haproxy route, `--public-url`, and the site's
  links. See §2.4.
* The code lives in two places. The SDK repo's `obs` branch and the modgrad.com repo's `product`
  branch have diverged (§1).

## 1. Merge state

### obs* branches vs `obs` (HEAD bd2f14e "Merge branch 'obs-lifecycle' into obs")

All 20 `obs-*` branches are ancestors of `obs`: obs-builder, obs-drop, obs-init, obs-lifecycle,
obs-live, obs-llmviews, obs-mcp, obs-mcp2, obs-onboard, obs-passkey, obs-portal, obs-portal-web,
obs-py, obs-pylocal, obs-quic, obs-solid, obs-ssh, obs-ux, obs-ux2 (`git rev-list obs..<b>` = 0 for
each). They can be deleted along with their worktrees. None of the worktrees has uncommitted
tracked changes. obs-passkey and obs-portal-web each hold an untracked `PORTAL_SPEC.md`, which
is superseded by product's `docs/design/portal-spec.md` (7af6ebe).

The only branch with unmerged work:

| branch | commits ahead of obs | summary |
|---|---|---|
| `obs-bench-boards` | 1: **1ab3185** | obs/web: board `summaries: [{title,key,match,by,over}]`, which draws K-curves with mean ± sd over seed per config group, plus a table. New `SummaryPanel.tsx` and `logic/summaries.ts`; touches `board.ts`, `types.ts`, `BoardView.tsx`, `app.css`. Web-only. |

`obs-bench-boards` is a fast-forward of `obs` (behind = 0), so merging it into `obs` cannot
conflict. `git apply --check` of 1ab3185 onto `product` also passes cleanly. That was checked
with a patch in the scratchpad; nothing was written to product.

### `product` vs `obs`

`product` imported `obs` with its history at bd2f14e (in product it appears as 2795043, same tree
for `obs/`). On top of that import it adds:

| commit | what | also in `obs`? |
|---|---|---|
| 04027fb, db08a5b | import; Cargo workspace at the repo root (obs crates only) | n/a |
| **2ca4e27** | modgrad-server: works under a path prefix (`--public-url https://modgrad.com/app`, cookie Path, `X-Forwarded-Prefix`); `GET /api/v1/auth/whoami`; **rate limits trust X-Real-IP / X-Forwarded-For from private-network peers** (`local_proxy()`, product `portal.rs:253-262`) | **no** |
| eb2c86e | server/proxy.mjs: metered LLM proxy keyed by modgrad accounts via whoami | n/a (site) |
| 603b68a | site header links to `/app/` and `/app/login` | n/a (site) |
| 6dc7341, 3f260fd, b1a5cf8 | deploy: nginx `/app/`, Containerfile/README, the image built on the Actions runner | Containerfile only (product's is newer) |
| 7af6ebe | `docs/design/portal-spec.md` | no |

So `product` is **ahead of obs by the 2ca4e27 server fixes and the deploy**, and **behind obs by
1ab3185** (obs-bench-boards).

### Release branch

**`product` (= modgrad.com `master`) is the release branch**, because that is what the workflow
deploys. Steps:

1. In the SDK repo, merge `obs-bench-boards` into `obs` (fast-forward).
2. In modgrad.com, bring 1ab3185 onto a `release/app` branch off `product`, by cherry-pick or by
   `git am` of the format-patch, then merge it to master when ready.
3. Port 2ca4e27 back to `obs`, or declare modgrad.com the source of truth for
   `crates/modgrad-obs-*` + `obs/web` from now on. If neither happens, the next obs → product
   import has to re-apply the path-prefix/whoami/rate-limit changes by hand. **This is a user
   decision.**

## 2. The deploy path that already exists

### 2.1 Image: `deploy/obs/Containerfile` (product)
* Build stage (rust:1-bookworm): `modgrad-server`, `modgrad`, `modgrad-wandb`, built with
  `--features modgrad-obs-server/jmap`, plus the wasm `modgrad_obs_analysis`/`_ingest`
  (Containerfile:25-32).
* Web stage (node:22): `obs/web` → `/srv/obs` (:35-41).
* Runtime (debian slim, tini, uid 10001, `VOLUME /data`): `modgrad-server --root /data --static
  /srv/obs --listen 0.0.0.0:8790` (:44-54). Exposes 8790/tcp, 8790/udp (h3), 2222 (ssh).
* `.containerignore` keeps the build context to Cargo.toml/lock, `crates`, and `obs/web`.

### 2.2 CI: `.github/workflows/deploy.yaml` (product)
* Trigger: push to `master`, or workflow_dispatch.
* Builds the Vite site and `tar`s `dist/ server/ deploy/`. The app image is built **on the Actions
  runner** with the GHA layer cache, tagged with `APP_SRC` (a hash of the source trees), and saved
  as `app-image.tar.gz`.
* Copies both tarballs with `appleboy/scp-action` to `secrets.DEPLOY_HOST` as
  `secrets.DEPLOY_USER` (key `secrets.DEPLOY_KEY`). **The host is not named in the repo**; the
  comment says it has 2 cores and ~1 GB RAM and sits behind a TLS-terminating haproxy.
* Over ssh it runs podman:
  * `modgrad-app` on network `modgrad-net`, `-p 2222:2222`, `-v modgrad-app-data:/data`, args
    `--public-url https://modgrad.com/app --mail jmap --ssh 0.0.0.0:2222 --mcp`.
    Env `MODGRAD_JMAP_URL=$JMAP_URL/.well-known/jmap`, `MODGRAD_JMAP_USER`, `MODGRAD_JMAP_PASS`
    (the same Stalwart account as the contact form). No `--h3`, no `--dev`.
  * `modgrad-api` (contact form + the proxy image).
  * `modgrad-com` = nginx:alpine on `127.0.0.1:55560`, config from `deploy/nginx/modgrad.conf`.
  * Smoke checks: `/`, `/api/health`, `/app/api/v1/auth/methods` contains `"email":true`, and
    `/app/` serves `id="app"`.
* Secrets used: `DEPLOY_HOST`, `DEPLOY_USER`, `DEPLOY_KEY`, `JMAP_URL`, `JMAP_USER`, `JMAP_PASS`.

### 2.3 nginx (`deploy/nginx/modgrad.conf`)
* `location ^~ /app/` → `modgrad_app` (modgrad-app:8790). The `/app` prefix is stripped from the
  **raw** URI so `%2F` in run ids survives (:10-13, :61-62).
* Sets `X-Forwarded-Proto/Host/Prefix`. `set_real_ip_from` covers private ranges plus
  `real_ip_header X-Forwarded-For`, so the client IP comes from haproxy (:70-80).
* SSE: `proxy_buffering off`, 1 h read/send timeouts. `client_max_body_size 4m` (:84-89). The
  server's own limit is 2 MiB: axum's default `Bytes` limit, and `h3::MAX_BODY` (h3.rs:30).
* The server-level `add_header` set (X-Frame-Options, nosniff, Referrer-Policy; :140-143) is
  inherited by `location ^~ /app/`, because that location has no `add_header` of its own. There is
  **no CSP and no HSTS**. If someone adds any `add_header` inside the app location, the inherited
  set silently disappears, so repeat it there explicitly.

### 2.4 Changes for `app.modgrad.com` instead of `/app`

| item | change |
|---|---|
| DNS (Cloudflare) | `app` A/AAAA (or CNAME) → the deploy host. **Proxied (orange cloud) breaks the SSH door** (Cloudflare proxies HTTP only) and long SSE needs care (CF closes idle connections at ~100 s; the server's keep-alives are well inside that). Recommendation: proxied for HTTP, and the SSH door on a separate grey-cloud name (e.g. `ssh.modgrad.com`), or no SSH door at all. |
| haproxy (host, operator) | a route for `Host: app.modgrad.com`, either to nginx 127.0.0.1:55560 with a new `server_name app.modgrad.com` block that proxies `/` to modgrad-app, or straight to modgrad-app. A TLS certificate for `app.modgrad.com`. |
| nginx | new server block: `location /` → modgrad_app with no prefix map, plus the SSE/body/real-ip settings above and an explicit security-header set. Keep `/app/` as a 301 to `https://app.modgrad.com/` so old links survive. |
| workflow | `APP_PUBLIC_URL: https://app.modgrad.com`. With no path, the cookie gets `Path=/`, and the passkey rpId becomes `app.modgrad.com` (portal.rs `rp_id(&origin)` = host). **Passkeys already registered under rpId `modgrad.com` (if the /app deploy is live and anyone registered one) stop working.** Wipe them, or keep /app. |
| site | `src/data/site.ts`, `src/components/Header.tsx` (603b68a): links → `https://app.modgrad.com/` and `/login`. |
| proxy | `server/proxy.mjs` reaches modgrad-app at `MODGRAD_INTERNAL_URL` (podman network), so it needs no change. |
| mail | the sign-in link is `<public-url>/login#email=…`. It follows `--public-url` with no further change. |

### 2.5 Data volume and backups
* Everything lives in the podman volume `modgrad-app-data` → `/data`:
  * `runs/<project>/<run>/` (metrics.jsonl, config.json, arrays, samples)
  * `boards/`
  * `.obs-auth.json` (accounts, session/token hashes; mode 0600, atomic writes, v1→v2 migration
    keeps a copy)
  * `ssh_host_ed25519`
* **No backup exists in the workflow or the repo.** Minimum: a nightly `podman volume export
  modgrad-app-data | zstd` (or a restic/borg run on the volume path) to another host, plus a
  restore drill. The ssh host key and `.obs-auth.json` are the irreplaceable parts.
* No retention: anonymous projects "expire", but only their **tokens** are pruned
  (`Db::prune`, auth.rs:337); the run data stays forever. With no quota (§3) the disk only grows.
  The host is small, so a disk-usage alert is needed.

## 3. Security and privacy before going public

### 3.1 Auth model (as built)
* **Write**: bearer tokens only (auth.rs:1-40, `check` :694-706). Hashes at rest.
  * `obsr_` run token: one run.
  * `obsp_` project token: any run in the project. It comes from `token add` (operator), from
    `POST /api/v1/projects` (anonymous `anon-<16hex>`, expires in 30 d), or from
    `POST /api/v1/me/tokens` (owner, optional `expires_days`).
  * In prod, without `--dev`, an unauthenticated write is 401. The legacy tokenless
    `/api/runs/*` write routes are mounted only with `--dev` (http.rs:479-492). The workflow does
    not pass `--dev`. Good.
* **Sessions**: `mg_session` cookie, HttpOnly, SameSite=Lax, Secure under an https public URL
  (portal.rs:169), 30-day sliding expiry. CSRF: `Sec-Fetch-Site`/`Origin` check on every
  non-GET request (portal.rs:200-226).
* **Sign-in**: email magic link (TTL 15 min, single use, link in the fragment); zafu ed25519
  challenge; passkeys (attestation none, rpId = public host); `ssh … login`.
* **Read**: `readable()` (account.rs:434-451). A project that is not in `owned`, or is owned and
  `public`, is **Open to anyone**. An owned private project needs the owner's session or a token
  for that project.
  * `/api/index` hides `anon-*` projects unless asked by name (http.rs:299-322).
  * `stream_all` and `GET /api/v1/runs/*` apply the same guard (v1.rs:544, `st.guard`).

### 3.2 Defaults that matter
| project made by | default visibility | listed in index? |
|---|---|---|
| `POST /api/v1/me/projects` (signed-in owner) | **private** (portal.rs:595) | only to the owner |
| `claim` of an anon project | becomes private (account.rs:501-503) | owner |
| `POST /api/v1/projects` (anonymous) | open, "unlisted": anyone with the `anon-…` name can read it | no |
| **SSH door, first connect** | **Public** (auth.rs:638) | no (anon- name) |
| **`modgrad-server token add <name>`** (operator) | **not owned → Open, and LISTED** in `/api/index` | **yes** |

**Bench data recommendation: private.** Our runs carry unpublished research (rider/recall
results, samples of model output). Create an owned **private** project through the web portal
(e.g. `modgrad-bench`), mint a project token for it, and feed with that token. **Do not** use
`token add` for our data: it makes a public, listed project, and because `name_known()` would then
see the name, the name can never be created as an owned project afterwards (account.rs:463-474).
Make individual boards public later, deliberately, by moving the runs into a separate public
project.

### 3.3 Risks to fix or decide before a public launch
1. **Unauthenticated, unlimited `POST /api/v1/projects`** (v1.rs:421). There is no rate limit and
   no quota, so anyone can mint anon projects and write without limit and fill the disk of a
   2-core/1 GB host. Fix with a per-IP rate limit and a per-project byte/row quota, or run
   `--no-anon` at launch. **Recommend `--no-anon` for the first release.**
2. **SSH door**: every new key gets an account and a public project (auth.rs:594-640), with the
   same disk-fill exposure. Limits are only per connection: 256 total, 8 per key, 1 h idle
   (ssh.rs:72-75). Port 2222 is published on the host (`-p 2222:2222`). It is reachable only if
   the operator forwards it, but if the host has no firewall it is open now. **Recommend dropping
   `--ssh` (and its `-p`) for the first release**, or binding it to 127.0.0.1 until quotas exist.
   The sign-in page then stops advertising `ssh -p 2222 … login`.
3. **Hosted MCP (`--mcp`)** runs analysis (trends, forecasts) on the server's CPU for any caller,
   unauthenticated, with no rate limit (mcp_http.rs:6-9, :33). On a 2-core host this is a CPU DoS.
   **Recommend dropping `--mcp` for launch** (the local `modgrad mcp --url` covers our use), or
   rate-limiting it.
4. **Email rate limit behind podman, on `obs`**: `client_ip` trusts forwarded headers only from a
   loopback peer (obs `portal.rs:232-243`). Behind nginx on a podman network, every client becomes
   one IP, so the "10 / IP / hour" limit is global and one visitor can lock out everyone's
   sign-in. **This is fixed on product (2ca4e27, `local_proxy`).** Deploy from product, and port
   the fix to obs.
   The email limits are in-memory only and reset on restart (`Limits`, portal.rs:58). That is
   acceptable.
5. **No CSP and no HSTS on the app** (§2.3): add a CSP (the app is same-origin + wasm, so
   `script-src 'self' 'wasm-unsafe-eval'`, `frame-ancestors 'none'`) and HSTS (at haproxy).
6. **CORS**: no CORS layer anywhere (no tower-http cors). Browsers therefore cannot read the API
   cross-origin. That is correct for a same-origin app. Bearer-token scripts are unaffected.
   Keep it this way.
7. **Upload size**: 2 MiB server-side (axum default and `h3::MAX_BODY`), 4 MiB at nginx.
   Samples are clamped to ≤100 000 per read (v1.rs:612). There is no per-run or per-project size
   cap (see 1).
8. **Top-level boards**: `GET /api/v1/boards/<name>` with no `/` is unguarded (v1.rs:654-664).
   Only dev mode can write such boards; in prod, boards are `<project>/<name>` and guarded. Fine,
   but don't copy a dev `boards/` dir into prod.
9. `--dev` leftovers: none in the deploy. The index reports `"dev": false`. Make sure the local
   `--dev` server's data dir is **not** copied into the volume (it contains tokenless,
   unprotected runs).
10. Secrets: tokens are shown once and stored hashed; `.obs-auth.json` is 0600. Back it up
    encrypted.

## 4. Pointing `benchmarks/obs_feed.py` at the hosted app

Current behaviour (`benchmarks/obs_feed.py`):
* `MODGRAD_URL` defaults to http://127.0.0.1:8790 (:27). `MODGRAD_TOKEN` is an optional bearer
  (:28, :44-45).
* It posts `/api/v1/runs/<run>/log` and `/samples` (:41-47).
* The run id is `"<bench>/<stem>"` (:113). It sends `config` on the first post (:120-121), and
  keeps offsets in `~/.cache/modgrad-obs-feed.json` keyed by run id only (:29, :130-139).

Changes needed:
1. **Run ids vs project tokens.** A project token puts an id into its project **only when the id
   has no `/`** (`Auth::resolve`, auth.rs:686-691). `c1_rider_train/keep_h4…` is therefore read as
   project `c1_rider_train`, and the write is refused with 403 "this project token is for project
   …". Fix: add `MODGRAD_PROJECT` and post `run = f"{PROJECT}/{bench}/{stem}"`. Three segments is
   the maximum `valid_run_name` allows (state.rs:86-91). Bench names contain `_`, which run
   segments allow; owned **project** names must match `^[a-z0-9][a-z0-9-]{2,39}$`, so use e.g.
   `modgrad-bench`. Then fix the dashboard filters and boards that assume `project = bench`. The
   bench becomes the second segment, and is also in `config.bench`, which `config_of` already
   sets.
2. **State cache keyed by server.** Key `STATE` by URL (e.g.
   `~/.cache/modgrad-obs-feed.<sha(url)[:8]>.json`). Otherwise switching servers skips every line
   already sent to localhost and the hosted runs come up empty.
3. **Backfill**: re-import from `benchmarks/*/result_*.txt` with the new state file. Don't copy
   the dev server's `obs/runs`.
4. Token handling: `MODGRAD_URL=https://app.modgrad.com MODGRAD_TOKEN=obsp_… MODGRAD_PROJECT=modgrad-bench`.
   The token comes from `POST /api/v1/me/tokens {project, label, expires_days}`. Keep it in a 0600
   env file, never in the repo. The `follow` mode's remote side (bkk07) only reads files over
   ssh; the token stays on the feeding host.
5. Optional: handle HTTP 429/5xx with retry/backoff. Right now an `urlopen` error aborts the loop.

## 5. Dashboard gaps with our data (still open on obs-bench-boards 1ab3185)

1. **Legend truncation**: `table.legend td.name { max-width: 220px; text-overflow: ellipsis }`
   (obs/web/src/app.css:97). Our names (`c1_rider_train/keep_h4_s1200_tr2000_m64_chat_short_seed0`
   + arm/metric) lose exactly the distinguishing suffix. Fix: ellipsize in the middle, or strip
   the common prefix across legend rows, keeping the full name in `title`.
2. **"every panel: runs: …" line overflow**: `.bfilt` wraps between items (app.css:181), but one
   `runs:` matcher is a single `<code>` with the full `a|b|c|…` alternation (`CHIP_LABEL`,
   components/Panel.tsx:27-28; `BoardFilterLine`, views/BoardView.tsx:59-74). It has no
   `overflow-wrap`/`max-width`, so long run lists overflow horizontally. Fix: `overflow-wrap:
   anywhere` + max-height with expand, or summarise as "runs: 12 selected".
3. **Evals tab only reads `eval/<bench>/<metric>` metric rows** (logic/evals.ts:7-13,
   views/EvalsView.tsx:39). obs_feed writes evals into the **run summary** as
   `<arm>/<label>/<name>`, so the Evals tab is empty for all our benches. Fix either side: the feed
   also emits `eval/<label>/<arm>_<name>` rows at the final step, or Evals also reads summary keys
   (a configurable prefix/pattern). 1ab3185's board `summaries` partly covers this for K-curves.
4. **Across runs offers only numeric config**: `typeof v === 'number'` (views/CrossView.tsx:22,
   :25). Our configs are mostly strings (`experiment`, `store`, `bench`), and only seed/wticks/aux
   are numeric (obs_feed.py:99-110). Fix: categorical fields as an ordered category axis (heatmap
   rows), or let the feed parse more numerics from the stem (`h4`→heads=4, `m64`→mem=64,
   `s1200`, `tr2000`).
5. New from this read: obs-bench-boards' summaries depend on `match` being "planned in wasm"
   (1ab3185 message). Needs a check against hosted (prefixed) run ids once §4.1 changes them.

## 6. Ordered release checklist

### Decisions for the user (block the mechanical steps)
- **D1 Host**: keep the existing `DEPLOY_HOST` (2 cores, ~1 GB, behind haproxy), or move it (e.g.
  bkk07 / a quicnet ct)? Small RAM matters for `--mcp` and for growth.
- **D2 URL**: `app.modgrad.com` (needs D3 + haproxy cert + passkey rpId change), or keep the
  already-wired `modgrad.com/app`?
- **D3 DNS on Cloudflare**: proxied or DNS-only for `app`; whether the SSH door gets its own
  grey-cloud name.
- **D4 Public surface at launch**: anonymous projects (`--no-anon`?), SSH door (`--ssh`?), hosted
  MCP (`--mcp`?). Recommendation: all three **off** until quotas and rate limits exist.
- **D5 Bench data visibility**: private owned project (recommended) vs public.
- **D6 Email provider**: the existing Stalwart JMAP account (`--mail jmap`, From = JMAP_USER)
  vs another sender. Check SPF/DKIM for the From domain.
- **D7 Source of truth**: SDK `obs` branch or the modgrad.com repo for the obs crates (§1).
- **D8** Is modgrad.com/app already live? If yes, decide what happens to any accounts/projects
  already in `modgrad-app-data`.

### Mechanical steps (after the decisions)
1. Verify the current state of the last master deploy (Actions log, `/app/api/v1/auth/methods`).
2. SDK repo: fast-forward `obs` ← `obs-bench-boards`; port 2ca4e27 to `obs` (if D7 = SDK).
   Remove the merged obs-* worktrees and branches.
3. modgrad.com: branch `release/app` from `product`; apply 1ab3185 (applies cleanly).
4. Workflow: set the flags per D4 (drop `--ssh`/`-p 2222`/`--mcp`, add `--no-anon`); set
   `APP_PUBLIC_URL` per D2.
5. nginx: `app.modgrad.com` server block (or keep /app); security headers inside the app
   location; HSTS at haproxy.
6. Site: update header links (`src/data/site.ts`, `src/components/Header.tsx`).
7. Backups: nightly volume export off-host; a restore test; a disk-usage alert.
8. Dashboard fixes §5.1–5.4 (at least the legend and filter-line overflow, the cheap CSS ones).
9. obs_feed.py: `MODGRAD_PROJECT` prefix, per-URL state file, retry.
10. User actions: Cloudflare DNS record (D3); haproxy route + cert (operator); merge
    `release/app` → master (triggers the deploy).
11. After deploy: sign in (email + passkey), create private `modgrad-bench`, mint a token,
    backfill with obs_feed; check from a signed-out browser that `/api/index`,
    `/api/v1/runs/modgrad-bench/...` and `/api/v1/stream` return nothing private.
12. Later, before opening sign-ups widely: per-IP limit on `POST /api/v1/projects`, per-project
    quotas, retention for expired anon data, MCP rate limits. Then re-enable D4 features.

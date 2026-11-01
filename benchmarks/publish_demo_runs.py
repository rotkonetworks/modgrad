#!/usr/bin/env python3
"""Turn the training logs behind the modgrad.com demos into tracker runs.

  python3 -I benchmarks/publish_demo_runs.py                      # dry run: print what would be sent
  python3 -I benchmarks/publish_demo_runs.py --post --server URL \
      --token magnus=obsp_... --token maze=obsp_... --token neurons=obsp_...

One project per demo (the token decides which; a project token writes run ids
"<project>/<name>"). Rows go to POST /api/v1/runs/<name>/log as an envelope
{rows, config, summary, finish} (crates/modgrad-obs-server/src/v1_api.txt in the
modgrad.com repo). Idempotent: rows merge by step, last write wins; config and
summary are replaced. Without --post nothing is sent. Without a token for a demo,
that demo is skipped (dev servers started with --dev take tokenless writes:
--token maze=dev).

Sources (paths default to this machine's layout; override with --root/--data/--site):
  magnus   data/lichess/m3c/{train.log,train.json}, .../seed1/, .../gameonly/   (M3c encoder)
  maze     runs/maze_spatial_s2/S2_spatial_11_s{0,1,2}.log                       (S2 spatial CTM)
  neurons  benchmarks/t_growth2/seed{0,1,2}/{bc.log,bc.json}                     (T-growth2 chess CTM)
Summaries carry the numbers each demo page shows, read from the site's committed
measured.json files (src/demos/<demo>/data/measured.json).
"""
import argparse, json, re, sys, urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent), help="SDK checkout (runs/, benchmarks/)")
ap.add_argument("--data", default="/steam/rotko/modgrad/data/lichess/m3c", help="M3c outputs (git-ignored)")
ap.add_argument("--maze-runs", default=None, help="dir with the S2 logs (default ROOT/runs/maze_spatial_s2)")
ap.add_argument("--tgrowth", default="/steam/rotko/modgrad/benchmarks/t_growth2", help="T-growth2 run dirs")
ap.add_argument("--site", default="/home/alice/.claude/jobs/22be569c/tmp/site-master", help="modgrad.com checkout (measured.json)")
ap.add_argument("--server", default="http://127.0.0.1:8794")
ap.add_argument("--token", action="append", default=[], help="DEMO=TOKEN (DEMO in magnus, maze, neurons); TOKEN 'dev' = no auth")
ap.add_argument("--post", action="store_true", help="actually send (default: dry run)")
a = ap.parse_args()
root = Path(a.root)
maze_runs = Path(a.maze_runs) if a.maze_runs else root / "runs/maze_spatial_s2"
tokens = dict(t.split("=", 1) for t in a.token)

def measured(demo):
    p = Path(a.site) / f"src/demos/{demo}/data/measured.json"
    return json.loads(p.read_text()) if p.exists() else {}

def parse_cfg(s):
    """`Name { a: 1, b: [2, 3], c: "x" }` (Rust Debug) -> dict of the scalar fields."""
    out = {}
    for k, v in re.findall(r"(\w+): (\[[^\]]*\]|\"[^\"]*\"|[^,}]+)", s):
        v = v.strip()
        try:
            out[k] = json.loads(v)
        except ValueError:
            out[k] = v
    return out

# ---------------------------------------------------------------- magnus (M3c encoder)
def m3c_run(dirpath, name, note):
    log = Path(dirpath) / "train.log"
    meta = json.loads((Path(dirpath) / "train.json").read_text())
    rows = []
    for line in log.read_text().splitlines():
        m = re.match(r"step\s+(\d+)/\d+ loss ([0-9.]+) infonce ([0-9.]+) gnorm ([0-9.]+) \((\d+)s\)", line)
        if m:
            rows.append({"step": int(m[1]), "loss": float(m[2]), "infonce": float(m[3]), "gnorm": float(m[4]), "t": float(m[5])})
    cfg = parse_cfg(meta["cfg"]) | {"params": int(meta["params"]), "train_games": int(meta["train_games"]),
                                    "dev_games": int(meta["dev_games"]), "players": int(meta["players"]), "note": note}
    dev = meta["dev"] if isinstance(meta["dev"], dict) else {}
    summary = {"train_secs": float(meta["train_secs"])}
    for b, arms in dev.items():
        for arm, v in arms.items():
            for k in ("far_top1", "near_top1"):
                if k in v:
                    summary[f"dev/{b}/{arm}/{k}"] = v[k]
    return name, rows, cfg, summary

def magnus():
    runs = [m3c_run(a.data, "m3c-encoder-seed0", "the encoder /demos/magnus ships")]
    for sub, name, note in [("seed1", "m3c-encoder-seed1", "second training seed (carlsen-test.md 12.1)"),
                            ("gameonly", "m3c-encoder-gameonly", "control: same-game positives only")]:
        if (Path(a.data) / sub / "train.log").exists():
            runs.append(m3c_run(Path(a.data) / sub, name, note))
    m = measured("magnus")
    if m:
        r = m["results"]
        s = runs[0][3]
        for kind in ("near", "far"):
            for arm in ("learned", "raw", "sketch"):
                s[f"demo/{kind}/{arm}/right_game"] = r[kind]["arms"][arm]["right_game"]
    return runs

# ---------------------------------------------------------------- maze (S2)
def maze():
    m = measured("maze")
    runs = []
    for seed in (0, 1, 2):
        log = maze_runs / f"S2_spatial_11_s{seed}.log"
        if not log.exists():
            continue
        text = log.read_text().splitlines()
        cfg = parse_cfg(text[0]) | {"seed": seed}
        rows, summary = [], {}
        for line in text:
            mm = re.match(r"step (\d+) loss ([0-9.]+) gnorm ([0-9.]+) lr ([0-9.e+-]+) \| 11s solve ([0-9.]+) exact ([0-9.]+) t\d+ 17s solve ([0-9.]+) exact ([0-9.]+) .*\| (\d+)s", line)
            if mm:
                rows.append({"step": int(mm[1]), "loss": float(mm[2]), "gnorm": float(mm[3]), "lr": float(mm[4]),
                             "probe/11s/solve": float(mm[5]), "probe/11s/exact": float(mm[6]),
                             "probe/17s/solve": float(mm[7]), "probe/17s/exact": float(mm[8]), "t": float(mm[9])})
            fm = re.match(r"FINAL (\w+): (.*)", line)
            if fm:
                for t, solve, exact in re.findall(r"T(\d+) solve ([0-9.]+) exact ([0-9.]+)", fm[2]):
                    summary[f"eval/{fm[1]}/T{t}/solve"] = float(solve)
                    summary[f"eval/{fm[1]}/T{t}/exact"] = float(exact)
            pm = re.match(r"params (\d+)", line)
            if pm:
                cfg["params"] = int(pm[1])
        if m and seed == 1:
            cfg["note"] = "the checkpoint /demos/maze ships"
            for name, s in m["sets"].items():
                for t, v in s["solve"].items():
                    summary[f"demo/{name}/T{t}/solve"] = v
        runs.append((f"s2-spatial-seed{seed}", rows, cfg, summary))
    return runs

# ---------------------------------------------------------------- neurons (T-growth2 bc)
def neurons():
    m = measured("neurons")
    runs = []
    for seed in (0, 1, 2):
        d = Path(a.tgrowth) / f"seed{seed}"
        if not (d / "bc.log").exists():
            continue
        rows = {}
        for line in (d / "bc.log").read_text().splitlines():
            mm = re.match(r"bc: step (\d+)/\d+ loss_ema ([0-9.]+) \((\d+)s\)", line)
            if mm:
                rows.setdefault(int(mm[1]), {})["loss_ema"] = float(mm[2])
                rows[int(mm[1])]["t"] = float(mm[3])
            cm = re.match(r"bc: checkpoint step (\d+) eval_match@8 ([0-9.]+)", line)
            if cm:
                rows.setdefault(int(cm[1]), {})["eval/match_at_8"] = float(cm[2])
        bc = json.loads((d / "bc.json").read_text())
        cfg = {k: bc[k] for k in ("games", "eval_games", "steps", "batch", "k", "size", "seed") if k in bc}
        summary = {"match_chance": bc["match_chance"], "loss_first": bc["loss_first"], "loss_ema": bc["loss_ema"]}
        for t, v in enumerate(bc["match_by_tick"], 1):
            summary[f"match_by_tick/{t}"] = v
        if m and seed == 0:
            cfg["note"] = "the run /demos/neurons shows"
            summary["demo/near_miss_pass"] = sum(c["pass"] for c in m["cards"])
            summary["demo/cards"] = len(m["cards"])
        runs.append((f"t-growth2-bc-seed{seed}", [dict(step=s, **r) for s, r in sorted(rows.items())], cfg, summary))
    return runs

def post(url, body, token):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), method="POST", headers={"Content-Type": "application/json"})
    if token and token != "dev":
        req.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

for demo, build in [("magnus", magnus), ("maze", maze), ("neurons", neurons)]:
    runs = build()
    for name, rows, cfg, summary in runs:
        print(f"{demo:8s} {name:24s} {len(rows):5d} rows  config {len(cfg)} keys  summary {len(summary)} keys")
        if not a.post:
            continue
        if demo not in tokens:
            print(f"         skipped: no --token {demo}=...")
            continue
        url = f"{a.server.rstrip('/')}/api/v1/runs/{name}/log"
        for i in range(0, len(rows), 2000):  # bounded bodies
            last = i + 2000 >= len(rows)
            body = {"rows": rows[i:i + 2000]}
            if last:
                body |= {"config": cfg, "summary": summary, "finish": {"exit_code": 0}}
            r = post(url, body, tokens[demo])
        if not rows:
            r = post(url, {"rows": [], "config": cfg, "summary": summary, "finish": {"exit_code": 0}}, tokens[demo])
        print(f"         -> {r.get('run')} {r.get('dashboard')}")
if not a.post:
    print("dry run: nothing sent (--post to send)")

#!/usr/bin/env python3
"""Feed bench result files (benchmarks/<bench>/result_*.txt) into a modgrad-obs server.

Each result file becomes one run, id "<bench>/<stem>" (stem = file name less
"result_" and ".txt"). Training lines ("[ARM] step N: loss X [link Y] | Zs/step")
become rows keyed "<arm>/<name>"; eval lines ("ARM label: K1 a  K2 b ...",
"ARM label  value | label  value") go to the run summary keyed
"<arm>/<label>/<name>". Only lines not yet sent are posted (offsets kept in
~/.cache/modgrad-obs-feed.json), so re-running is cheap and safe.

  obs_feed.py import <result files...>
  obs_feed.py follow <ssh host> <remote benchmarks dir> [--every 60]
      pulls new lines from a remote box over ssh, e.g.
      follow bkk07 "pct exec 977 -- sh -c 'cd /root/modgrad-runs/benchmarks && {cmd}'"
  obs_feed.py record <run id> <record.jsonl> [--extras]
      a C28_RECORD file: each question's pointer attention [ticks x entries]
      becomes the tensor array "att_tick/<arm>/<group>_e<ep>_q<q>_h<hop1>to<hop2>"
      (step 0; the Arrays view draws it as a tick x entry heatmap), and the
      summary gets ".../hop1", ".../hop2", ".../top" (last tick) and
      ".../hit" (top == hop2). --extras also posts per-tick certainty and
      reader z norm as 1-D arrays "cert_tick/..." and "znorm_tick/...".

Server: $MODGRAD_URL (default http://127.0.0.1:8790), token $MODGRAD_TOKEN if set.
"""
import json, os, re, subprocess, sys, time, urllib.request

URL = os.environ.get("MODGRAD_URL", "http://127.0.0.1:8790").rstrip("/")
TOKEN = os.environ.get("MODGRAD_TOKEN")
STATE = os.path.expanduser("~/.cache/modgrad-obs-feed.json")

SAMPLE = re.compile(r"^SAMPLE (\d+)(?: (\w+))?: (.*)$")
TRAIN = re.compile(r"^(?:(\S+)\s+)?step (\d+):\s*(.*)$")
PAIR = re.compile(r"(\S.*?)\s+(-?\d+\.\d+|-?\d+(?:\.\d+)?e-?\d+)(?=\s|$)")


def snake(s):
    s = s.replace("@", "at").replace("λ", "lambda").replace("=", "_")
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def post(run, body, kind="log"):
    req = urllib.request.Request(f"{URL}/api/v1/runs/{run}/{kind}", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    if TOKEN:
        req.add_header("Authorization", f"Bearer {TOKEN}")
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def parse(lines, step=0):
    """-> (rows, summary, events, samples, last step) for these lines.
    `step` is the last step seen before them (samples are logged at it)."""
    rows, summary, events, samples = {}, {}, [], []
    for line in lines:
        line = line.rstrip("\n")
        if not line.strip():
            continue
        m = SAMPLE.match(line)
        if m:
            # "SAMPLE 3 hint: <prompt + continuation>" (\n escaped)
            samples.append({"step": step, "key": m.group(2) or "default", "prompt": f"#{m.group(1)}",
                            "completion": m.group(3).replace("\\n", "\n")})
            continue
        m = TRAIN.match(line)
        if m:
            arm, step, rest = m.group(1), int(m.group(2)), m.group(3)
            row = rows.setdefault(step, {"step": step})
            pre = f"{snake(arm)}/" if arm else ""
            for seg in rest.split("|"):
                seg = seg.strip()
                sp = re.search(r"(-?[\d.]+)s/step", seg)
                if sp:
                    row[f"{pre}s_per_step"] = float(sp.group(1))
                    seg = seg.replace(sp.group(0), "")
                seg = seg.replace("tok/s", "tok_per_s")
                for k, v in re.findall(r"([A-Za-z_][\w]*)\s+(-?[\d.]+(?:e-?\d+)?)", seg):
                    row[f"{pre}{snake(k)}"] = float(v)
            continue
        head, _, rest = line.partition(" ")
        pairs = []
        if ":" in rest and re.search(r"\bK\d+ ", rest.split(":", 1)[1]):
            label, vals = rest.split(":", 1)
            pairs = [(f"{label}/{k}", v) for k, v in PAIR.findall(vals.strip())]
        else:
            for seg in rest.split("|"):
                pairs += PAIR.findall(seg.strip())
            # "top=hop1 all 8.0 | hop1 first 8.7": later labels share the
            # first label's stem ("top=hop1"), or keys from two lines collide.
            stem = pairs[0][0].rsplit(" ", 1)[0] if pairs and " " in pairs[0][0] else ""
            pairs = [(k if i == 0 or not stem else f"{stem} {k}", v) for i, (k, v) in enumerate(pairs)]
        if pairs and re.match(r"^[A-Za-z]\w*$", head):
            for k, v in pairs:
                summary["/".join(snake(p) for p in [head, *k.split("/")])] = float(v)
        else:
            events.append(line)
    return [rows[s] for s in sorted(rows)], summary, events, samples, step


def config_of(bench, stem):
    cfg = {"bench": bench, "experiment": stem.split("_")[0]}
    for k, pat in [("seed", r"seed(\d+)"), ("wticks", r"wt(\d+)"), ("aux", r"aux([\d.]+)")]:
        m = re.search(pat, stem)
        if m:
            cfg[k] = float(m.group(1))
    m = re.search(r"_(raw|iso|seq|frozen|ctx)_", f"_{stem}_")
    if m:
        cfg["store"] = m.group(1)
    return cfg


def feed(bench, name, text, state):
    stem = name[len("result_"):-len(".txt")]
    run = f"{bench}/{stem}"
    lines = text.splitlines()
    done = state.get(run, 0)
    if len(lines) <= done:
        return 0
    rows, summary, events, samples, step = parse(lines[done:], state.get(f"{run}#step", 0))
    body = {"rows": rows, "summary": summary, "events": events}
    if done == 0:
        body["config"] = config_of(bench, stem)
    post(run, body)
    if samples:
        post(run, {"samples": samples}, "samples")
    state[run] = len(lines)
    state[f"{run}#step"] = step
    return len(lines) - done


def load_state():
    try:
        return json.load(open(STATE))
    except (OSError, ValueError):
        return {}


def save_state(state):
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump(state, open(STATE, "w"), indent=0)


def record(run, path, extras):
    """Post a C28_RECORD file's per-question attention as tensor arrays."""
    row, summary = {"step": 0}, {}
    tensor = lambda rows: {"tensor": {"shape": [len(rows), len(rows[0])], "data": [x for r in rows for x in r]}}
    vector = lambda xs: {"tensor": {"shape": [len(xs)], "data": xs}}
    n = 0
    for line in open(path):
        if not line.strip():
            continue
        r = json.loads(line)
        name = f"{r['arm']}/{r['group']}_e{r['episode']}_q{r['q']}"
        row[f"att_tick/{name}_h{r['hop1']}to{r['hop2']}"] = tensor(r["scores"])
        if extras:
            row[f"cert_tick/{name}"] = vector(r["certainty"])
            row[f"znorm_tick/{name}"] = vector(r["z_norm"])
        top = r["top"][-1]
        summary.update({f"rec/{name}/hop1": r["hop1"], f"rec/{name}/hop2": r["hop2"],
                        f"rec/{name}/top": top, f"rec/{name}/hit": int(top == r["hop2"])})
        n += 1
    out = post(run, {"rows": [row], "summary": summary})
    print(f"{run}: {n} questions -> {out.get('dashboard', '')}{' ignored ' + str(out['ignored']) if out.get('ignored') else ''}")


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    if sys.argv[1] == "record" and len(sys.argv) >= 4:
        return record(sys.argv[2], sys.argv[3], "--extras" in sys.argv)
    state = load_state()
    if sys.argv[1] == "import":
        for path in sys.argv[2:]:
            path = os.path.abspath(path)
            n = feed(os.path.basename(os.path.dirname(path)), os.path.basename(path), open(path).read(), state)
            print(f"{path}: {n} new lines")
        save_state(state)
    elif sys.argv[1] == "follow":
        host, wrap = sys.argv[2], sys.argv[3]
        every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 60
        # One tar of every result file per poll; result files are small.
        cmd = wrap.format(cmd="tar cf - */result_*.txt")
        while True:
            try:
                tar = subprocess.run(["ssh", host, cmd], capture_output=True, timeout=120).stdout
                import io, tarfile
                with tarfile.open(fileobj=io.BytesIO(tar)) as tf:
                    for m in tf.getmembers():
                        bench, name = m.name.split("/", 1)
                        try:
                            n = feed(bench, name, tf.extractfile(m).read().decode(errors="replace"), state)
                        except Exception as e:  # one bad file must not stall the others
                            body = e.read()[:200] if hasattr(e, "read") else b""
                            print(f"{time.strftime('%H:%M')} {bench}/{name}: failed: {e} {body!r}", flush=True)
                            continue
                        if n:
                            print(f"{time.strftime('%H:%M')} {bench}/{name}: +{n}", flush=True)
                save_state(state)
            except Exception as e:  # keep following through ssh/network hiccups
                print(f"{time.strftime('%H:%M')} poll failed: {e}", flush=True)
            time.sleep(every)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""KEY-1 scorer: python3 primary_key1.py DIR   (DIR holds rows.jsonl, selection.json, summary.json)."""
import sys, json, math
from collections import defaultdict

D = sys.argv[1].rstrip("/")
rows = [json.loads(l) for l in open(D + "/rows.jsonl")]
ARMS = ["ORACLE-ID", "WORD", "LATENT", "LATENT+BIND", "LATENT+BIND-TRUE"]
STREAMS = ["control", "alias"]
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")

def se(xs):
    n = len(xs)
    if n < 2: return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)

def sel(arm=None, stream=None, domain=None):
    return [r for r in rows if (arm is None or r["arm"] == arm) and (stream is None or r["stream"] == stream) and (domain is None or r["domain"] == domain)]

def pooled(rs, k):
    e = sum(r[k + "_exact"] for r in rs); n = sum(r[k + "_n"] for r in rs)
    return 100 * e / n if n else float("nan")

def per_unit(arm, stream, domain=None, key="combined", scale=100.0):
    """unit -> value, the learned-gate arm averaged over its gate seeds."""
    d = defaultdict(list)
    for r in sel(arm, stream, domain):
        if key == "combined": v = scale * r["combined"]
        elif key in ("now", "past"):
            if not r[key + "_n"]: continue
            v = 100 * r[key + "_exact"] / r[key + "_n"]
        else: v = r[key]
        d[r["unit"]].append(v)
    return {u: mean(v) for u, v in d.items()}

def cell(arm, stream, domain=None):
    return tuple(mean(list(per_unit(arm, stream, domain, k).values())) for k in ("combined", "now", "past"))

print("== (a) VALIDITY ==")
for st in STREAMS:
    o = sel("ORACLE-ID", st)
    print(f"ORACLE-ID {st}: pooled NOW {pooled(o,'now'):.1f}  PAST {pooled(o,'past'):.1f}   (must be 100 / 100)")
w = sel("WORD", "control")
print(f"WORD control: pooled NOW {pooled(w,'now'):.1f}  PAST {pooled(w,'past'):.1f}   (must be 100 / 100)")

def table(domain=None):
    print("arm                 stream    combined    NOW    PAST   | addresses  entities  false_merges  splits")
    for a in ARMS:
        for st in STREAMS:
            if not sel(a, st, domain): continue
            c, n, p = cell(a, st, domain)
            ex = [mean(list(per_unit(a, st, domain, k, 1).values())) for k in ("addresses_opened", "true_entities_mentioned", "false_merges", "splits")]
            print(f"{a:<19} {st:<8} {c:8.1f} {n:7.1f} {p:7.1f}   | {ex[0]:8.1f} {ex[1]:9.1f} {ex[2]:12.2f} {ex[3]:8.2f}")

print("\n== (b) TABLES  (percent, mean per unit; LATENT+BIND over gate seeds 0/1/2) ==")
table()
for dom in ["PEOPLE", "INVENTORY"]:
    print(f"\n-- by domain: {dom} --")
    table(dom)

print("\n== (c) PRIMARY: alias stream, combined ==")
lb = per_unit("LATENT+BIND", "alias"); wd = per_unit("WORD", "alias")
diffs = [lb[u] - wd[u] for u in lb if u in wd]
L = mean(list(lb.values())); d = mean(diffs); s = se(diffs)
print(f"LATENT+BIND {L:.1f}  WORD {mean(list(wd.values())):.1f}  diff {d:+.2f} points, s.e. {s:.2f}, n={len(diffs)} units (gate seeds averaged per unit)")
if L >= 80 and d >= 20 and d > 2 * s: v = "SYNAPTIC ADDRESSING CARRIES ALIASES"
elif d < 10: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v)
for k in range(3):
    xs = [100 * r["combined"] for r in sel("LATENT+BIND", "alias") if r["gate_seed"] == k]
    print(f"  gate seed {k}: {mean(xs):.1f}")

print("\n== (d) SECOND: control stream, LATENT combined ==")
lc = mean(list(per_unit("LATENT", "control").values()))
print(f"LATENT {lc:.1f}")
print("VERDICT:", "SOFT ADDRESSING IS SAFE" if lc >= 95 else "NOT SAFE" if lc < 85 else "BETWEEN")

print("\n== (e) SELECTION and BIND GATE ==")
sj = json.load(open(D + "/selection.json"))
print("layer (block index)   AUROC    tau   balanced acc")
for l in sj["layers"]:
    print(f"  {l['layer']:>3}              {l['auroc']:.4f}   {l['tau']:>3}   {l['balanced_accuracy']:.4f}")
f = sj["final_centring"]
print(f"chosen layer {sj['chosen_layer']}; with the final centring: AUROC {f['auroc']:.4f}, tau {sj['tau']}, balanced accuracy {f['balanced_accuracy']:.4f} (TPR {f['tpr']:.3f}, TNR {f['tnr']:.3f})")
sm = json.load(open(D + "/summary.json"))
g = sm["gate"]
for split in ("train", "test"):
    for s_, x in enumerate(g[split]):
        print(f"bind gate seed {s_} {split}: precision {x['precision']:.3f} recall {x['recall']:.3f}  (tp {x['tp']} fp {x['fp']} fn {x['fn']})")
print("skipped writes:", sm["skipped_writes"])
print("control-stream false binds on Test per gate seed:", g["control_stream_test_false_binds"])

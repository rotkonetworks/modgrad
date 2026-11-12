#!/usr/bin/env python3
"""JOIN-1 scorer: python3 primary_join1.py DIR   (DIR holds rows.jsonl)."""
import sys, json, math
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1].rstrip("/") + "/rows.jsonl")]
ARMS = ["FIFO", "RANDOM", "SYM", "RL-DROP", "ORACLE-DROP"]
MS = [1.5, 2.0, 3.0]
mf = lambda r: float("inf") if r["m"] == "inf" else float(r["m"])
rate = lambda e, n: e / n if n else None
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
def se(xs):
    n = len(xs)
    if n < 2: return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)

def pooled(sel, k):
    e = sum(r[k + "_exact"] for r in sel); n = sum(r[k + "_n"] for r in sel)
    return 100 * e / n if n else float("nan")

# (a) validity
print("== (a) VALIDITY ==")
orc = [r for r in rows if r["write"] == "ORACLE-WRITE" and mf(r) == float("inf")]
print(f"ORACLE-WRITE m=inf pooled exact: NOW {pooled(orc,'now'):.1f}  PAST {pooled(orc,'past'):.1f}  (must be 100)")
per = []
for s in range(3):
    sel = [r for r in rows if r["write"] == f"SUP-S{s}" and mf(r) == float("inf")]
    per.append(pooled(sel, "past"))
    print(f"SUP-S{s} m=inf PAST pooled exact {per[-1]:.1f}")
print(f"SUP m=inf PAST pooled exact, mean over seeds {mean(per):.1f}  (EP-1c: 85.6 within 0.2)")

def cell(sel):
    """mean per-unit combined / NOW / PAST rate (percent); sel rows are one (unit,policy) each."""
    c = [100 * r["combined"] for r in sel]
    nw = [100 * r["now_exact"] / r["now_n"] for r in sel if r["now_n"]]
    pa = [100 * r["past_exact"] / r["past_n"] for r in sel if r["past_n"]]
    return mean(c), mean(nw), mean(pa), len(sel)

def table(title, sel_fn):
    print(f"\n-- {title} --  (combined / NOW / PAST, percent, mean per unit)")
    inf = [r for r in rows if sel_fn(r) and mf(r) == float("inf")]
    print(f"{'m=inf (no drop)':<14}" + "  %5.1f / %5.1f / %5.1f" % cell(inf)[:3])
    for m in MS:
        line = f"m={m:<12}"
        for a in ARMS:
            sel = [r for r in rows if sel_fn(r) and mf(r) == m and r["drop"] == a]
            line += f" {a}: %5.1f/%5.1f/%5.1f |" % cell(sel)[:3]
        print(line)

print("\n== (b) TABLES ==")
sup = lambda r: r["write"].startswith("SUP")
orw = lambda r: r["write"] == "ORACLE-WRITE"
table("SUP-written (mean over write seeds; RL-DROP over 9 policies)", sup)
table("ORACLE-WRITE (RL-DROP over 3 CEM seeds)", orw)
for dom in ["PEOPLE", "INVENTORY"]:
    table(f"SUP-written, {dom}", lambda r, d=dom: sup(r) and r["domain"] == d)
    table(f"ORACLE-WRITE, {dom}", lambda r, d=dom: orw(r) and r["domain"] == d)

# paired comparison at m=2 on SUP chains
def unit_score(arm, m):
    d = defaultdict(list)
    for r in rows:
        if sup(r) and mf(r) == m and r["drop"] == arm: d[r["unit"] if False else (r["domain"], r["unit"])].append(100 * r["combined"])
    return {k: mean(v) for k, v in d.items()}

def paired(a, b, m=2.0):
    A, B = unit_score(a, m), unit_score(b, m)
    diffs = [A[k] - B[k] for k in A if k in B]
    return mean(diffs), se(diffs), len(diffs)

print("\n== (c) PRIMARY: RL-DROP - FIFO, combined, SUP chains, m=2, paired by unit ==")
d, s, n = paired("RL-DROP", "FIFO")
print(f"diff {d:+.2f} points, s.e. {s:.2f}, n={n} units, d/s.e. = {d/s if s else float('nan'):.1f}")
if d >= 5 and d > 2 * s: v = "REWARD-TRAINED RETENTION HOLDS ON THE JOINED STREAM"
elif d < 2: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v)

print("\n== (d) SECOND: RL-DROP - SYM, same measure ==")
d, s, n = paired("RL-DROP", "SYM")
print(f"diff {d:+.2f} points, s.e. {s:.2f}, n={n} units, d/s.e. = {d/s if s else float('nan'):.1f}")
if d >= 2 and d > 2 * s: v = "BEATS IT"
elif d >= -1: v = "MATCHES THE HAND RULE"
else: v = "BELOW THE HAND RULE"
print("VERDICT:", v)

print("\n== (e) share of the m=inf combined score kept (SUP-written; ORACLE-WRITE in brackets) ==")
def share(fn, a, m):
    inf = cell([r for r in rows if fn(r) and mf(r) == float("inf")])[0]
    return 100 * cell([r for r in rows if fn(r) and mf(r) == m and r["drop"] == a])[0] / inf
for m in MS:
    print(f"m={m}: " + " | ".join(f"{a} {share(sup,a,m):.1f}% [{share(orw,a,m):.1f}%]" for a in ARMS))
n_nopast = len({(r["domain"], r["unit"]) for r in rows if r["past_n"] == 0})
print(f"\nTest units with no PAST questions (scored on NOW alone): {n_nopast}")

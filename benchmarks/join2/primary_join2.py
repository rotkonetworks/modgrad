#!/usr/bin/env python3
"""JOIN-2 scorer: python3 primary_join2.py DIR   (DIR holds rows.jsonl)."""
import sys, json, math
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1].rstrip("/") + "/rows.jsonl")]
ARMS = ["FIFO", "SYM", "SYM-FELT", "RL-7", "RL-10", "ORACLE-DROP"]
MS = [1.5, 2.0, 3.0]
mf = lambda r: float("inf") if r["m"] == "inf" else float(r["m"])
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
def se(xs):
    n = len(xs)
    if n < 2: return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)

def pooled(sel, k):
    e = sum(r[k + "_exact"] for r in sel); n = sum(r[k + "_n"] for r in sel)
    return 100 * e / n if n else float("nan")

def per_unit(sel, k):
    v = [100 * r[k + "_exact"] / r[k + "_n"] for r in sel if r[k + "_n"]]
    return mean(v)

# (a) validity
print("== (a) VALIDITY ==")
orc = [r for r in rows if r["write"] == "ORACLE-WRITE" and mf(r) == float("inf")]
print(f"ORACLE-WRITE m=inf pooled exact: NOW {pooled(orc,'now'):.1f}  PAST {pooled(orc,'past'):.1f}  FELT {pooled(orc,'felt'):.1f}  (must be 100)")
inf_sup = [r for r in rows if r["write"].startswith("SUP") and mf(r) == float("inf")]
print(f"SUP m=inf mean per unit: NOW {per_unit(inf_sup,'now'):.1f}  PAST {per_unit(inf_sup,'past'):.1f}  FELT {per_unit(inf_sup,'felt'):.1f}"
      "   (JOIN-1: 92.1 / 87.0, within 3)")

def cell(sel):
    """mean per-unit combined / NOW / PAST / FELT rate (percent)."""
    c = [100 * r["combined"] for r in sel]
    return mean(c), per_unit(sel, "now"), per_unit(sel, "past"), per_unit(sel, "felt")

def table(title, sel_fn):
    print(f"\n-- {title} --  (combined / NOW / PAST / FELT, percent, mean per unit)")
    inf = [r for r in rows if sel_fn(r) and mf(r) == float("inf")]
    print(f"{'m=inf (no drop)':<16}" + "  %5.1f / %5.1f / %5.1f / %5.1f" % cell(inf))
    for m in MS:
        print(f"m={m}")
        for a in ARMS:
            sel = [r for r in rows if sel_fn(r) and mf(r) == m and r["drop"] == a]
            print(f"   {a:<12} %5.1f / %5.1f / %5.1f / %5.1f" % cell(sel))

print("\n== (b) TABLES ==")
sup = lambda r: r["write"].startswith("SUP")
orw = lambda r: r["write"] == "ORACLE-WRITE"
table("SUP-written (mean over write seeds; RL arms over 9 policies)", sup)
table("ORACLE-WRITE (RL arms over 3 CEM seeds)", orw)
for dom in ["PEOPLE", "INVENTORY"]:
    table(f"SUP-written, {dom}", lambda r, d=dom: sup(r) and r["domain"] == d)
    table(f"ORACLE-WRITE, {dom}", lambda r, d=dom: orw(r) and r["domain"] == d)

def unit_score(arm, m):
    d = defaultdict(list)
    for r in rows:
        if sup(r) and mf(r) == m and r["drop"] == arm: d[(r["domain"], r["unit"])].append(100 * r["combined"])
    return {k: mean(v) for k, v in d.items()}

def paired(a, b, m=2.0):
    A, B = unit_score(a, m), unit_score(b, m)
    diffs = [A[k] - B[k] for k in A if k in B]
    return mean(diffs), se(diffs), len(diffs)

print("\n== (c) PRIMARY: RL-10 - RL-7, combined, SUP chains, m=2, per unit (mean over 9 policies each), paired by unit ==")
d, s, n = paired("RL-10", "RL-7")
print(f"diff {d:+.2f} points, s.e. {s:.2f}, n={n} units, d/s.e. = {d/s if s else float('nan'):.1f}")
if d >= 3 and d > 2 * s: v = "THE FEELING TAG EARNS ITS PLACE IN RETENTION"
elif d < 1: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v)

print("\n== (d) SECOND: RL-10 - SYM-FELT, same measure ==")
d, s, n = paired("RL-10", "SYM-FELT")
print(f"diff {d:+.2f} points, s.e. {s:.2f}, n={n} units, d/s.e. = {d/s if s else float('nan'):.1f}")
if d >= 2 and d > 2 * s: v = "BEATS IT"
elif d >= -1: v = "MATCHES THE HAND RULE"
else: v = "BELOW THE HAND RULE"
print("VERDICT:", v)

print("\n== (e) THIRD (cost, no verdict): RL-10 NOW / PAST at m=2, SUP chains ==")
sel = [r for r in rows if sup(r) and mf(r) == 2.0 and r["drop"] == "RL-10"]
print(f"RL-10 NOW {per_unit(sel,'now'):.1f}  PAST {per_unit(sel,'past'):.1f}   (JOIN-1 RL-DROP: 92.1 / 82.3)")
n_nopast = len({(r["domain"], r["unit"]) for r in rows if r["past_n"] == 0})
n_nofelt = len({(r["domain"], r["unit"]) for r in rows if r["felt_n"] == 0})
print(f"\nTest units with no PAST questions: {n_nopast}; with no FELT questions: {n_nofelt}")

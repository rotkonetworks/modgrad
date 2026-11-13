#!/usr/bin/env python3
"""ENT-1 scorer: python3 primary_ent1.py DIR   (DIR holds rows.jsonl, summary.json)."""
import sys, json, math, os
from collections import defaultdict

D = sys.argv[1].rstrip("/")
rows = [json.loads(l) for l in open(D + "/rows.jsonl")]
DROPS = ["FIFO", "SYM", "RL-DROP", "ORACLE-DROP"]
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

def cell(sel):
    """mean per-unit combined / NOW / PAST (percent); each row is one (unit, policy)."""
    c = [100 * r["combined"] for r in sel]
    nw = [100 * r["now_exact"] / r["now_n"] for r in sel if r["now_n"]]
    pa = [100 * r["past_exact"] / r["past_n"] for r in sel if r["past_n"]]
    return mean(c), mean(nw), mean(pa)

def sel(arm=None, names=None, m=None, drop=None, domain=None):
    return [r for r in rows if (arm is None or r["arm"] == arm) and (names is None or r["names"] == names)
            and (m is None or mf(r) == m) and (drop is None or r["drop"] == drop) and (domain is None or r["domain"] == domain)]

print("== (a) VALIDITY ==")
orc = sel("ORACLE-WRITE", "renamed", float("inf"))
print(f"ORACLE-WRITE m=inf pooled exact (renamed Test): NOW {pooled(orc,'now'):.1f}  PAST {pooled(orc,'past'):.1f}  (must be 100 / 100)")
g = sel("GIVEN-LIST", "original", float("inf"))
c, n, p = cell(g)
print(f"GIVEN-LIST original names m=inf, mean per unit: NOW {n:.1f}  PAST {p:.1f}   next to JOIN-1: 92.1 / 87.0, within 0.5")
print(f"  differences: NOW {n-92.1:+.1f}  PAST {p-87.0:+.1f}  -> {'OK' if abs(n-92.1) <= 0.5 and abs(p-87.0) <= 0.5 else 'OUTSIDE 0.5'}")

print("\n== (b) TABLES ==  (combined / NOW / PAST, percent, mean per unit; learned arms over write seeds and CEM seeds)")
CELLS = [("ORACLE-WRITE", "renamed"), ("GIVEN-LIST", "original"), ("GIVEN-LIST", "renamed"), ("DISCOVERED", "renamed")]
def table(domain=None):
    for arm, names in CELLS:
        print(f"-- {arm} / {names}" + (f" / {domain}" if domain else ""))
        s = sel(arm, names, float("inf"), domain=domain)
        print(f"   m=inf (no drop)  %5.1f / %5.1f / %5.1f" % cell(s))
        for m in MS:
            line = f"   m={m:<4}         "
            for d in DROPS:
                s = sel(arm, names, m, d, domain)
                if s: line += f" {d}: %5.1f/%5.1f/%5.1f |" % cell(s)
            print(line)
table()
for dom in ["PEOPLE", "INVENTORY"]:
    print(f"\n-- by domain: {dom} --")
    table(dom)

def unit_scores(arm, names, m, drop):
    d = defaultdict(list)
    for r in sel(arm, names, m, drop): d[r["unit"]].append(100 * r["combined"])
    return {k: mean(v) for k, v in d.items()}

def paired(a, b):
    A, B = a, b
    diffs = [A[k] - B[k] for k in A if k in B]
    return mean(diffs), se(diffs), len(diffs)

print("\n== (c) PRIMARY: DISCOVERED - GIVEN-LIST, combined, RL-DROP, m=2, renamed Test, paired by unit ==")
dv = unit_scores("DISCOVERED", "renamed", 2.0, "RL-DROP"); gv = unit_scores("GIVEN-LIST", "renamed", 2.0, "RL-DROP")
d, s, n = paired(dv, gv)
print(f"DISCOVERED {mean(list(dv.values())):.1f}  GIVEN-LIST {mean(list(gv.values())):.1f}  diff {d:+.2f} points, s.e. {s:.2f}, n={n} units (each unit averaged over the 9 policies)")
if d >= -5: v = "THE ENTITY LIST IS NOT NEEDED"
elif d <= -15: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v)

print("\n== (d) GIVEN-LIST renamed - original, combined, RL-DROP, m=2 (what new names cost) ==")
go = unit_scores("GIVEN-LIST", "original", 2.0, "RL-DROP")
d, s, n = paired(gv, go)
print(f"renamed {mean(list(gv.values())):.1f}  original {mean(list(go.values())):.1f}  diff {d:+.2f} points, s.e. {s:.2f}, n={n} units")

print("\n== (e) DISCOVERED write statistics on renamed Test (summary.json) ==")
sj = D + "/summary.json"
if os.path.exists(sj):
    S = json.load(open(sj))
    for st in S.get("discovered_test_write_stats_renamed", []):
        print(f"write seed {st['write_seed']}: total writes {st['total_writes']} ({st['writes_per_unit']:.1f}/unit), share under a non-entity word {100*st['share_non_entity_writes']:.1f}%, "
              f"spurious slots/unit {st['mean_spurious_slots_per_unit']:.2f}, recall {100*st['recall']:.1f}%, precision {100*st['precision']:.1f}%")
    for arm, o in S.get("train_candidates", {}).items():
        for dom, x in o.items():
            print(f"Train candidates {arm} {dom}: {x['candidates_per_unit']:.1f}/unit, positive share {100*x['positive_share']:.2f}%")
else:
    print("summary.json missing")
n_nopast = len({(r["domain"], r["unit"]) for r in rows if r["past_n"] == 0})
print(f"\nTest units with no PAST questions (scored on NOW alone): {n_nopast}")

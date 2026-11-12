#!/usr/bin/env python3
"""VAR-1 primary (docs/design/var1-phrasing-variety.md). Usage: python3 -I primary_var1.py VAR1_DIR HEBB1_DIR"""
import json, os, sys
V, H = sys.argv[1], sys.argv[2]
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None
levels = {0: [load(f"{H}/hebb-sparse_s{s}/summary.json") for s in range(3)],
          1: [load(f"{V}/l1_s{s}/summary.json") for s in range(3)],
          2: [load(f"{V}/l2_s{s}/summary.json") for s in range(3)]}
mean = lambda xs: sum(xs) / len(xs)
res = {}
for lv, runs in levels.items():
    runs = [r for r in runs if r]
    if not runs: print(f"level {lv}: no runs"); continue
    for r in runs: assert r.get("variety", 0) == lv and r["arm"] == "hebb-sparse" and r["steps"] == 20000, (lv, r.get("variety"))
    res[lv] = mean([r["m1_raw"] for r in runs])
    print(f"level {lv} ({len(runs)} seeds): TEST {res[lv]:.4f} (" + " ".join(f"{r['m1_raw']:.3f}" for r in runs) + ")"
          + "".join(f" | {t.upper()} {mean([r['m1_raw_'+t] for r in runs]):.4f}" for t in "abc")
          + f" | active {mean([r['active_frac'] for r in runs]):.3f} | train CE {mean([r['final_train_ce'] for r in runs]):.3f}")
    for tag, key in [("TEST", "attrs"), ("B", "attrs_b")]:
        print(f"   {tag} per attribute: " + " ".join(f"{k} {mean([r[key][k] for r in runs]):.3f}" for k in sorted(runs[0][key])))
if 2 in res and len([r for r in levels[2] if r]) == 3:
    m = res[2]
    verdict = "VARIETY CARRIES IT" if m >= 0.590 else ("NO" if m < 0.527 else "PARTLY")
    a2 = mean([r["m1_raw_a"] for r in levels[2]])
    print(f"PRIMARY level 2 TEST {m:.4f} (level 0 {res[0]:.4f}, {100*(m-res[0]):+.1f} points; bar 0.590, NO below 0.527) -> {verdict}")
    print(f"set A at level 2: {a2:.4f} ({'ok' if a2 >= 0.90 else 'BELOW 0.90: capacity caveat applies'})")

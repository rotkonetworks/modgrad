#!/usr/bin/env python3
"""VAR-1b primary. Usage: python3 -I primary_var1b.py VAR1_DIR"""
import json, math, sys
V = sys.argv[1]
old = [json.load(open(f"{V}/l2_s{s}/summary.json")) for s in range(3)]
new = [json.load(open(f"{V}/l2x3_s{s}/summary.json")) for s in range(3)]
for r in new: assert r["steps"] == 60000 and r["variety"] == 2 and r["arm"] == "hebb-sparse"
for r in old: assert r["steps"] == 20000 and r["variety"] == 2
mean = lambda x: sum(x) / len(x)
for tag, runs in (("20k", old), ("60k", new)):
    print(f"{tag}: TEST {mean([r['m1_raw'] for r in runs]):.4f} (" + " ".join(f"{r['m1_raw']:.3f}" for r in runs) + ")"
          + "".join(f" | {t.upper()} {mean([r['m1_raw_'+t] for r in runs]):.4f}" for t in "abc") + f" | train CE {mean([r['final_train_ce'] for r in runs]):.3f}")
    print("   TEST per attribute: " + " ".join(f"{k} {mean([r['attrs'][k] for r in runs]):.3f}" for k in sorted(runs[0]["attrs"])))
pw = lambda runs: [mean(x) for x in zip(*[r["per_world"] for r in runs])]
d = [a - b for a, b in zip(pw(new), pw(old))]
m = mean(d); se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
v = "LONGER HELPS" if m >= 0.03 and m > 2 * se else ("NO" if m < 0.01 else "INCONCLUSIVE")
print(f"PRIMARY 60k - 20k, TEST, paired by world: {100*m:+.1f} points (s.e. {100*se:.1f}, {len(d)} worlds) -> {v}")

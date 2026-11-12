"""RW-1 primary (rw1-routed-rows.md): M1 raw on JG-0's test worlds, ROWS − POOLED, mean over seeds, paired by world.
Usage: python3 -I primary_rw1.py DIR  (DIR holds {arm}_s{seed}/summary.json)"""
import json, sys, math
D = sys.argv[1]
R = {a: [json.load(open(f"{D}/{a}_s{s}/summary.json")) for s in range(3)] for a in ("bag", "pooled", "rows")}
mean = lambda a, k: sum(r[k] for r in R[a]) / 3
for a in R:
    at = {k: sum(r["attrs"][k] for r in R[a]) / 3 for k in R[a][0]["attrs"]}
    print(f"{a:7s} M1 {mean(a,'m1_raw'):.4f} (seeds {' '.join('%.3f' % r['m1_raw'] for r in R[a])}) | " + " ".join(f"{k} {v:.3f}" for k, v in at.items()) + f" | separated {mean(a,'separated'):.3f} | params {R[a][0]['params']}")
pw = lambda a: [sum(r["per_world"][i] for r in R[a]) / 3 for i in range(len(R[a][0]["per_world"]))]
def paired(x, y):
    d = [p - q for p, q in zip(x, y)]; n = len(d); md = sum(d) / n
    return md, math.sqrt(sum((v - md) ** 2 for v in d) / (n - 1)) / math.sqrt(n)
v = mean("rows", "m1_raw") - mean("bag", "m1_raw")
print(f"VALIDITY ROWS − BAG: {100*v:+.1f} points → {'valid' if v >= 0.20 else 'VOID'}")
md, se = paired(pw("rows"), pw("pooled"))
word = "ROWS BIND" if md >= 0.10 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY ROWS − POOLED, M1 raw: {100*md:+.1f} points (s.e. {100*se:.1f}) → {word if v >= 0.20 else 'VOID'}")

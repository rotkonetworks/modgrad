"""D10 primaries (chess-distill.md §D10): deep reward on the fresh val_test set,
SK1 − LIN and SK8 − SK1, mean over seeds, paired by position.
Policies: LIN-S{s}, SK1-S{s}, SK8-S{s}, SK8T1-S{s}. Usage: python3 -I primary_d10.py per_position_d10.jsonl"""
import json, sys, collections, math
DROP = 0.05
by = collections.defaultdict(dict)
for l in open(sys.argv[1]):
    r = json.loads(l); by[r["policy"]][r["i"]] = 1.0 if r["drop_deep"] < DROP else 0.0
n = len(by["RANDOM"])
for p in sorted(by): print(f"{p:12s} deep {sum(by[p].values())/n:.3f}")
def mean(prefix):
    ps = [p for p in by if p.startswith(prefix) and p[len(prefix):].isdigit()]; assert len(ps) == 3, ps
    return [sum(by[p][i] for p in ps) / 3 for i in range(n)]
def paired(a, b):
    d = [x - y for x, y in zip(a, b)]; md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
lin, k1, k8, k8t1 = mean("LIN-S"), mean("SK1-S"), mean("SK8-S"), mean("SK8T1-S")
def verdict(md, se, yes): return yes if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
md, se = paired(k1, lin)
print(f"PRIMARY 1 SKIP-K1 − LIN deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; LIN {sum(lin)/n:.3f}, SKIP-K1 {sum(k1)/n:.3f}) → {verdict(md, se, 'CTM ADDS')}")
md, se = paired(k8, k1)
print(f"PRIMARY 2 SKIP-K8 − SKIP-K1 deep reward (fresh): {md:+.3f} (s.e. {se:.3f}; SKIP-K8 {sum(k8)/n:.3f}) → {verdict(md, se, 'THINKING HELPS')}")
a, b = paired(k8, k8t1); print(f"  reported SKIP-K8 tick 8 − tick 1: {a:+.3f} (s.e. {b:.3f}; tick 1 {sum(k8t1)/n:.3f})")

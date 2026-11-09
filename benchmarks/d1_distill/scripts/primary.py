"""D1 primary (chess-distill.md): deep reward K8 − K1, mean over seeds,
paired by position; s.e. over positions. Usage: python3 -I primary.py per_position.jsonl"""
import json, sys, collections, math
DROP = 0.05
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(dict)
for r in rows: by[r["policy"]][r["i"]] = r
def rew(pol, key="drop_deep"): return [1.0 if by[pol][i][key] < DROP else 0.0 for i in sorted(by[pol])]
pols = sorted(by)
for p in pols:
    print(f"{p:14s} fast {sum(rew(p,'drop_fast'))/len(by[p]):.3f} deep {sum(rew(p))/len(by[p]):.3f}")
def arm(prefix): return [p for p in pols if p.startswith(prefix)]
k1, k8 = arm("K1-S"), arm("K8-S")
assert len(k1) == 3 and len(k8) == 3, (k1, k8)
n = len(by[k1[0]])
mean = lambda ps: [sum(rew(p)[i] for p in ps) / len(ps) for i in range(n)]
m1, m8 = mean(k1), mean(k8)
d = [a - b for a, b in zip(m8, m1)]
md = sum(d) / n
se = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
word = "THINKING HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY K8 − K1 deep reward: {md:+.3f} (s.e. {se:.3f}, {n} positions; K1 {sum(m1)/n:.3f}, K8 {sum(m8)/n:.3f}) → {word}")
k8t1 = arm("K8T1-S")
if k8t1:
    m = mean(k8t1); dd = [a - b for a, b in zip(m8, m)]; mdd = sum(dd) / n
    sed = math.sqrt(sum((x - mdd) ** 2 for x in dd) / (n - 1)) / math.sqrt(n)
    print(f"K8 tick 8 − K8 tick 1 deep reward: {mdd:+.3f} (s.e. {sed:.3f}); tick 1 {sum(m)/n:.3f}")

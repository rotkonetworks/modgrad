"""D2 primary (chess-distill.md §D2): deep reward D2-K8 − D1-K8, mean over seeds,
paired by position; s.e. over positions. Second reading: D2-K8 − D2-K1.
Policies are named D1K8-S{s}, D2K1-S{s}, D2K8-S{s} in the reward_check run.
Usage: python3 -I primary_d2.py per_position_d2.jsonl"""
import json, sys, collections, math
DROP = 0.05
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(dict)
for r in rows: by[r["policy"]][r["i"]] = r
def rew(pol, key="drop_deep"): return [1.0 if by[pol][i][key] < DROP else 0.0 for i in sorted(by[pol])]
pols = sorted(by)
for p in pols:
    print(f"{p:14s} fast {sum(rew(p,'drop_fast'))/len(by[p]):.3f} deep {sum(rew(p))/len(by[p]):.3f}")
def arm(prefix):
    ps = [p for p in pols if p.startswith(prefix)]
    assert len(ps) == 3, (prefix, ps)
    return ps
n = len(by[pols[0]])
mean = lambda ps: [sum(rew(p)[i] for p in ps) / len(ps) for i in range(n)]
def paired(a, b):
    d = [x - y for x, y in zip(a, b)]; md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
d1k8, d2k1, d2k8 = mean(arm("D1K8-S")), mean(arm("D2K1-S")), mean(arm("D2K8-S"))
md, se = paired(d2k8, d1k8)
word = "DATA HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY D2-K8 − D1-K8 deep reward: {md:+.3f} (s.e. {se:.3f}, {n} positions; D1-K8 {sum(d1k8)/n:.3f}, D2-K8 {sum(d2k8)/n:.3f}) → {word}")
md2, se2 = paired(d2k8, d2k1)
word2 = "THINKING HELPS" if md2 >= 0.05 and md2 > 2 * se2 else ("NO" if md2 < 0.05 else "INCONCLUSIVE")
print(f"second reading D2-K8 − D2-K1 deep reward: {md2:+.3f} (s.e. {se2:.3f}; D2-K1 {sum(d2k1)/n:.3f}) → {word2}")

"""D4 primary (chess-distill.md §D4): deep reward at BT5 layer 0, K8 − K1 (both --loss mean),
mean over seeds, paired by position; s.e. over positions. Second reading: layer 8.
Policies: L{0,8}K1-S{s}, L{0,8}K8-S{s}, L{0,8}K8T1-S{s}, D2K1-S{s} (layer 15).
Usage: python3 -I primary_d4.py per_position_d4.jsonl"""
import json, sys, collections, math
DROP = 0.05
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(dict)
for r in rows: by[r["policy"]][r["i"]] = r
def rew(pol): return [1.0 if by[pol][i]["drop_deep"] < DROP else 0.0 for i in sorted(by[pol])]
pols = sorted(by)
def arm(prefix):
    ps = [p for p in pols if p.startswith(prefix) and p[len(prefix):].isdigit()]
    assert len(ps) == 3, (prefix, ps)
    return ps
n = len(by[pols[0]])
mean = lambda ps: [sum(rew(p)[i] for p in ps) / len(ps) for i in range(n)]
avg = lambda m: sum(m) / n
def paired(a, b):
    d = [x - y for x, y in zip(a, b)]; md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
def verdict(md, se): return "THINKING HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
for L, label in ((0, "PRIMARY"), (8, "second reading")):
    k1, k8, t1 = mean(arm(f"L{L}K1-S")), mean(arm(f"L{L}K8-S")), mean(arm(f"L{L}K8T1-S"))
    md, se = paired(k8, k1)
    print(f"{label} layer {L} K8 − K1 deep reward: {md:+.3f} (s.e. {se:.3f}, {n} positions; K1 {avg(k1):.3f}, K8 {avg(k8):.3f}) → {verdict(md, se)}")
    a, b = paired(k8, t1); print(f"  layer {L} K8 tick 8 − tick 1: {a:+.3f} (s.e. {b:.3f}; tick 1 {avg(t1):.3f})")
print(f"K1 by input layer: 0 {avg(mean(arm('L0K1-S'))):.3f} | 8 {avg(mean(arm('L8K1-S'))):.3f} | 15 {avg(mean(arm('D2K1-S'))):.3f}")

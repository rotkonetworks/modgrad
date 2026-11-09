"""D3 primary (chess-distill.md §D3): deep reward K8-MEAN (tick 8) − D2-K1, mean over
seeds, paired by position; s.e. over positions. Also: K8-MEAN tick 8 − its tick 1,
and K8-MEAN − D2-K8. Policies: D2K1-S{s}, D2K8-S{s}, K8M-S{s}, K8MT1-S{s}.
Usage: python3 -I primary_d3.py per_position_d3.jsonl"""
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
def paired(a, b):
    d = [x - y for x, y in zip(a, b)]; md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
k1, k8, km, kmt1 = (mean(arm(p)) for p in ("D2K1-S", "D2K8-S", "K8M-S", "K8MT1-S"))
md, se = paired(km, k1)
word = "THINKING HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
avg = lambda m: sum(m) / n
print(f"PRIMARY K8-MEAN − D2-K1 deep reward: {md:+.3f} (s.e. {se:.3f}, {n} positions; D2-K1 {avg(k1):.3f}, K8-MEAN {avg(km):.3f}) → {word}")
a, b = paired(km, kmt1); print(f"K8-MEAN tick 8 − tick 1: {a:+.3f} (s.e. {b:.3f}; tick 1 {avg(kmt1):.3f})")
a, b = paired(km, k8); print(f"K8-MEAN − D2-K8 (loss change alone): {a:+.3f} (s.e. {b:.3f}; D2-K8 {avg(k8):.3f})")

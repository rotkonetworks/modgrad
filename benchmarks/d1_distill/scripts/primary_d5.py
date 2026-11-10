"""D5 primary (chess-distill.md §D5): deep reward on the fresh val_test set,
chosen layer (10) K1 − layer 15 K1, mean over seeds, paired by position.
Policies: L10K1-S{s}, L15K1-S{s}. Usage: python3 -I primary_d5.py per_position_d5.jsonl"""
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
a, b = mean("L10K1-S"), mean("L15K1-S")
d = [x - y for x, y in zip(a, b)]; md = sum(d) / n
se = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
word = "LAYER HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY layer 10 K1 − layer 15 K1 deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; L15 {sum(b)/n:.3f}, L10 {sum(a)/n:.3f}) → {word}")

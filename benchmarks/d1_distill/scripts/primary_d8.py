"""D8 primary (chess-distill.md §D8): deep reward on the fresh val_test set,
RF − D6, mean over seeds, paired by position. Secondary: RF − TOPK, TOPK − D6.
Policies: D6K1-S{s}, RF-S{s}, TOPK-S{s}. Usage: python3 -I primary_d8.py per_position_d8.jsonl"""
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
s, rf, tk = mean("D6K1-S"), mean("RF-S"), mean("TOPK-S")
md, se = paired(rf, s)
word = "REWARD HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY RF − D6 deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; D6 {sum(s)/n:.3f}, RF {sum(rf)/n:.3f}) → {word}")
a, b = paired(rf, tk); print(f"  secondary RF − TOPK: {a:+.3f} (s.e. {b:.3f}; TOPK {sum(tk)/n:.3f})")
a, b = paired(tk, s); print(f"  secondary TOPK − D6: {a:+.3f} (s.e. {b:.3f})")

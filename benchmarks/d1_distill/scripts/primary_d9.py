"""D9 primary (chess-distill.md §D9): deep reward on the fresh val_test set,
BIL − D6, mean over seeds, paired by position. Reported: LIN − D6.
Policies: D6K1-S{s}, BIL-S{s}, LIN-S{s}. Usage: python3 -I primary_d9.py per_position_d9.jsonl"""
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
s, bil, lin = mean("D6K1-S"), mean("BIL-S"), mean("LIN-S")
md, se = paired(bil, s)
word = "READER LIMITS" if md >= 0.05 and md > 2 * se else ("CTM BETTER" if md <= -0.05 and -md > 2 * se else ("FEATURES LIMIT" if abs(md) < 0.05 else "INCONCLUSIVE"))
print(f"PRIMARY BIL − D6 deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; D6 {sum(s)/n:.3f}, BIL {sum(bil)/n:.3f}) → {word}")
a, b = paired(lin, s); print(f"  reported LIN − D6: {a:+.3f} (s.e. {b:.3f}; LIN {sum(lin)/n:.3f})")

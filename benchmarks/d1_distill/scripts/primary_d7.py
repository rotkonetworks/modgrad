"""D7 primary (chess-distill.md §D7): deep reward on the fresh val_test set,
chosen size (argv[2]: M or L) − D6 size s, mean over seeds, paired by position.
Policies: D6K1-S{s}, M-S{s}, L-S{s}. Usage: python3 -I primary_d7.py per_position_d7.jsonl M|L"""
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
ch = sys.argv[2]; s = mean("D6K1-S")
md, se = paired(mean(f"{ch}-S"), s)
word = "CAPACITY HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY size {ch.lower()} − size s deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; s {sum(s)/n:.3f}) → {word}")
other = "L" if ch == "M" else "M"
a, b = paired(mean(f"{other}-S"), s); print(f"  (unchosen) size {other.lower()} − size s: {a:+.3f} (s.e. {b:.3f})")

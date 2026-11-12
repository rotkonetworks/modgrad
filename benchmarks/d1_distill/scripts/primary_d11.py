"""D11 primary (chess-distill.md §D11): deep reward on the fresh val_test set,
LIN-RL − LIN, mean over seeds, paired by position. Secondary: LIN-MIX − LIN.
Policies: LIN-S{s}, RL-S{s}, MIX-S{s}. Usage: python3 -I primary_d11.py per_position_d11.jsonl"""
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
lin, rl, mix = mean("LIN-S"), mean("RL-S"), mean("MIX-S")
md, se = paired(rl, lin)
word = "RL HELPS" if md >= 0.05 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY LIN-RL − LIN deep reward (fresh): {md:+.3f} (s.e. {se:.3f}, {n} positions; LIN {sum(lin)/n:.3f}, LIN-RL {sum(rl)/n:.3f}) → {word}")
a, b = paired(mix, lin); print(f"  secondary LIN-MIX − LIN: {a:+.3f} (s.e. {b:.3f}; LIN-MIX {sum(mix)/n:.3f})")

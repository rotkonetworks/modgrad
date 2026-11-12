"""RW-3b primary (rw3b-judgement.md): PEOPLE exact, HYB-SUP − SUP, per PEOPLE episode, mean over seeds, paired by unit.
Usage: python3 -I primary_rw3b.py rows.jsonl"""
import json, sys, math, collections
R = [json.loads(l) for l in open(sys.argv[1])]
arms = R[0]["arms"]
def seeded(name): return [i for i, a in enumerate(arms) if a.startswith(name + "-S")]
def col(name, key="exact"):
    ix = [i for i, a in enumerate(arms) if a == name] or seeded(name)
    return [sum(r[key][i] for i in ix) / len(ix) for r in R]
NAMES = ["ORACLE", "RULE-ALL", "RULE-FIRST", "J-ZERO", "J-CAL", "SUP", "HYB-SUP", "HYB-RL"]
C = {n: col(n) for n in NAMES}
def show(mask, label):
    n = sum(mask)
    print(f"{label:22s} n={n:4d} | " + " | ".join(f"{k} {100*sum(v for v, m in zip(C[k], mask) if m)/max(n,1):.1f}" for k in C))
show([True] * len(R), "pooled")
for d in ("PEOPLE", "INVENTORY"):
    show([r["domain"] == d for r in R], d)
    if d == "PEOPLE":
        for b in ("untouched", "0", "1", "2", "3+"): show([r["domain"] == d and r["bin"] == b for r in R], f"  {d} age {b}")
for n in ("SUP", "HYB-SUP", "HYB-RL"):
    ix = seeded(n)
    print(f"{n} per seed, pooled exact: " + " / ".join(f"{100*sum(r['exact'][i] for r in R)/len(R):.1f}" for i in ix) + " | PEOPLE exact: " + " / ".join(f"{100*sum(r['exact'][i] for r in R if r['domain']=='PEOPLE')/max(1,sum(r['domain']=='PEOPLE' for r in R)):.1f}" for i in ix))
orc = [r for r in R if not r["exact"][arms.index("ORACLE")]]
sup_pooled = 100 * sum(C["SUP"]) / len(R)
v1 = not orc; v2 = abs(sup_pooled - 86.6) <= 1.0
print(f"VALIDITY ORACLE exact {100*(1-len(orc)/len(R)):.2f}% ({len(orc)} misses) → {'valid' if v1 else 'VOID'}")
print(f"VALIDITY SUP pooled exact {sup_pooled:.1f} vs RW-3 86.6 (within 1 point) → {'valid' if v2 else 'VOID'}")
valid = v1 and v2
def per_unit(a, b, domain="PEOPLE"):
    u = collections.defaultdict(list)
    for r, x, y in zip(R, C[a], C[b]):
        if r["domain"] == domain: u[r["unit"]].append(x - y)
    d = [sum(v) / len(v) for v in u.values()]; n = len(d); md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n), n
md, se, n = per_unit("HYB-SUP", "SUP")
word = "JUDGEMENT HELPS" if md >= 0.08 and md > 2 * se else ("NO" if md < 0.03 else "INCONCLUSIVE")
print(f"PRIMARY PEOPLE exact, HYB-SUP − SUP, per episode: {100*md:+.1f} points (s.e. {100*se:.1f}, {n} episodes) → {word if valid else 'VOID'}")
for a, b in (("HYB-RL", "HYB-SUP"), ("J-CAL", "RULE-FIRST")):
    md, se, _ = per_unit(a, b); print(f"  secondary PEOPLE exact {a} − {b}: {100*md:+.1f} points (s.e. {100*se:.1f})")

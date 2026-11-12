"""RW-3 primary (rw3-slots.md): exact on E28's Test questions, SUP − K7-RECENCY-2, per unit, mean over SUP seeds.
Usage: python3 -I primary_rw3.py rows.jsonl e28_rows.jsonl"""
import json, sys, math, collections
R = [json.loads(l) for l in open(sys.argv[1])]; E = [json.loads(l) for l in open(sys.argv[2])]
assert len(R) == len(E), (len(R), len(E))
assert all(a["question"] == b["question"] and a["last"] == b["last"] for a, b in zip(R, E)), "question order differs from E28's rows"
arms = R[0]["arms"]; k7 = E[0]["rules"].index("K7-RECENCY-2")
def col(name, key="exact"):
    ix = [i for i, a in enumerate(arms) if a == name or a.startswith(name + "-S")]
    return [sum(r[key][i] for i in ix) / len(ix) for r in R]
C = {n: col(n) for n in ("ORACLE", "RULE-ALL", "RULE-FIRST", "SUP", "RL")}
C["K7-RECENCY-2"] = [float(e["exact"][k7]) for e in E]
def show(mask, label):
    n = sum(mask)
    print(f"{label:22s} n={n:4d} | " + " | ".join(f"{k} {100*sum(v for v, m in zip(C[k], mask) if m)/max(n,1):.1f}" for k in C))
show([True] * len(R), "pooled")
for d in ("PEOPLE", "INVENTORY"):
    show([r["domain"] == d for r in R], d)
    for b in ("0", "1", "2", "3+"): show([r["domain"] == d and r["bin"] == b for r in R], f"  {d} age {b}")
for n in ("SUP", "RL"):
    ix = [i for i, a in enumerate(arms) if a.startswith(n + "-S")]
    print(f"{n} per seed, pooled exact: " + " / ".join(f"{100*sum(r['exact'][i] for r in R)/len(R):.1f}" for i in ix) + " | value hit: " + " / ".join(f"{100*sum(r['value'][i] for r in R)/len(R):.1f}" for i in ix))
orc = [r for r in R if not r["exact"][arms.index("ORACLE")]]
print(f"VALIDITY ORACLE exact {100*(1-len(orc)/len(R)):.2f}% ({len(orc)} misses) → {'valid' if not orc else 'VOID'}")
def per_unit(a, b):
    u = collections.defaultdict(list)
    for r, x, y in zip(R, C[a], C[b]): u[r["unit"]].append(x - y)
    d = [sum(v) / len(v) for v in u.values()]; n = len(d); md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n), n
md, se, n = per_unit("SUP", "K7-RECENCY-2")
word = "WRITE-TIME STATE WORKS" if md >= 0.20 and md > 2 * se else "NO"
print(f"PRIMARY SUP − K7-RECENCY-2, exact per episode: {100*md:+.1f} points (s.e. {100*se:.1f}, {n} episodes) → {word if not orc else 'VOID'}")
for a, b in (("RL", "RULE-ALL"), ("RL", "SUP"), ("RL", "K7-RECENCY-2")):
    md, se, _ = per_unit(a, b); print(f"  secondary {a} − {b}: {100*md:+.1f} points (s.e. {100*se:.1f})")

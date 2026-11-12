#!/usr/bin/env python3
"""EP-1c primary (docs/design/ep1-episodes.md, EP-1c). Usage: python3 -I primary_ep1c.py EP1C_ROWS EP1_ROWS"""
import json, math, sys
from collections import defaultdict
new = [json.loads(l) for l in open(sys.argv[1])]
old = [json.loads(l) for l in open(sys.argv[2])]
assert len(new) == len(old), (len(new), len(old))
arms = new[0]["arms"]; assert arms == old[0]["arms"]
ix = {a: i for i, a in enumerate(arms)}
key = lambda r: (r["unit"], r["domain"], r.get("type"), r.get("question"))
assert [key(r) for r in new] == [key(r) for r in old], "rows are not the same questions"
same = {a: sum(n["exact"][ix[a]] == o["exact"][ix[a]] for n, o in zip(new, old)) for a in ("ORACLE", "RULE-FIRST", "K7-TOP1") if a in ix}
print("validity: per-question rows identical to EP-1 ->", {a: f"{v}/{len(new)}" for a, v in same.items()}, "VALID" if all(v == len(new) for v in same.values()) else "VOID")
def grp(pre): return [ix[a] for a in arms if a.startswith(pre + "-S")]
def sc(r, g): return sum(r["exact"][i] for i in g) / len(g)
def table(rows, label):
    for dom in ("PEOPLE", "INVENTORY", None):
        rs = [r for r in rows if dom is None or r["domain"] == dom]
        print(f"  {label} {dom or 'pooled':9s} n={len(rs):4d} | " + " | ".join(f"{p} {100*sum(sc(r, grp(p)) for r in rs)/len(rs):5.1f}" for p in ("SUP", "RL")) + f" | RULE-FIRST {100*sum(r['exact'][ix['RULE-FIRST']] for r in rs)/len(rs):5.1f}")
table(old, "level 0"); table(new, "level 1")
for t in sorted({r.get("type") for r in new if r.get("type")}):
    rn = [r for r in new if r["type"] == t and r["domain"] == "PEOPLE"]; ro = [r for r in old if r["type"] == t and r["domain"] == "PEOPLE"]
    print(f"  PEOPLE {t:9s} n={len(rn):4d} | SUP level 0 {100*sum(sc(r, grp('SUP')) for r in ro)/len(ro):5.1f} -> level 1 {100*sum(sc(r, grp('SUP')) for r in rn)/len(rn):5.1f}")
def paired(pre, dom):
    d = defaultdict(list)
    for n, o in zip(new, old):
        if n["domain"] == dom: d[n["unit"]].append(sc(n, grp(pre)) - sc(o, grp(pre)))
    u = [sum(v) / len(v) for v in d.values()]; m = sum(u) / len(u)
    se = math.sqrt(sum((x - m) ** 2 for x in u) / (len(u) - 1) / len(u))
    return 100 * m, 100 * se, len(u)
m, se, n = paired("SUP", "PEOPLE")
v = "VARIETY CARRIES THE CHAINS" if m >= 8 and m > 2 * se else ("NO" if m < 3 else "INCONCLUSIVE")
print(f"PRIMARY SUP chains, PEOPLE past questions, level 1 - level 0: {m:+.1f} points (s.e. {se:.1f}, {n} units) -> {v}")
m, se, n = paired("RL", "PEOPLE"); print(f"SECONDARY RL: {m:+.1f} points (s.e. {se:.1f}, {n} units)")

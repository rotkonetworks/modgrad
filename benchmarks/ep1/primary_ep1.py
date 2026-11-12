"""EP-1 primary and secondary (docs/design/ep1-episodes.md). Run: python3 -I primary_ep1.py rows.jsonl

Seeded arms (SUP-S0..2, RL-S0..2) are averaged over seeds. Primary: SUP - K7-TOP1,
exact over all past questions, per unit, mean over SUP's seeds, paired by unit,
s.e. over units; EPISODES RECALL THE PAST if >= +20 points and > 2 s.e.
"""
import json, math, sys
from collections import defaultdict

rows = [json.loads(l) for l in open(sys.argv[1])]
arms = rows[0]["arms"]
idx = {a: i for i, a in enumerate(arms)}
groups = {}  # display name -> arm indices
for name in ["ORACLE", "RULE-FIRST"]:
    groups[name] = [idx[name]]
for pre in ["SUP", "RL"]:
    groups[pre] = [idx[a] for a in arms if a.startswith(pre + "-S")]
groups["K7-TOP1"] = [idx["K7-TOP1"]]

def score(rs, g):
    """Exact per cent of the group's arms over rows rs (seeds averaged)."""
    if not rs: return float("nan")
    return 100.0 * sum(sum(r["exact"][i] for i in g) / len(g) for r in rs) / len(rs)

def cell(rs):
    return " | ".join(f"{n} {score(rs, g):5.1f}" for n, g in groups.items()) + f" | K7@5 {100.0 * sum(r['k7_at5'] for r in rs) / max(len(rs), 1):5.1f}  (n={len(rs)})"

TYPES = ["PREVIOUS", "AT-SAME", "AT-OTHER"]
DOMS = ["PEOPLE", "INVENTORY"]
print(f"EP-1 | {len(rows)} past questions | {len({r['unit'] for r in rows})} units")
print("ALL  ", cell(rows))
for t in TYPES: print(f"{t:9}", cell([r for r in rows if r["type"] == t]))
for d in DOMS: print(f"{d:9}", cell([r for r in rows if r["domain"] == d]))
for d in DOMS:
    for t in TYPES:
        rs = [r for r in rows if r["domain"] == d and r["type"] == t]
        if rs: print(f"{d:9} {t:9}", cell(rs))

print("\nper-seed totals (all questions):")
for pre in ["SUP", "RL"]:
    print("  " + " | ".join(f"{arms[i]} {score(rows, [i]):5.1f}" for i in groups[pre]))

oracle = score(rows, groups["ORACLE"])
valid = oracle == 100.0
print(f"\nVALIDITY: ORACLE exact {oracle:.1f}% -> {'OK' if valid else 'VOID'}")

by_unit = defaultdict(list)
for r in rows: by_unit[r["unit"]].append(r)

def paired(a, b):
    d = [score(rs, groups[a]) - score(rs, groups[b]) for _, rs in sorted(by_unit.items())]
    m = sum(d) / len(d)
    sd = math.sqrt(sum((x - m) ** 2 for x in d) / max(len(d) - 1, 1))
    return m, sd, sd / math.sqrt(len(d)), len(d)

def report(a, b, verdict=None):
    m, sd, se, n = paired(a, b)
    line = f"{a} - {b}: per-unit mean {m:+.1f} (sd {sd:.1f}, s.e. {se:.1f}, {n} units; pooled {score(rows, groups[a]):.1f} vs {score(rows, groups[b]):.1f})"
    if verdict:
        line += " -> " + ("EPISODES RECALL THE PAST" if m >= 20 and m > 2 * se else "NO")
    print(line)

print()
report("SUP", "K7-TOP1", verdict=True)
print("secondary:")
report("SUP", "RULE-FIRST")
report("RL", "SUP")
if not valid: print("RESULT VOID (ORACLE below 100%)")

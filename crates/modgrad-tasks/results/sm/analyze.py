"""SM analysis: the pre-registered rule (docs/design/spatial-memory.md) on sm.jsonl."""
import json, sys

rows = [json.loads(l) for l in open(sys.argv[1] if len(sys.argv) > 1 else "sm.jsonl")]
by = {(r["arm"], r["seed"]): r for r in rows}
arms, seeds = ["flat", "learned", "random", "oracle"], [0, 1, 2]

def acc(arm, s, k, T):
    return 100 * by[(arm, s)]["acc_by_tick"][f"k{k}"][T - 1]

print("params:", {a: by[(a, 0)]["params"] for a in arms})
print("adjacency:", {a: [round(by[(a, s)]["adjacency"], 3) for s in seeds] for a in arms if by[(a, 0)]["adjacency"] is not None})
print("link exact (learned):", [by[("learned", s)]["link_exact_test"] for s in seeds])
print()
print("arm      k  T=6 (s0,s1,s2)              T=12            T=24")
for a in arms:
    for k in [1, 2, 3, 4]:
        cells = []
        for T in [6, 12, 24]:
            v = [acc(a, s, k, T) for s in seeds]
            cells.append(f"{sum(v)/3:5.1f} ({', '.join(f'{x:.1f}' for x in v)})")
        print(f"{a:8s} {k}  " + "  ".join(cells))
print()
d3 = [acc("learned", s, 3, 6) - acc("flat", s, 3, 6) for s in seeds]
g3 = [acc("learned", s, 3, 24) - acc("learned", s, 3, 6) for s in seeds]
print("(b)-(a) at k=3, T=6 per seed:", [round(x, 1) for x in d3])
print("(b) T=24 - T=6 at k=3 per seed:", [round(x, 1) for x in g3])
mb = sum(acc("learned", s, 3, 6) for s in seeds) / 3
ma = sum(acc("flat", s, 3, 6) for s in seeds) / 3
if all(x >= 10 for x in d3) and all(x >= 5 for x in g3):
    v = "YES"
elif mb <= ma:
    v = "NO"
else:
    v = "INCONCLUSIVE"
print("verdict:", v)

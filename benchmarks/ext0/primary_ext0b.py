#!/usr/bin/env python3
"""EXT-0b primary rule (docs/design/ext0-ask-the-model.md, EXT-0b; same rules as EXT-0). Usage: primary_ext0b.py DIR  (reads DIR/rows.jsonl and DIR/selection.json)."""
import json, sys
from collections import Counter, defaultdict

d = sys.argv[1] if len(sys.argv) > 1 else "."
import os
if os.path.exists(f"{d}/selection.json"):
    sel = json.load(open(f"{d}/selection.json"))
    print(f"prompt selection on Train ({sel['train_lines_per_domain']} lines per domain, seed {sel['train_seed']}, variety {sel['variety']}):")
    for dom, x in sel["domains"].items():
        for c in x["candidates"]:
            print(f"  {dom:9s} {c['id']}  {100*c['train_top1']:5.1f}% ({c['hits']}/{c['n']})  {c['question']!r}" + ("   <- chosen" if c["id"] == x["chosen"] else ""))
    print()
rows = [json.loads(l) for l in open(f"{d}/rows.jsonl")]
if any("rank" not in r for r in rows):
    sys.exit("rows have no rank: a --smoke run (accuracies redacted); nothing to decide")

cells = defaultdict(list)
for r in rows:
    cells[(r["domain"], r["form"])].append(r)

def acc(k):
    v = cells.get(k, [])
    return (sum(r["rank"] == 1 for r in v) / len(v) * 100 if v else float("nan")), len(v)

print("top-1 accuracy by cell (n):")
for dom in ("INVENTORY", "PEOPLE"):
    for form in ("train", "heldout"):
        a, n = acc((dom, form))
        print(f"  {dom:9s} {'sentence forms' if form == 'train' else 'held-out form':15s} {a:6.1f}%  (n={n})")

print("\nrank of the best true word (count; share):")
for k in sorted(cells):
    c = Counter(r["rank"] for r in cells[k]); n = len(cells[k])
    print(f"  {k[0]}/{k[1]}: " + "  ".join(f"r{x}={c[x]} ({100*c[x]/n:.0f}%)" for x in sorted(c)[:8]) + f"  mean rank {sum(r['rank'] for r in cells[k])/n:.2f}")

print("\nmost frequent wrong picks (top word when not a true word):")
for k in sorted(cells):
    w = Counter(r["top"] for r in cells[k] if r["rank"] != 1)
    print(f"  {k[0]}/{k[1]}: " + ", ".join(f"{x!r} x{c}" for x, c in w.most_common(8)))

guard, gn = acc(("INVENTORY", "train"))
prim, pn = acc(("INVENTORY", "heldout"))
print(f"\nGUARD  INVENTORY sentence forms {guard:.1f}% (n={gn}) >= 85: {'pass' if guard >= 85 else 'FAIL'}")
print(f"PRIMARY INVENTORY held-out form {prim:.1f}% (n={pn}): knows >= 70, does not <= 40")
if not guard >= 85 or gn == 0:
    print("RESULT: VOID (guard failed: the prompt, not the model, is being measured)")
elif prim >= 70:
    print("RESULT: THE MODEL KNOWS")
elif prim <= 40:
    print("RESULT: IT DOES NOT")
else:
    print("RESULT: INCONCLUSIVE")

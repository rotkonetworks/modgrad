"""D8 targets (chess-distill.md §D8). Rewrites the teacher file's `p` on labelled rows.
RF:   p' ∝ p · 1[audited and drop < 0.05]; if no audited move passes, all mass on Stockfish's best move.
TOPK: p' ∝ p on the teacher's top-k moves, k = the size of RF's support on that row (no Stockfish information
      beyond the count).
Rows without a label (the held-out tail) are copied unchanged.
Usage: python3 -I build_d8_targets.py teacher.jsonl labels.jsonl out_rf.jsonl out_topk.jsonl"""
import json, sys
DROP = 0.05
lab = {}
for l in open(sys.argv[2]):
    j = json.loads(l); lab[j["i"]] = j
n = k_sum = fallback = top_fail = changed = 0
with open(sys.argv[3], "w") as frf, open(sys.argv[4], "w") as ftk:
    for i, l in enumerate(open(sys.argv[1])):
        r = json.loads(l); L = lab.get(i)
        if L is None:
            frf.write(l); ftk.write(l); continue
        assert L["fen"] == r["fen"], i
        n += 1; mv, p = r["moves"], r["p"]
        ok = {m for m, d in zip(L["moves"], L["drop"]) if d < DROP}
        top = max(range(len(p)), key=p.__getitem__)
        top_fail += mv[top] not in ok
        if ok:
            q = [x if m in ok else 0.0 for m, x in zip(mv, p)]
        else:
            fallback += 1; assert L["best"] in mv, i
            q = [1.0 if m == L["best"] else 0.0 for m in mv]
        k = sum(x > 0 for x in q); k_sum += k
        changed += k < sum(x >= 0.02 for x in p)
        keep = set(sorted(range(len(p)), key=lambda j: -p[j])[:k])
        t = [x if j in keep else 0.0 for j, x in enumerate(p)]
        for f, d in ((frf, q), (ftk, t)):
            s = sum(d); r["p"] = [x / s for x in d]; f.write(json.dumps(r) + "\n")
print(f"labelled rows {n} | mean support {k_sum/n:.2f} | teacher top move fails the fast audit {100*top_fail/n:.1f}% | "
      f"no audited move passes (Stockfish best used) {100*fallback/n:.2f}% | rows with a teacher p>=0.02 move removed {100*changed/n:.1f}%")

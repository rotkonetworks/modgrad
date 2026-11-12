"""FEEL-4 primary analysis (docs/design/feel4-routine-variety.md).

    python3 -I primary_feel4.py ROWS_L1.jsonl FEEL3_ROWS.jsonl

ROWS_L1 = rows.jsonl of the level-1 run; FEEL3_ROWS = benchmarks/feel3/rows.jsonl (level 0, recorded).
Tables as primary_feel3.py for level 1; validity (ALL, ORACLE@K12; RECENT/SYM/ORACLE per-question
correctness identical between the two files); the Primary (RL-ONLINE level 1 - RL-ONLINE level 0,
combined score averaged over K in {4, 8, 12}, paired per unit, s.e. over units); secondaries computable
from rows. False-tag rates, LAT-GV AUROC, theta spread: signals.txt (read by a human).
"""
import json
import math
import sys
from collections import defaultdict

ARMS = ["RECENT", "LAT-GV+OUT", "HAND-PROBE", "RL-PROBE", "RL-ONLINE", "SYM", "ORACLE"]
KS = [4, 8, 12]


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def per_unit(rows, name):
    acc = defaultdict(list)
    for r in rows:
        acc[r["unit"]].append(1.0 if r["correct"][name] else 0.0)
    return {u: mean(v) for u, v in acc.items()}


def acc(rows, name):
    return mean(1.0 if r["correct"][name] else 0.0 for r in rows)


def unit_scores(past, felt, arm, k, kind):
    """Per-unit accuracy of `arm` at K=k (k=None: mean over K in KS); kind 'past', 'felt' or 'comb'."""
    if k is None:
        per_k = [unit_scores(past, felt, arm, kk, kind) for kk in KS]
        return {u: mean(d[u] for d in per_k) for u in per_k[0] if all(u in d for d in per_k)}
    name = f"{arm}@K{k}"
    p, f = per_unit(past, name), per_unit(felt, name)
    if kind == "past":
        return p
    if kind == "felt":
        return f
    return {u: 0.5 * (p[u] + f[u]) for u in p if u in f}


def paired(a, b):
    """Mean difference in points of two per-unit dicts, its s.e. over units, n units."""
    d = [100.0 * (a[u] - b[u]) for u in sorted(a) if u in b]
    n = len(d)
    m = mean(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    return m, se, n


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rows if r["kind"] == "PAST"], [r for r in rows if r["kind"] == "FELT"]


def same_questions(rows1, rows0, arms):
    """Per-question correctness of `arms` (all names starting with them) identical across the two files, matched by (unit, kind, order)."""
    bad = tot = 0
    for a, b in zip(rows1, rows0):
        for name in a["correct"]:
            if name.split("@")[0] in arms:
                tot += 1
                bad += a["correct"][name] != b["correct"].get(name)
    return bad, tot


def main(path1, path0):
    past, felt = load(path1)
    past0, felt0 = load(path0)
    units = len({r["unit"] for r in past})
    print(f"FEEL-4 | level 1 | {units} units | {len(past)} PAST questions | {len(felt)} FELT questions\n")

    def table(title, kind):
        print(title)
        if kind != "comb":
            rs = past if kind == "past" else felt
            print(f"  {'SCHEMA-ONLY':<16} {acc(rs, 'SCHEMA-ONLY'):.3f}")
            print(f"  {'ALL':<16} {acc(rs, 'ALL'):.3f}")
        print(f"  {'arm':<16}" + "".join(f"{'K=' + str(k):>8}" for k in KS) + f"{'mean':>8}")
        for a in ARMS:
            if kind == "comb":
                vals = [mean(unit_scores(past, felt, a, k, "comb").values()) for k in KS]
            else:
                rs = past if kind == "past" else felt
                vals = [acc(rs, f"{a}@K{k}") for k in KS]
            print(f"  {a:<16}" + "".join(f"{v:>8.3f}" for v in vals) + f"{mean(vals):>8.3f}")
        print()

    table("PAST-STATE accuracy (level 1)", "past")
    table("FELT accuracy (level 1)", "felt")
    table("combined (mean of PAST-STATE and FELT accuracy, mean over units; level 1)", "comb")

    all_acc, or12 = acc(past, "ALL"), acc(past, "ORACLE@K12")
    ok = all_acc == 1.0 and or12 >= 0.95
    print(f"validity: ALL on PAST-STATE = {all_acc * 100:.1f}% (need 100) | ORACLE@K12 on PAST-STATE = {or12 * 100:.1f}% (need >= 95) -> {'VALID' if ok else 'VOID'}")
    # RECENT, SYM, ORACLE must equal FEEL-3's table: identical per-question correctness (needs the same units and questions).
    aligned = len(past) == len(past0) and len(felt) == len(felt0) and all((a["unit"], a["person"]) == (b["unit"], b["person"]) for a, b in zip(past + felt, past0 + felt0))
    if aligned:
        bad, tot = same_questions(past + felt, past0 + felt0, {"RECENT", "SYM", "ORACLE", "ALL", "SCHEMA-ONLY"})
        same = bad == 0
        print(f"validity: RECENT, SYM, ORACLE (and ALL, SCHEMA-ONLY) per-question correctness identical to FEEL-3's rows: {tot - bad}/{tot} equal -> {'IDENTICAL' if same else 'DIFFERENT (run VOID)'}")
    else:
        same = False
        print(f"validity: the two rows files do not hold the same questions ({len(past)}+{len(felt)} vs {len(past0)}+{len(felt0)}): cannot compare RECENT/SYM/ORACLE; on a partial run this is expected, on the registered run it is VOID")
    print("validity (human check): LAT-GV AUROC is Train-trained and not constrained here; no AUROC validity line in FEEL-4\n")
    void = "" if ok and same else "  [run VOID by the validity rule]"

    # Primary: RL-ONLINE level 1 - level 0, combined averaged over K, paired per unit.
    s1 = unit_scores(past, felt, "RL-ONLINE", None, "comb")
    s0 = unit_scores(past0, felt0, "RL-ONLINE", None, "comb")
    m, se, n = paired(s1, s0)
    if m >= 3 and m > 2 * se:
        v = "VARIETY FIXES THE TAG"
    elif m < 1:
        v = "NO"
    else:
        v = "INCONCLUSIVE"
    print(f"PRIMARY: combined averaged over K in {{4, 8, 12}}, RL-ONLINE level 1 - RL-ONLINE level 0 (FEEL-3) = {m:+.2f} points (s.e. {se:.2f}, {n} units) -> {v}{void}\n")

    print("secondary (paired per unit, points; s.e. over units):")
    for k in KS:
        f1, f0 = unit_scores(past, felt, "RL-ONLINE", k, "felt"), unit_scores(past0, felt0, "RL-ONLINE", k, "felt")
        m, se, n = paired(f1, f0)
        print(f"  K={k:<2} FELT   RL-ONLINE level 1 {100 * mean(f1.values()):.1f} | level 0 {100 * mean(f0.values()):.1f} | diff {m:+.2f} (s.e. {se:.2f}, {n} units)")
    f1, f0 = unit_scores(past, felt, "RL-ONLINE", None, "felt"), unit_scores(past0, felt0, "RL-ONLINE", None, "felt")
    m, se, n = paired(f1, f0)
    print(f"  mean over K  FELT   RL-ONLINE level 1 - level 0: {m:+.2f} (s.e. {se:.2f}, {n} units)")
    p1, p0 = unit_scores(past, felt, "RL-ONLINE", None, "past"), unit_scores(past0, felt0, "RL-ONLINE", None, "past")
    m, se, n = paired(p1, p0)
    print(f"  mean over K  PAST   RL-ONLINE level 1 - level 0: {m:+.2f} (s.e. {se:.2f}, {n} units)")
    for lab, (pa, fe) in [("level 1", (past, felt)), ("level 0", (past0, felt0))]:
        m, se, n = paired(unit_scores(pa, fe, "RL-ONLINE", 8, "comb"), unit_scores(pa, fe, "SYM", 8, "comb"))
        print(f"  K=8  comb   RL-ONLINE - SYM, {lab}: {m:+.2f} (s.e. {se:.2f}, {n} units){'  (FEEL-3 recorded: -11.1)' if lab == 'level 0' else ''}")
    print("\nFalse-tag rate (overall and held-out template, learned theta and theta = 0), LAT-GV AUROC (overall, held-out template), theta per seed: see signals.txt")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python3 -I primary_feel4.py ROWS_L1.jsonl FEEL3_ROWS.jsonl")
    main(sys.argv[1], sys.argv[2])

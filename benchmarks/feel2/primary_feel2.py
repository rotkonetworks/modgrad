"""FEEL-2 primary analysis (docs/design/feel2-outcome-rl.md).

    python3 -I primary_feel2.py rows.jsonl

PAST-STATE, FELT and combined accuracy per arm and K, validity, Primary A (outcome fixed:
FELT at K = 8, HAND-PROBE - RECENT) and Primary B (RL: combined at K = 8, RL-PROBE - HAND-PROBE),
both paired per unit with the s.e. over units, and the secondaries. The LAT-GV AUROC validity
line (within 0.02 of 0.862) is read from signals.txt by a human.
"""
import json
import math
import sys
from collections import defaultdict

ARMS = ["RECENT", "LAT-GV+OUT", "HAND-PROBE", "RL-PROBE", "SYM", "ORACLE"]
KS = [4, 8, 12]


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def per_unit(rows, name):
    acc = defaultdict(list)
    for r in rows:
        acc[r["unit"]].append(1.0 if r["correct"][name] else 0.0)
    return {u: mean(v) for u, v in acc.items()}


def acc(rows, name, pred=lambda r: True):
    return mean([1.0 if r["correct"][name] else 0.0 for r in rows if pred(r)])


def unit_scores(past, felt, name, kind):
    """Per-unit accuracy of arm `name`: 'past', 'felt' or 'comb' (mean of the two)."""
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


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    past = [r for r in rows if r["kind"] == "PAST"]
    felt = [r for r in rows if r["kind"] == "FELT"]
    units = len({r["unit"] for r in past})
    print(f"FEEL-2 | {units} units | {len(past)} PAST questions | {len(felt)} FELT questions\n")

    def table(title, rs, comb=False):
        print(title)
        if not comb:
            print(f"  {'SCHEMA-ONLY':<16} {acc(rs, 'SCHEMA-ONLY'):.3f}")
            print(f"  {'ALL':<16} {acc(rs, 'ALL'):.3f}")
        print(f"  {'arm':<16}" + "".join(f"{'K=' + str(k):>8}" for k in KS))
        for a in ARMS:
            if comb:
                vals = [mean(list(unit_scores(past, felt, f"{a}@K{k}", "comb").values())) for k in KS]
            else:
                vals = [acc(rs, f"{a}@K{k}") for k in KS]
            print(f"  {a:<16}" + "".join(f"{v:>8.3f}" for v in vals))
        print()

    table("PAST-STATE accuracy", past)
    table("FELT accuracy", felt)
    table("combined (mean of PAST-STATE and FELT accuracy, mean over units)", None, comb=True)

    all_acc, or12 = acc(past, "ALL"), acc(past, "ORACLE@K12")
    ok = all_acc == 1.0 and or12 >= 0.95
    print(f"validity: ALL on PAST-STATE = {all_acc * 100:.1f}% (need 100) | ORACLE@K12 on PAST-STATE = {or12 * 100:.1f}% (need >= 95) -> {'VALID' if ok else 'VOID'}")
    print("validity (human check): LAT-GV AUROC vs deviation in signals.txt must be within 0.02 of FEEL-1's 0.862; otherwise the run is VOID\n")
    void = "" if ok else "  [run VOID by the validity rule]"

    # Primary A: FELT at K=8, HAND-PROBE - RECENT; PAST-STATE guard.
    fa, fb = (unit_scores(past, felt, f"{x}@K8", "felt") for x in ("HAND-PROBE", "RECENT"))
    m, se, n = paired(fa, fb)
    pa, pb = (unit_scores(past, felt, f"{x}@K8", "past") for x in ("HAND-PROBE", "RECENT"))
    pm, pse, _ = paired(pa, pb)
    if m >= 10 and m > 2 * se and pm >= 3:
        va = "FIXED"
    elif m < 3:
        va = "NO"
    else:
        va = "INCONCLUSIVE"
    print(f"PRIMARY A: FELT at K=8, HAND-PROBE - RECENT = {m:+.2f} points (s.e. {se:.2f}, {n} units); "
          f"PAST-STATE guard HAND-PROBE - RECENT = {pm:+.2f} points (s.e. {pse:.2f}, need >= +3) -> {va}{void}")

    # Primary B: combined at K=8, RL-PROBE - HAND-PROBE.
    ca, cb = (unit_scores(past, felt, f"{x}@K8", "comb") for x in ("RL-PROBE", "HAND-PROBE"))
    m, se, n = paired(ca, cb)
    if m >= 2 and m > 2 * se:
        vb = "RL IMPROVES RETENTION"
    elif m < 1:
        vb = "NO"
    else:
        vb = "INCONCLUSIVE"
    print(f"PRIMARY B: combined at K=8, RL-PROBE - HAND-PROBE = {m:+.2f} points (s.e. {se:.2f}, {n} units) -> {vb}{void}\n")

    print("secondary (paired per unit, points; s.e. over units):")
    for k in KS:
        for kind in ("past", "felt", "comb"):
            for a, b in [("RL-PROBE", "SYM"), ("RL-PROBE", "HAND-PROBE"), ("HAND-PROBE", "RECENT")]:
                m, se, n = paired(unit_scores(past, felt, f"{a}@K{k}", kind), unit_scores(past, felt, f"{b}@K{k}", kind))
                print(f"  K={k:<2} {kind:<5} {a} - {b}: {m:+.2f} (s.e. {se:.2f}, {n} units)")
    print("\nOUT-PROBE AUROC (overall and held-out-clause events), the learned weights of the three seeds and their Train rewards: see signals.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I primary_feel2.py rows.jsonl")
    main(sys.argv[1])

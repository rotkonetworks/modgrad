"""FEEL-3 primary analysis (docs/design/feel3-online-retention.md).

    python3 -I primary_feel3.py rows.jsonl

PAST-STATE, FELT and combined accuracy per arm and K (and the mean over K), validity, the Primary
(combined averaged over K in {4, 8, 12}, RL-ONLINE - RL-PROBE, paired per unit, s.e. over units)
and the registered secondaries. The LAT-GV AUROC validity line (within 0.02 of 0.862) is read from
signals.txt by a human.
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


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    past = [r for r in rows if r["kind"] == "PAST"]
    felt = [r for r in rows if r["kind"] == "FELT"]
    units = len({r["unit"] for r in past})
    print(f"FEEL-3 | {units} units | {len(past)} PAST questions | {len(felt)} FELT questions\n")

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

    table("PAST-STATE accuracy", "past")
    table("FELT accuracy", "felt")
    table("combined (mean of PAST-STATE and FELT accuracy, mean over units)", "comb")

    all_acc, or12 = acc(past, "ALL"), acc(past, "ORACLE@K12")
    ok = all_acc == 1.0 and or12 >= 0.95
    print(f"validity: ALL on PAST-STATE = {all_acc * 100:.1f}% (need 100) | ORACLE@K12 on PAST-STATE = {or12 * 100:.1f}% (need >= 95) -> {'VALID' if ok else 'VOID'}")
    print("validity (human check): LAT-GV AUROC vs deviation in signals.txt must be within 0.02 of 0.862; otherwise the run is VOID")
    print("validity (human check): RECENT, HAND-PROBE and RL-PROBE rows above must equal FEEL-2's table (benchmarks/feel2/summary.txt); otherwise the run is VOID\n")
    void = "" if ok else "  [run VOID by the validity rule]"

    # Primary: combined averaged over K, RL-ONLINE - RL-PROBE.
    m, se, n = paired(unit_scores(past, felt, "RL-ONLINE", None, "comb"), unit_scores(past, felt, "RL-PROBE", None, "comb"))
    if m >= 3 and m > 2 * se:
        v = "ONLINE DROP HELPS"
    elif m < 1:
        v = "NO"
    else:
        v = "INCONCLUSIVE"
    print(f"PRIMARY: combined averaged over K in {{4, 8, 12}}, RL-ONLINE - RL-PROBE = {m:+.2f} points (s.e. {se:.2f}, {n} units) -> {v}{void}\n")

    print("secondary (paired per unit, points; s.e. over units):")
    for a, b, k, kind in [("RL-ONLINE", "RECENT", 12, "comb"), ("RL-ONLINE", "SYM", 8, "comb")]:
        m, se, n = paired(unit_scores(past, felt, a, k, kind), unit_scores(past, felt, b, k, kind))
        extra = "  (budget fault: must be > 0)" if b == "RECENT" else "  (remaining gap; FEEL-2's RL-PROBE - SYM was -9.9)"
        print(f"  K={k:<2} {kind:<5} {a} - {b}: {m:+.2f} (s.e. {se:.2f}, {n} units){extra}")
    for k in KS:
        for kind in ("past", "felt"):
            m, se, n = paired(unit_scores(past, felt, "RL-ONLINE", k, kind), unit_scores(past, felt, "RL-PROBE", k, kind))
            print(f"  K={k:<2} {kind:<5} RL-ONLINE - RL-PROBE: {m:+.2f} (s.e. {se:.2f}, {n} units)")
    print("\nLearned weights and theta, false-tag / miss rates, OUT-PROBE AUROC, LAT-GV AUROC: see signals.txt")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I primary_feel3.py rows.jsonl")
    main(sys.argv[1])

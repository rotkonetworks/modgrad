"""FEEL-1 primary analysis (docs/design/feel1-surprise.md).

    python3 -I primary_feel1.py rows.jsonl

PAST-STATE and FELT accuracy per arm and K, validity, the primary
(LAT-GV+OUT minus RECENT, PAST-STATE at K = 8, paired per unit) and the secondaries.
"""
import json
import math
import sys
from collections import defaultdict

ARMS = ["RECENT", "RANDOM", "LM-SURP", "LAT-RAW+OUT", "LAT-GV+OUT", "SYM", "ORACLE"]
KS = [4, 8, 12]


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def per_unit(rows, name, pred=lambda r: True):
    """Unit -> accuracy of arm `name` over that unit's rows passing `pred`."""
    acc = defaultdict(list)
    for r in rows:
        if pred(r):
            acc[r["unit"]].append(1.0 if r["correct"][name] else 0.0)
    return {u: mean(v) for u, v in acc.items()}


def acc(rows, name, pred=lambda r: True):
    v = [1.0 if r["correct"][name] else 0.0 for r in rows if pred(r)]
    return mean(v)


def paired(rows, a, b):
    """Mean difference in points, its s.e. over units, and the number of units."""
    pa, pb = per_unit(rows, a), per_unit(rows, b)
    d = [100.0 * (pa[u] - pb[u]) for u in sorted(pa) if u in pb]
    n = len(d)
    m = mean(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n) if n > 1 else float("nan")
    return m, se, n


def main(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    past = [r for r in rows if r["kind"] == "PAST"]
    felt = [r for r in rows if r["kind"] == "FELT"]
    units = len({r["unit"] for r in past})
    print(f"FEEL-1 | {units} units | {len(past)} PAST questions | {len(felt)} FELT questions\n")

    def table(title, rs):
        print(title)
        print(f"  {'SCHEMA-ONLY':<16} {acc(rs, 'SCHEMA-ONLY'):.3f}")
        print(f"  {'ALL':<16} {acc(rs, 'ALL'):.3f}")
        print(f"  {'arm':<16}" + "".join(f"{'K=' + str(k):>8}" for k in KS))
        for a in ARMS:
            print(f"  {a:<16}" + "".join(f"{acc(rs, f'{a}@K{k}'):>8.3f}" for k in KS))
        print()

    table("PAST-STATE accuracy", past)
    table("FELT accuracy", felt)

    print("PAST-STATE accuracy at K = 8 by asked event")
    print(f"  {'arm':<16}{'deviation':>11}{'outcome, routine':>18}")
    dev = lambda r: r["is_deviation"]
    outr = lambda r: r["has_outcome"] and not r["is_deviation"]
    print(f"  {'(n)':<16}{sum(1 for r in past if dev(r)):>11}{sum(1 for r in past if outr(r)):>18}")
    for a in ["SCHEMA-ONLY"] + [f"{x}@K8" for x in ARMS]:
        print(f"  {a:<16}{acc(past, a, dev):>11.3f}{acc(past, a, outr):>18.3f}")
    print()

    all_acc, or12 = acc(past, "ALL"), acc(past, "ORACLE@K12")
    ok = all_acc == 1.0 and or12 >= 0.95
    print(f"validity: ALL on PAST-STATE = {all_acc * 100:.1f}% (need 100) | ORACLE@K12 on PAST-STATE = {or12 * 100:.1f}% (need >= 95) -> {'VALID' if ok else 'VOID'}\n")

    m, se, n = paired(past, "LAT-GV+OUT@K8", "RECENT@K8")
    if m >= 5 and m > 2 * se:
        verdict = "FEELING-GATED RETENTION HELPS"
    elif m < 2:
        verdict = "NO"
    else:
        verdict = "INCONCLUSIVE"
    print(f"PRIMARY: PAST-STATE at K=8, LAT-GV+OUT - RECENT = {m:+.2f} points (s.e. {se:.2f}, {n} units) -> {verdict}" + ("" if ok else "  [run VOID by the validity rule]"))
    print("secondary (PAST-STATE, K=8, paired per unit):")
    for a, b in [("LAT-GV+OUT", "LAT-RAW+OUT"), ("LAT-GV+OUT", "LM-SURP"), ("SYM", "RECENT")]:
        m, se, n = paired(past, f"{a}@K8", f"{b}@K8")
        print(f"  {a} - {b}: {m:+.2f} points (s.e. {se:.2f}, {n} units)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python3 -I primary_feel1.py rows.jsonl")
    main(sys.argv[1])

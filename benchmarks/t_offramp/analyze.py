#!/usr/bin/env python3
"""T-offramp analysis (docs/design/grown-not-designed.md §3, fixed choices in 4c7ec5e).

Reads probe_{pool}.json and writes_{pool}_o{order}.json written by the t_offramp bin,
prints the primary verdict and the secondaries, appends one line per (pool, order)
to results.jsonl.
    python3 -I benchmarks/t_offramp/analyze.py benchmarks/t_offramp known 0 1 2
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

K_PRIMARY, k_PRIMARY = 5, 64


def load(d, pool, order):
    probe = json.loads((d / f"probe_{pool}.json").read_text())
    writes = json.loads((d / f"writes_{pool}_o{order}.json").read_text())
    return probe, writes


def top_sets(probe, variant, K):
    pp = probe["probe_pool"]
    return [frozenset(pp[i] for i in row[:K]) for row in probe[variant]]


def score(facts, tops, k):
    """own(f), ctrl(f) per fact with a same-relation partner."""
    units = [[u for u, _ in f["top"][:k]] for f in facts]
    rows = []
    for i, f in enumerate(facts):
        e = f["ent"]
        own = sum(e in tops[u] for u in units[i])
        partners = [j for j, g in enumerate(facts) if j != i and g["rel"] == f["rel"]]
        if not partners:
            continue
        ctrl = sum(sum(e in tops[u] for u in units[j]) for j in partners) / len(partners)
        rows.append((own, ctrl, i))
    return rows


def ratio(rows):
    c = sum(r[1] for r in rows)
    return sum(r[0] for r in rows) / c if c > 0 else float("inf")


def boot(rows, n=2000):
    rng = random.Random(20261101)
    vals = []
    for _ in range(n):
        s = [rows[rng.randrange(len(rows))] for _ in rows]
        vals.append(ratio(s))
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n) - 1]


def verdict(e, void):
    if void:
        return "VOID"
    return "YES" if e >= 3 else ("NO" if e < 1.5 else "INCONCLUSIVE")


def analyze(d, pool, order):
    probe, writes = load(d, pool, order)
    facts = writes["facts"]
    nu = probe["units"]
    tops = top_sets(probe, "top_last_abs", K_PRIMARY)
    rows = score(facts, tops, k_PRIMARY)
    capped = sum(f["steps"] >= 40 for f in facts)
    ctrl_sum = sum(r[1] for r in rows)
    void = len(probe["probe_pool"]) < 30 or capped > 0.1 * len(facts) or ctrl_sum == 0
    e = ratio(rows)
    lo, hi = boot(rows)
    out = {
        "pool": pool, "order": order, "M": len(probe["probe_pool"]), "N": len(facts), "scored": len(rows),
        "capped": capped, "mean_steps": sum(f["steps"] for f in facts) / len(facts),
        "recall_after": sum(f["recall_after"] for f in facts) / len(facts),
        "recall_end": sum(f["recall_end"] for f in facts) / len(facts),
        "own_mean": sum(r[0] for r in rows) / len(rows), "ctrl_mean": ctrl_sum / len(rows),
        "enrichment": e, "ci95": [lo, hi], "verdict": verdict(e, void),
        "wall_s": writes["wall_s"],
    }
    # (b) random units: expected hits of k uniform units = k * share of units with e in top-K.
    share = Counter(x for t in tops for x in t)
    rnd = sum(k_PRIMARY * share[facts[i]["ent"]] / nu for _, _, i in rows) / len(rows)
    out["random_units_mean"] = rnd
    out["enrichment_vs_random_units"] = out["own_mean"] / rnd if rnd else None
    out["base_rate_K_over_M"] = K_PRIMARY / len(probe["probe_pool"])
    # (a) k and K sweep.
    sweep = {}
    for k in (16, 64, 256):
        for K in (1, 5, 10):
            r = score(facts, top_sets(probe, "top_last_abs", K), k)
            sweep[f"k{k}_K{K}"] = round(ratio(r), 3)
    out["sweep_last_abs"] = sweep
    # (c) halves by fact index.
    h = len(facts) // 2
    out["first_half"] = ratio([r for r in rows if r[2] < h])
    out["second_half"] = ratio([r for r in rows if r[2] >= h])
    # (d), (e) other activation readings.
    for v in ("top_mean_abs", "top_last_pos"):
        out[v] = ratio(score(facts, top_sets(probe, v, K_PRIMARY), k_PRIMARY))
    # (f) hub units: in the top-64 of more than half the facts.
    cnt = Counter(u for f in facts for u, _ in f["top"][:k_PRIMARY])
    hubs = [(u, c) for u, c in cnt.most_common() if c > len(facts) / 2]
    out["hub_units"] = [{"block": 12 + u // 2560, "neuron": u % 2560, "facts": c} for u, c in hubs]
    out["distinct_units_in_top64"] = len(cnt)
    # per relation
    out["per_relation"] = {r: round(ratio([x for x in rows if facts[x[2]]["rel"] == r]), 3) for r in range(5)
                           if any(facts[x[2]]["rel"] == r for x in rows)}
    # own hits distribution
    out["own_hits_hist"] = dict(sorted(Counter(r[0] for r in rows).items()))
    return out


def main():
    d = Path(sys.argv[1])
    pool = sys.argv[2]
    res = d / "results.jsonl"
    for o in sys.argv[3:]:
        out = analyze(d, pool, int(o))
        print(json.dumps(out, indent=1))
        with res.open("a") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()

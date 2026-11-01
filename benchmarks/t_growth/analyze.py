"""T-growth analysis (docs/design/grown-not-designed.md §3, "T-growth: fixed choices").

Reads one `episodes inspect` JSONL (schema 1, top-k 64, checkpoints in training order) and prints one
JSON line: per similarity measure and pole, eligible / passing neurons and the verdict, plus
per-transition counts. Stdlib only; run with `python3 -I analyze.py neurons.jsonl [--neurons out.jsonl]`.
"""
import json
import random
import sys

SEED = 20261101
DRAWS = 200
MIN_NEW = 8
ALPHA = 0.05


def square(s):
    return ord(s[0]) - ord("a"), int(s[1]) - 1


def geom(a, b):
    """1 - (cheb(from) + cheb(to)) / 14 on the move's first 4 characters."""
    fa, ta, fb, tb = square(a[0:2]), square(a[2:4]), square(b[0:2]), square(b[2:4])
    cheb = lambda p, q: max(abs(p[0] - q[0]), abs(p[1] - q[1]))
    return 1.0 - (cheb(fa, fb) + cheb(ta, tb)) / 14.0


def exact(a, b):
    return 1.0 if a == b else 0.0


def load(path):
    order, neurons = [], {}
    for line in open(path):
        d = json.loads(line)
        if d["kind"] == "checkpoint":
            assert d["schema"] == 1 and d["config"]["top_k"] == 64, d["config"]
            order.append(d["checkpoint"])
        elif d["kind"] == "neuron":
            neurons.setdefault(d["checkpoint"], {})[d["neuron"]] = d
    assert len(order) == 8, order
    return order, [neurons[c] for c in order]


_SIM, _SET = {}, {}


_SET = {}


def scorer(base, sim):
    """m -> mean over b in base of sim(m, b), exactly, O(1) per call after an O(64 x 64) build.
    geom is separable: mean sim = 1 - (mean cheb(from) + mean cheb(to)) / 14."""
    key = (id(base), sim.__name__)
    if key not in _SET:
        labels = [e["label"] for e in base]
        if sim is geom:
            cheb = lambda p, q: max(abs(p[0] - q[0]), abs(p[1] - q[1]))
            sqs = [(f, r) for f in range(8) for r in range(8)]
            fr = [square(b[0:2]) for b in labels]
            to = [square(b[2:4]) for b in labels]
            mf = {q: sum(cheb(q, x) for x in fr) / len(fr) for q in sqs}
            mt = {q: sum(cheb(q, x) for x in to) / len(to) for q in sqs}
            f = lambda m: 1.0 - (mf[square(m[0:2])] + mt[square(m[2:4])]) / 14.0
        else:
            counts = {}
            for b in labels:
                counts[b] = counts.get(b, 0) + 1
            f = lambda m: counts.get(m, 0) / len(labels)
        _SET[key] = (base, f)
    return _SET[key][1]


def score(members, base, sim):
    """Sum over members of the mean sim to the base set, and the count."""
    f = scorer(base, sim)
    return sum(f(m) for m in members), len(members)


def run(order, cks, pole, sim, only=None, only_t=None):
    ids = sorted(cks[0])
    rng = random.Random(SEED)
    out = []
    per_t = [[0, 0] for _ in range(len(cks) - 1)]  # [neurons with any new, new members]
    for n in ids:
        new_by_t = []
        for t in range(len(cks) - 1):
            old = {e["id"] for e in cks[t][n][pole]}
            new = [e["label"] for e in cks[t + 1][n][pole] if e["id"] not in old]
            if only_t is not None and t != only_t:
                new = []
            new_by_t.append(new)
            per_t[t][0] += bool(new)
            per_t[t][1] += len(new)
        total = sum(len(x) for x in new_by_t)
        # Draws happen for every neuron (eligible or not) so the PRNG stream is fixed by neuron order.
        own_s = sum(score(new, cks[t][n][pole], sim)[0] for t, new in enumerate(new_by_t) if new)
        others = [x for x in ids if x != n]
        others = [x for x in ids if x != n]
        ctrl = []
        for _ in range(DRAWS):
            s = 0.0
            for t, new in enumerate(new_by_t):
                m = rng.choice(others)
                if new:
                    s += score(new, cks[t][m][pole], sim)[0]
            ctrl.append(s / total if total else 0.0)
        if only is not None and n not in only:
            continue
        own = own_s / total if total else 0.0
        eligible = total >= MIN_NEW
        p = (1 + sum(c >= own for c in ctrl)) / (DRAWS + 1)
        out.append({"neuron": n, "new": total, "eligible": eligible, "own": own,
                    "ctrl_mean": sum(ctrl) / DRAWS, "p": p, "pass": eligible and p < ALPHA})
    el = [r for r in out if r["eligible"]]
    passed = sum(r["pass"] for r in el)
    frac = passed / len(el) if el else 0.0
    n_all = len(out)
    if only is None and len(el) < 64:
        verdict = "VOID"
    else:
        verdict = "YES" if frac >= 0.80 else "NO" if frac <= 0.50 else "INCONCLUSIVE"
    summary = {"neurons": n_all, "eligible": len(el), "excluded": n_all - len(el), "pass": passed,
               "pass_frac": round(frac, 4), "verdict": verdict,
               "own_mean": round(sum(r["own"] for r in el) / max(len(el), 1), 4),
               "ctrl_mean": round(sum(r["ctrl_mean"] for r in el) / max(len(el), 1), 4),
               "per_transition": [{"from": order[t], "to": order[t + 1], "neurons_with_new": a, "new_members": b}
                                  for t, (a, b) in enumerate(per_t)]}
    return summary, out


def main():
    path = sys.argv[1]
    nout = sys.argv[sys.argv.index("--neurons") + 1] if "--neurons" in sys.argv else None
    order, cks = load(path)
    last = cks[-1]
    neg_dom = {n for n, d in last.items() if abs(d["hist"]["min"]) > abs(d["hist"]["max"])}
    res, rows = {"input": path, "checkpoints": order}, []
    for name, pole, sim, only in [("primary_geom_pos", "pos", geom, None),
                                  ("secondary_exact_pos", "pos", exact, None),
                                  ("secondary_geom_neg_negdominant", "neg", geom, neg_dom)]:
        s, r = run(order, cks, pole, sim, only)
        if only is not None:
            s["verdict"] = "reported only (" + s["verdict"] + ")"
        res[name] = s
        rows += [dict(x, measure=name) for x in r]
    # Secondary (c): the primary measure on one transition at a time (own PRNG stream each).
    res["primary_by_transition"] = []
    for t in range(len(order) - 1):
        s, _ = run(order, cks, "pos", geom, None, t)
        res["primary_by_transition"].append({"to": order[t + 1], "eligible": s["eligible"], "pass": s["pass"],
                                             "pass_frac": s["pass_frac"], "own_mean": s["own_mean"],
                                             "ctrl_mean": s["ctrl_mean"]})
    res["negative_dominant"] = sorted(neg_dom)
    # Sink coordinate of z per checkpoint (D7), and that neuron's primary row.
    sinks = []
    for line in open(path):
        d = json.loads(line)
        if d["kind"] == "checkpoint":
            z = [l for l in d["layers"] if l["name"] == "z"][0]
            sinks.append({"checkpoint": d["checkpoint"], "coord": z["coord"], "share": round(z["share"], 4)})
    res["z_sink"] = sinks
    res["sink_rows"] = [x for x in rows if x["measure"] == "primary_geom_pos" and x["neuron"] in {s["coord"] for s in sinks}]
    print(json.dumps(res))
    if nout:
        with open(nout, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main()

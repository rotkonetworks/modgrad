"""T-growth2 analysis (docs/design/grown-not-designed.md §3, "T-growth2: fixed choices").

Reads one seed directory written by run.sh: `neurons.jsonl` (`episodes inspect`, schema 1, top-k 64, 8
checkpoints in training order), `positions.jsonl` (the `--positions` side file: exemplar id -> FEN) and
`bc.log` (held-out move match per checkpoint). Prints one JSON line. Primary similarity: Jaccard of the
two boards' piece-square sets in the side-to-move (POV) frame. Secondary, reported only: game phase,
move geometry (T-growth's measure), the negative pole of negative-dominant neurons, per-transition rates.

    python3 -I analyze.py seed0 [--neurons rows.jsonl]
    python3 -I analyze.py --selftest
"""
import json
import random
import re
import sys

import numpy as np

SEED = 20261101
DRAWS = 200
MIN_NEW = 8
ALPHA = 0.05
YOUNG_BAR = 0.125  # final held-out tick-8 move match must reach this, or the run is VOID (young)
ROLES = "pnbrqk"
PHASE_W = {"n": 1, "b": 1, "r": 2, "q": 4}


def pov_set(fen):
    """Piece-square set of a FEN in the side-to-move frame: when Black is to move the board is mirrored
    vertically and colours swapped (as the network's POV encoding does). Element = (own, role, square),
    as an index in 0..768: own pieces 0..383, opponent's 384..767; square a1 = 0."""
    board, stm = fen.split()[0], fen.split()[1]
    out = set()
    for r_i, row in enumerate(board.split("/")):
        rank = 7 - r_i
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            white = ch.isupper()
            own = white == (stm == "w")
            rk = rank if stm == "w" else 7 - rank
            out.add((0 if own else 384) + ROLES.index(ch.lower()) * 64 + rk * 8 + f)
            f += 1
    return out


def phase(fen):
    """Non-pawn material, N=B=1, R=2, Q=4, both sides, clamped to 0..24 (24 = all of it on the board)."""
    return min(24, sum(PHASE_W.get(ch.lower(), 0) for ch in fen.split()[0] if ch.isalpha()))


def mirror_fen(fen):
    """The colour-flipped mirror of a position (same position for the side to move)."""
    p = fen.split()
    board = "/".join(row.swapcase() for row in reversed(p[0].split("/")))
    stm = "b" if p[1] == "w" else "w"
    cas = "".join(sorted(p[2].swapcase(), key="KQkq".index)) if p[2] != "-" else "-"
    ep = p[3] if p[3] == "-" else p[3][0] + str(9 - int(p[3][1]))
    return " ".join([board, stm, cas, ep] + p[4:])


def selftest():
    fens = ["rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2",
            "r3k2r/8/8/8/8/8/8/R3K2R b Kq - 5 20",
            "8/8/8/8/3pP3/8/8/4K2k b - e3 0 40",
            "4k3/8/8/8/8/8/1Q6/4K2R w K - 0 30"]
    for f in fens:
        assert pov_set(f) == pov_set(mirror_fen(f)), f
        assert phase(f) == phase(mirror_fen(f)), f
        assert len(pov_set(f)) == sum(ch.isalpha() for ch in f.split()[0]), f
    # Start position: own pawns on rank 2 (a2 = 8) whichever side moves.
    s = pov_set(fens[0])
    assert all(ROLES.index("p") * 64 + 8 + f in s for f in range(8))
    assert phase(fens[0]) == 24 and phase(fens[3]) == 0 and phase(fens[4]) == 6
    a, b = pov_set(fens[0]), pov_set(fens[1])
    assert len(a & b) / len(a | b) == 30 / 34
    print("selftest ok", file=sys.stderr)


def square(s):
    return ord(s[0]) - ord("a"), int(s[1]) - 1


def load(d):
    order, neurons, sinks = [], {}, []
    for line in open(f"{d}/neurons.jsonl"):
        x = json.loads(line)
        if x["kind"] == "checkpoint":
            assert x["schema"] == 1 and x["config"]["top_k"] == 64, x["config"]
            order.append(x["checkpoint"])
            z = [l for l in x["layers"] if l["name"] == "z"][0]
            sinks.append({"checkpoint": x["checkpoint"], "coord": z["coord"], "share": round(z["share"], 4)})
        elif x["kind"] == "neuron":
            neurons.setdefault(x["checkpoint"], {})[x["neuron"]] = x
    assert len(order) == 8, order
    pos = [json.loads(l) for l in open(f"{d}/positions.jsonl")]
    match = {int(m.group(1)): float(m.group(2))
             for m in re.finditer(r"checkpoint step (\d+) eval_match@\d+ ([0-9.]+)", open(f"{d}/bc.log").read())}
    return order, [neurons[c] for c in order], pos, sinks, match


def matrices(pos):
    """Similarity matrices over the held-out positions, in side-file order (float32, n x n)."""
    n = len(pos)
    x = np.zeros((n, 768), dtype=np.float32)
    for i, p in enumerate(pos):
        x[i, list(pov_set(p["fen"]))] = 1.0
    inter = x @ x.T
    cnt = x.sum(1)
    jac = inter / (cnt[:, None] + cnt[None, :] - inter)
    del inter
    ph = np.array([phase(p["fen"]) for p in pos], dtype=np.float32)
    phs = 1.0 - np.abs(ph[:, None] - ph[None, :]) / 24.0
    fr = np.array([square(p["label"][0:2]) for p in pos], dtype=np.int16)
    to = np.array([square(p["label"][2:4]) for p in pos], dtype=np.int16)
    cheb = lambda a: np.maximum(np.abs(a[:, None, 0] - a[None, :, 0]), np.abs(a[:, None, 1] - a[None, :, 1]))
    geo = (1.0 - (cheb(fr) + cheb(to)) / 14.0).astype(np.float32)
    return {"jaccard": jac.astype(np.float32), "phase": phs.astype(np.float32), "geom": geo}, ph


def run(order, cks, idx, pole, sim, only=None, only_t=None):
    """T-growth's pipeline with a similarity matrix: new members of each neuron, scored by their mean
    similarity to the neuron's own previous top-64 (own) and to a random other neuron's (control)."""
    ids = sorted(cks[0])
    base = [{n: np.array([idx[e["id"]] for e in cks[t][n][pole]]) for n in ids} for t in range(len(cks))]
    colmean = {}

    def mean_to(t, m):  # mean similarity of every position to base set (t, m)
        if (t, m) not in colmean:
            colmean[(t, m)] = sim[:, base[t][m]].mean(1)
        return colmean[(t, m)]

    rng = random.Random(SEED)
    out = []
    per_t = [[0, 0] for _ in range(len(cks) - 1)]
    for n in ids:
        new_by_t = []
        for t in range(len(cks) - 1):
            old = {e["id"] for e in cks[t][n][pole]}
            new = np.array([idx[e["id"]] for e in cks[t + 1][n][pole] if e["id"] not in old], dtype=np.int64)
            if only_t is not None and t != only_t:
                new = new[:0]
            new_by_t.append(new)
            per_t[t][0] += bool(len(new))
            per_t[t][1] += len(new)
        total = sum(len(x) for x in new_by_t)
        own_s = sum(float(mean_to(t, n)[new].sum()) for t, new in enumerate(new_by_t) if len(new))
        others = [x for x in ids if x != n]
        ctrl = []
        for _ in range(DRAWS):  # draws for every neuron, so the PRNG stream is fixed by neuron order
            s = 0.0
            for t, new in enumerate(new_by_t):
                m = rng.choice(others)
                if len(new):
                    s += float(mean_to(t, m)[new].sum())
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
    if only is None and len(el) < 64:
        verdict = "VOID"
    else:
        verdict = "YES" if frac >= 0.80 else "NO" if frac <= 0.50 else "INCONCLUSIVE"
    summary = {"neurons": len(out), "eligible": len(el), "excluded": len(out) - len(el), "pass": passed,
               "pass_frac": round(frac, 4), "verdict": verdict,
               "own_mean": round(sum(r["own"] for r in el) / max(len(el), 1), 4),
               "ctrl_mean": round(sum(r["ctrl_mean"] for r in el) / max(len(el), 1), 4),
               "own_gt_ctrl_mean": round(sum(r["own"] > r["ctrl_mean"] for r in el) / max(len(el), 1), 4),
               "median_p": float(np.median([r["p"] for r in el])) if el else None,
               "per_transition": [{"to": order[t + 1], "neurons_with_new": a, "new_members": b}
                                  for t, (a, b) in enumerate(per_t)]}
    return summary, out


def main():
    if "--selftest" in sys.argv:
        return selftest()
    selftest()
    d = sys.argv[1].rstrip("/")
    nout = sys.argv[sys.argv.index("--neurons") + 1] if "--neurons" in sys.argv else None
    order, cks, pos, sinks, match = load(d)
    idx = {p["id"]: i for i, p in enumerate(pos)}
    assert len(idx) == len(pos), "duplicate ids in the side file"
    for ck in cks:  # every exemplar id resolves to a board, and the labels agree
        for nrec in ck.values():
            for pole in ("pos", "neg"):
                for e in nrec[pole]:
                    assert pos[idx[e["id"]]]["label"] == e["label"], e
    steps = [int(c.split("_")[1]) for c in order]
    final = match.get(steps[-1])
    young = final is None or final < YOUNG_BAR
    sims, ph = matrices(pos)
    last = cks[-1]
    neg_dom = {n for n, x in last.items() if abs(x["hist"]["min"]) > abs(x["hist"]["max"])}
    res = {"input": d, "checkpoints": order, "eval_match": {str(s): match.get(s) for s in steps},
           "young_bar": YOUNG_BAR, "young": young}
    rows = []
    for name, pole, sim, only in [("primary_jaccard_pos", "pos", "jaccard", None),
                                  ("secondary_phase_pos", "pos", "phase", None),
                                  ("secondary_geom_pos", "pos", "geom", None),
                                  ("secondary_jaccard_neg_negdominant", "neg", "jaccard", neg_dom)]:
        s, r = run(order, cks, idx, pole, sims[sim], only)
        if only is not None or name != "primary_jaccard_pos":
            s["verdict"] = "reported only (" + s["verdict"] + ")"
        res[name] = s
        rows += [dict(x, measure=name) for x in r]
    if young:
        res["primary_jaccard_pos"]["verdict"] = "VOID (young: final eval_match %s < %s; rule would say %s)" % (
            final, YOUNG_BAR, res["primary_jaccard_pos"]["verdict"])
    res["primary_by_transition"] = []
    for t in range(len(order) - 1):
        s, _ = run(order, cks, idx, "pos", sims["jaccard"], None, t)
        res["primary_by_transition"].append({"to": order[t + 1], "eligible": s["eligible"], "pass": s["pass"],
                                             "pass_frac": s["pass_frac"], "own_mean": s["own_mean"],
                                             "ctrl_mean": s["ctrl_mean"]})
    res["negative_dominant"] = sorted(neg_dom)
    res["z_sink"] = sinks
    sink_ids = {s["coord"] for s in sinks}
    res["sink_rows"] = [x for x in rows if x["neuron"] in sink_ids and x["measure"].endswith("_pos")]
    # Mean phase of each sink neuron's top-64 per checkpoint (a reading aid for the D7 sink).
    res["sink_phase"] = {str(n): [round(float(ph[[idx[e["id"]] for e in ck[n]["pos"]]].mean()), 2) for ck in cks]
                         for n in sorted(sink_ids)}
    res["all_positions_phase_mean"] = round(float(ph.mean()), 2)
    print(json.dumps(res))
    if nout:
        with open(nout, "w") as f:
            for x in rows:
                f.write(json.dumps(x) + "\n")


if __name__ == "__main__":
    main()

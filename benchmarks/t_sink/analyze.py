"""T-sink analysis (docs/design/grown-not-designed.md §3, "T-sink: pre-registration").

Reads base/seedS and ln/seedS (each: neurons.jsonl from `episodes inspect`, 8 checkpoints in training order,
positions.jsonl, bc.log, bc.json). Prints one JSON line per (arm, seed), then one verdict line.

    python3 -I analyze.py [DIR]        (DIR defaults to this script's directory)

Primary (a): z sink share at the last checkpoint (inspect's LayerSink for state z). Guard (b): held-out
tick-8 move match at the last checkpoint. Rule: YES if in all 3 seeds S_ln < 0.15 and S_ln < S_base and
M_ln >= M_base - 0.010; NO if S_ln > 0.30 in any seed or S_ln >= S_base in >= 2 seeds; else INCONCLUSIVE.
Secondaries: z sink curve and max, max over states, z erank, double-negative share, T-growth2 Jaccard and
phase pass shares (benchmarks/t_growth2/analyze.py, unchanged), play.
"""
import json
import os
import re
import subprocess
import sys

SEEDS = (0, 1, 2)
ARMS = ("base", "ln")
YES_BAR, NO_BAR, GUARD = 0.15, 0.30, 0.010
HERE = os.path.dirname(os.path.abspath(__file__))
TG2 = os.path.join(HERE, "..", "t_growth2", "analyze.py")


def load(d):
    cks, order = {}, []
    with open(os.path.join(d, "neurons.jsonl")) as f:
        for line in f:
            x = json.loads(line)
            c = x["checkpoint"]
            if x["kind"] == "checkpoint":
                order.append(c)
                cks[c] = {"layers": x["layers"], "health": x.get("health", []), "neurons": []}
            else:
                cks[c]["neurons"].append(x)
    match = {}
    with open(os.path.join(d, "bc.log")) as f:
        for line in f:
            m = re.search(r"checkpoint step (\d+) eval_match@\d+ ([0-9.]+)", line)
            if m:
                match[int(m.group(1))] = float(m.group(2))
    with open(os.path.join(d, "bc.json")) as f:
        bc = json.loads(f.read().strip().splitlines()[-1])
    return order, cks, match, bc


def arm_seed(d):
    order, cks, match, bc = load(d)
    last = cks[order[-1]]
    step = int(order[-1].split("_")[1])
    assert len(order) == 8 and step == 48000, (d, order)
    sinks = {l["name"]: l for l in last["layers"]}
    z_curve = [next(l for l in cks[c]["layers"] if l["name"] == "z") for c in order]
    health = {h["name"]: h for h in last["health"]}
    assert "z" in health, "%s: no health fields (inspect must be the T-sink binary)" % d
    regimes = [n["regimes"] for n in last["neurons"]]
    assert len(regimes) == 128 and all(r is not None for r in regimes)
    dneg = sum(r[3] / sum(r) for r in regimes) / len(regimes)
    tg2 = json.loads(subprocess.run([sys.executable, "-I", TG2, d], check=True, capture_output=True,
                                    text=True).stdout.strip().splitlines()[-1])
    strength = {opp: {k: bc["strength"]["vs_" + opp][k]["outcome_mean"] for k in ("model_k1", "model_k8")}
                for opp in ("random", "greedy")}
    return {
        "dir": d,
        "z_sink_share": z_curve[-1]["share"], "z_sink_coord": z_curve[-1]["coord"],
        "eval_match": match[step],
        "z_sink_curve": [round(l["share"], 4) for l in z_curve],
        "z_sink_coords": [l["coord"] for l in z_curve],
        "z_sink_max": max(l["share"] for l in z_curve),
        "state_sinks": {k: {"share": round(v["share"], 4), "coord": v["coord"]} for k, v in sinks.items()},
        "max_over_states": max(((v["share"], k) for k, v in sinks.items())),
        "z_erank": health["z"]["erank"], "z_erank_exact": health["z"]["erank_exact"],
        "erank": {k: round(h["erank"], 3) for k, h in health.items()},
        "dneg_share": dneg,
        "jaccard_pass_frac": tg2["primary_jaccard_pos"]["pass_frac"],
        "jaccard_eligible": tg2["primary_jaccard_pos"]["eligible"],
        "phase_pass_frac": tg2["secondary_phase_pos"]["pass_frac"],
        "geom_pass_frac": tg2["secondary_geom_pos"]["pass_frac"],
        "sink_phase": tg2["sink_phase"], "all_positions_phase_mean": tg2["all_positions_phase_mean"],
        "eval_match_curve": tg2["eval_match"],
        "play_mean": strength, "loss_ema": bc["loss_ema"], "train_secs": bc["train_secs"],
    }


def verdict(r):
    rows = []
    for s in SEEDS:
        b, l = r[("base", s)], r[("ln", s)]
        rows.append({"seed": s, "S_base": b["z_sink_share"], "S_ln": l["z_sink_share"],
                     "M_base": b["eval_match"], "M_ln": l["eval_match"],
                     "below_bar": l["z_sink_share"] < YES_BAR, "below_base": l["z_sink_share"] < b["z_sink_share"],
                     "guard": l["eval_match"] >= b["eval_match"] - GUARD,
                     "d_jaccard_pts": round(100 * (l["jaccard_pass_frac"] - b["jaccard_pass_frac"]), 1),
                     "erank_ratio": round(l["z_erank"] / b["z_erank"], 3)})
    if any(x["S_ln"] > NO_BAR for x in rows) or sum(not x["below_base"] for x in rows) >= 2:
        v = "NO"
    elif all(x["below_bar"] and x["below_base"] and x["guard"] for x in rows):
        v = "YES"
    else:
        v = "INCONCLUSIVE"
    legible = v == "YES" and sum(x["d_jaccard_pts"] >= 10 for x in rows) >= 2
    return {"verdict": v, "legibility_claimed": legible, "per_seed": rows}


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else HERE
    r = {}
    for arm in ARMS:
        for s in SEEDS:
            r[(arm, s)] = arm_seed(os.path.join(root, arm, "seed%d" % s))
            print(json.dumps(dict(arm=arm, seed=s, **r[(arm, s)])))
    print(json.dumps(verdict(r)))


if __name__ == "__main__":
    main()

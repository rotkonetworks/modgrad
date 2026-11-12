"""BP-1 scorer (docs/design/blindfold-chess.md, "## BP-1: blindfold play"). Stdlib only.

    python3 -I primary_bp1.py DIR [--field drop_fast|drop_deep]

DIR holds the `reward_check --per-position` output (`per_position*.jsonl`, all files are merged; rows
{policy, i, fen, move, drop_fast, drop_deep}) and the eval set `eval_positions.jsonl` that `bp1_play` wrote
(looked up in DIR, then in DIR/..): its row i is position i of the audit, with `ply` and `in_train`.

Policy names (the NAME of `reward_check --policy-file NAME=FILE`):
    TEACHER, UNIFORM                                  one policy each (the teacher argmax; a uniform random legal move)
    BLIND-SLOT-S{s} BLIND-GRU-S{s} SEEN-S{s} BLIND-SLOT-RL-S{s} SEEN-RL-S{s}    seed s = 0, 1, 2

Reward = the move's win-probability drop is < 0.05. The registered measure is Stockfish at 20,000 nodes
(`--field drop_fast`, reward_check's `--fast 20000`); `--field drop_deep` scores the deep audit instead.
Every contrast is paired per position (mean of the seeds per position first), s.e. over positions.
Everything is printed twice: on all 300 positions, and with the positions that also occur in train games removed.
Arms or seeds that are missing are skipped and reported; a verdict that needs them says so.
"""
import json, sys, os, glob, math, re, collections

DROP = 0.05
SEEDS_REGISTERED = 3
ARMS = ["BLIND-SLOT", "BLIND-GRU", "SEEN", "BLIND-SLOT-RL", "SEEN-RL"]
BINS = [("9-20", 9, 20), ("21-30", 21, 30), ("31-40", 31, 40)]


def load(d, field):
    ev_path = next((p for p in (os.path.join(d, "eval_positions.jsonl"), os.path.join(d, "..", "eval_positions.jsonl")) if os.path.exists(p)), None)
    if ev_path is None:
        sys.exit(f"{d}: no eval_positions.jsonl (here or in the parent directory)")
    ev = [json.loads(l) for l in open(ev_path) if l.strip()]
    key = lambda f: " ".join(f.split()[:4])
    files = sorted(glob.glob(os.path.join(d, "per_position*.jsonl")))
    if not files:
        sys.exit(f"{d}: no per_position*.jsonl (reward_check --per-position output)")
    reward = collections.defaultdict(dict)  # policy -> i -> 0/1
    for fn in files:
        for l in open(fn):
            if not l.strip():
                continue
            r = json.loads(l)
            if r["policy"] in ("BEST", "GREEDY", "RANDOM"):
                continue  # reward_check's built-ins are not BP-1 policies
            i = r["i"]
            if i >= len(ev) or key(r["fen"]) != key(ev[i]["fen"]):
                sys.exit(f"{fn}: row {r['policy']} i={i}: position differs from eval_positions.jsonl")
            reward[r["policy"]][i] = 1.0 if r[field] < DROP else 0.0
    return ev, reward


def seed_policies(reward, arm, n):
    pat = re.compile("^" + re.escape(arm) + r"-S(\d+)$")
    out = []
    for p in sorted(reward):
        if pat.match(p) and len(reward[p]) == n:
            out.append(p)
        elif pat.match(p):
            print(f"  (skipping {p}: {len(reward[p])} of {n} positions)")
    return out


def mean_over_seeds(reward, arm, idx, n):
    ps = seed_policies(reward, arm, n)
    if not ps:
        return None, []
    return [sum(reward[p][i] for p in ps) / len(ps) for i in idx], ps


def paired(a, b):
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    md = sum(d) / n
    se = math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n) if n > 1 else float("nan")
    return md, se


def report(ev, reward, title, keep):
    idx = [i for i in range(len(ev)) if keep(ev[i])]
    n = len(idx)
    print(f"\n{'=' * 78}\n{title}: {n} positions\n{'=' * 78}")
    if n == 0:
        return
    M = {}
    seeds = {}
    for arm in ARMS:
        M[arm], seeds[arm] = mean_over_seeds(reward, arm, idx, len(ev))
    for single in ("TEACHER", "UNIFORM"):
        M[single] = [reward[single][i] for i in idx] if single in reward and len(reward[single]) == len(ev) else None
    rate = lambda v: sum(v) / len(v)

    print("\nReward rate (share of positions where the chosen move loses < 0.05)")
    for name in ["TEACHER", "UNIFORM"] + ARMS:
        if M.get(name) is None:
            print(f"  {name:14s} missing")
            continue
        if name in ARMS:
            per = " ".join(f"s{p.rsplit('-S', 1)[1]} {rate([reward[p][i] for i in idx]):.3f}" for p in seeds[name])
            flag = "" if len(seeds[name]) == SEEDS_REGISTERED else f"  [{len(seeds[name])} of {SEEDS_REGISTERED} seeds]"
            print(f"  {name:14s} {rate(M[name]):.3f}   ({per}){flag}")
        else:
            print(f"  {name:14s} {rate(M[name]):.3f}")

    print("\nValidity")
    valid = True
    if M["TEACHER"] is None:
        print("  teacher >= 0.90: cannot check (TEACHER missing)")
        valid = None
    else:
        ok = rate(M["TEACHER"]) >= 0.90
        print(f"  teacher reward rate {rate(M['TEACHER']):.3f} >= 0.90: {'ok' if ok else 'FAILS'}")
        valid = valid and ok
    if M["SEEN"] is None or M["UNIFORM"] is None:
        print("  SEEN >= UNIFORM + 0.15: cannot check (missing SEEN or UNIFORM)")
        valid = None if valid is not False else valid
    else:
        ok = rate(M["SEEN"]) >= rate(M["UNIFORM"]) + 0.15
        print(f"  SEEN {rate(M['SEEN']):.3f} >= UNIFORM {rate(M['UNIFORM']):.3f} + 0.15: {'ok' if ok else 'FAILS'}")
        valid = valid and ok if valid is not None else (None if ok else False)
    print(f"  -> {'VALID' if valid else ('INVALID: the verdicts below do not stand' if valid is False else 'not fully checkable')}")

    def contrast(a, b, ids=None):
        if M.get(a) is None or M.get(b) is None:
            return None
        return paired(M[a], M[b])

    print("\nPrimary: BLIND-SLOT - SEEN (does carried state suffice to act?)")
    r = contrast("BLIND-SLOT", "SEEN")
    if r is None:
        print("  n/a (arm missing)")
    else:
        md, se = r
        word = "CARRIED STATE PLAYS" if md >= -0.03 else ("NO" if md <= -0.08 else "INCONCLUSIVE")
        print(f"  {md:+.3f} (s.e. {se:.3f}; BLIND-SLOT {rate(M['BLIND-SLOT']):.3f}, SEEN {rate(M['SEEN']):.3f})  -> {word}")
        print("  rule: >= -0.03 CARRIED STATE PLAYS; <= -0.08 NO; else INCONCLUSIVE")

    print("\nSecond: BLIND-SLOT - BLIND-GRU (routing)")
    r = contrast("BLIND-SLOT", "BLIND-GRU")
    if r is None:
        print("  n/a (arm missing)")
    else:
        md, se = r
        hit = md >= 0.05 and md > 2 * se
        print(f"  {md:+.3f} (s.e. {se:.3f}; BLIND-GRU {rate(M['BLIND-GRU']):.3f})  -> {'ROUTING MATTERS FOR PLAY' if hit else 'bar not met (>= +0.05 and > 2 s.e.); no verdict word registered'}")

    print("\nThird: RL (each >= +0.05 and > 2 s.e.)")
    hits = []
    for a, b in (("BLIND-SLOT-RL", "BLIND-SLOT"), ("SEEN-RL", "SEEN")):
        r = contrast(a, b)
        if r is None:
            print(f"  {a} - {b}: n/a (arm missing)")
            hits.append(None)
            continue
        md, se = r
        hit = md >= 0.05 and md > 2 * se
        hits.append(hit)
        print(f"  {a} - {b}: {md:+.3f} (s.e. {se:.3f})  {'meets the bar' if hit else 'bar not met'}")
    if all(h is True for h in hits):
        print("  -> RL HELPS")
    elif any(h is None for h in hits):
        print("  -> not decidable (arm missing)")
    else:
        print("  -> RL does not help by the registered rule (both pairs must meet the bar)")

    print("\nBy ply (reward rate; n positions in the bin)")
    cols = [(nm, [j for j, i in enumerate(idx) if lo <= ev[i]["ply"] <= hi]) for nm, lo, hi in BINS]
    print("  " + f"{'':14s}" + "".join(f"{nm + ' (' + str(len(js)) + ')':>14s}" for nm, js in cols))
    for name in ["TEACHER", "UNIFORM"] + ARMS:
        if M.get(name) is None:
            continue
        print("  " + f"{name:14s}" + "".join(f"{(rate([M[name][j] for j in js]) if js else float('nan')):14.3f}" for _, js in cols))
    for a, b in (("BLIND-SLOT", "SEEN"), ("BLIND-SLOT", "BLIND-GRU"), ("BLIND-SLOT-RL", "BLIND-SLOT"), ("SEEN-RL", "SEEN")):
        if M.get(a) is None or M.get(b) is None:
            continue
        cells = []
        for _, js in cols:
            if len(js) > 1:
                md, se = paired([M[a][j] for j in js], [M[b][j] for j in js])
                cells.append(f"{md:+.3f}±{se:.3f}")
            else:
                cells.append("n/a")
        print("  " + f"{a + ' - ' + b:32s}" + "".join(f"{c:>16s}" for c in cells))


def main():
    args = [a for a in sys.argv[1:]]
    field = "drop_fast"
    if "--field" in args:
        k = args.index("--field")
        field = args[k + 1]
        del args[k:k + 2]
    if len(args) != 1 or field not in ("drop_fast", "drop_deep"):
        sys.exit(__doc__)
    ev, reward = load(args[0], field)
    print(f"BP-1 scorer | reward = {field} < {DROP} | policies: {', '.join(sorted(reward))}")
    print(f"eval positions: {len(ev)}, of which {sum(e['in_train'] for e in ev)} also occur in train games (in_train)")
    report(ev, reward, "ALL EVAL POSITIONS", lambda e: True)
    report(ev, reward, "WITHOUT in_train POSITIONS", lambda e: not e["in_train"])


if __name__ == "__main__":
    main()

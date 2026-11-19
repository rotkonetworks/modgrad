#!/usr/bin/env python3
"""VAR-2 scorer (docs/design/var2-generated-wordings.md, Rules).
   python3 -I primary_var2.py DIR [WORDINGS_SHA256_FILE [VOCAB_SHA256_FILE]]
DIR holds rows.jsonl and summary.json (from `var2 --out DIR`). The hash files default to benchmarks/var2/wordings.sha256
(next to this script) and benchmarks/ent1b/vocab/vocab.sha256. Stdlib only."""
import sys, json, math, os
from collections import defaultdict

D = sys.argv[1].rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
WHASH = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "wordings.sha256")
VHASH = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "ent1b", "vocab", "vocab.sha256")
rows = [json.loads(l) for l in open(D + "/rows.jsonl")]
S = json.load(open(D + "/summary.json")) if os.path.exists(D + "/summary.json") else {}
DROPS = ["FIFO", "SYM", "RL-DROP", "ORACLE-DROP"]
MS = [1.5, 2.0, 3.0]
DARMS = ["DISCOVERED-WIDE", "DISCOVERED-WIDE-V2"]
INF = float("inf")
mf = lambda r: INF if r["m"] == "inf" else float(r["m"])
mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
def se(xs):
    n = len(xs)
    if n < 2: return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)

def pooled(sel, k):
    e = sum(r[k + "_exact"] for r in sel); n = sum(r[k + "_n"] for r in sel)
    return 100 * e / n if n else float("nan")

def cell(sel):
    """mean combined / NOW / PAST (percent); each row is one (unit, policy)."""
    c = [100 * r["combined"] for r in sel]
    nw = [100 * r["now_exact"] / r["now_n"] for r in sel if r["now_n"]]
    pa = [100 * r["past_exact"] / r["past_n"] for r in sel if r["past_n"]]
    return mean(c), mean(nw), mean(pa)

def sel(arm=None, names=None, m=None, drop=None, domain=None):
    return [r for r in rows if (arm is None or r["arm"] == arm) and (names is None or r["names"] == names)
            and (m is None or mf(r) == m) and (drop is None or r["drop"] == drop) and (domain is None or r["domain"] == domain)]

def unit_scores(arm, names, m, drop, domain=None):
    d = defaultdict(list)
    for r in sel(arm, names, m, drop, domain): d[r["unit"]].append(100 * r["combined"])
    return {k: mean(v) for k, v in d.items()}

def paired(a, b):
    diffs = [a[k] - b[k] for k in a if k in b]
    return mean(diffs), se(diffs), len(diffs)

def read_hash(path):
    return open(path).read().split()[0].lower()

print("== (a) VALIDITY ==")
ok = True
orc = sel("ORACLE-WRITE", "renamed", INF)
no, pa = pooled(orc, "now"), pooled(orc, "past")
good = no == 100.0 and pa == 100.0; ok &= good
print(f"ORACLE-WRITE m=inf pooled exact (renamed Test): NOW {no:.1f}  PAST {pa:.1f}  -> {'OK' if good else 'FAIL (must be 100 / 100)'}")
for arm, want in [("GIVEN-LIST", 97.1), ("DISCOVERED-WIDE", 70.9)]:
    got = cell(sel(arm, "renamed", 2.0, "RL-DROP", "INVENTORY"))[0]
    good = abs(got - want) <= 0.5; ok &= good
    print(f"{arm} (renamed) INVENTORY combined, m=2, RL-DROP: {got:.1f}  vs ENT-1b {want}  ({got-want:+.2f}) -> {'OK' if good else 'OUTSIDE 0.5 (ENT-1b not reproduced)'}")
for what, path, key in [("wordings", WHASH, "wordings_sha256"), ("vocabulary", VHASH, "vocab_sha256")]:
    try:
        committed = read_hash(path)
        got = str(S.get(key, "")).lower()
        good = got == committed and not S.get("smoke"); ok &= good
        print(f"{what} hash: run {got[:16]}..  committed {committed[:16]}..  -> {'OK' if good else 'MISMATCH (or smoke run)'}")
    except OSError as e:
        ok = False
        print(f"{what} hash: cannot read {path}: {e} -> FAIL")
print("VALIDITY:", "PASS" if ok else "FAIL (the run is void)")

print("\n== (b) TABLES ==  (combined / NOW / PAST, percent, mean per row; learned arms over write seeds and CEM seeds)")
CELLS = [("ORACLE-WRITE", "renamed"), ("GIVEN-LIST", "original"), ("GIVEN-LIST", "renamed")] + [(a, "renamed") for a in DARMS]
def table(domain=None):
    for arm, names in CELLS:
        s = sel(arm, names, INF, domain=domain)
        if not s: continue
        print(f"-- {arm} / {names}" + (f" / {domain}" if domain else ""))
        print(f"   m=inf (no drop)  %5.1f / %5.1f / %5.1f" % cell(s))
        for m in MS:
            line = f"   m={m:<4}         "
            for d in DROPS:
                s = sel(arm, names, m, d, domain)
                if s: line += f" {d}: %5.1f/%5.1f/%5.1f |" % cell(s)
            print(line)
table()
for dom in ["PEOPLE", "INVENTORY"]:
    print(f"\n-- by domain: {dom} --")
    table(dom)

print("\n== (c) PRIMARY: INVENTORY, DISCOVERED-WIDE-V2 - GIVEN-LIST, combined, RL-DROP, m=2, renamed Test, paired by unit ==")
wv = unit_scores("DISCOVERED-WIDE", "renamed", 2.0, "RL-DROP", "INVENTORY")
v2 = unit_scores("DISCOVERED-WIDE-V2", "renamed", 2.0, "RL-DROP", "INVENTORY")
gv = unit_scores("GIVEN-LIST", "renamed", 2.0, "RL-DROP", "INVENTORY")
d, s, n = paired(v2, gv)
print(f"DISCOVERED-WIDE-V2 {mean(list(v2.values())):.1f}  GIVEN-LIST {mean(list(gv.values())):.1f}  diff {d:+.2f} points, s.e. {s:.2f}, n={n} INVENTORY units (each averaged over the 9 policies)")
if d >= -8: v = "THE ITEM LIST IS NOT NEEDED"
elif d <= -20: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v if ok else f"{v}  (but VALIDITY FAILED: the run is void)")

print("\n== (d) SECONDARY: INVENTORY, same cell, paired by unit ==")
d, s, n = paired(v2, wv)
print(f"DISCOVERED-WIDE-V2 - DISCOVERED-WIDE: {d:+.2f} points, s.e. {s:.2f}, n={n}")
helps = d >= 5 and d > 2 * s
print("WORDINGS HELP (>= +5 and > 2 s.e.):", "YES" if helps else "NO", f"({d:+.2f}, 2 s.e. = {2*s:.2f})")
for nm, a, b in [("DISCOVERED-WIDE - GIVEN-LIST", wv, gv)]:
    d, s, n = paired(a, b)
    print(f"{nm}: {d:+.2f} points, s.e. {s:.2f}, n={n}")
print("curve (INVENTORY, m=2, RL-DROP): DISCOVERED-WIDE %.1f | DISCOVERED-WIDE-V2 %.1f | GIVEN-LIST %.1f" % (mean(list(wv.values())), mean(list(v2.values())), mean(list(gv.values()))))

print("\n== (e) GUARD: PEOPLE, DISCOVERED-WIDE-V2 - DISCOVERED-WIDE, combined, RL-DROP, m=2, paired by unit ==")
pw = unit_scores("DISCOVERED-WIDE", "renamed", 2.0, "RL-DROP", "PEOPLE"); pv = unit_scores("DISCOVERED-WIDE-V2", "renamed", 2.0, "RL-DROP", "PEOPLE")
d, s, n = paired(pv, pw)
print(f"PEOPLE V2 {mean(list(pv.values())):.1f}  WIDE {mean(list(pw.values())):.1f}  diff {d:+.2f}, s.e. {s:.2f}, n={n} -> {'A COST (< -3)' if d < -3 else 'no cost'}")

print("\n== (f) DIAGNOSTIC: write recall on renamed Test split by the event line's form (summary.json), per write seed ==")
st = S.get("discovered_test_write_stats_renamed", [])
if st:
    print("  form 'held-out' = the index-3 wording (Log: ... for items); 'Train forms' = the three wordings Train also has at level 0")
    for dom in ["INVENTORY", "PEOPLE", "ALL"]:
        for arm in DARMS:
            x = sorted([r for r in st if r["arm"] == arm and r["domain"] == dom], key=lambda r: r["write_seed"])
            if not x: continue
            th = sum(r["true_changes_heldout_form"] for r in x); tt = sum(r["true_changes_train_forms"] for r in x)
            ph = sum(r["recall_heldout_form"] * r["true_changes_heldout_form"] for r in x) / max(th, 1)
            pt = sum(r["recall_train_forms"] * r["true_changes_train_forms"] for r in x) / max(tt, 1)
            per = " ".join(f"s{r['write_seed']}: {100*r['recall_train_forms']:.1f}/{100*r['recall_heldout_form']:.1f}" for r in x)
            print(f"{dom:9s} {arm:19s} recall Train forms {100*pt:5.1f}% (n={tt})  held-out form {100*ph:5.1f}% (n={th})   [by write seed, train/held-out: {per}]")
    print("(prediction, INVENTORY: WIDE 88/55, V2 93/85)")
    print("\n-- other write statistics (mean over write seeds) --")
    for arm in DARMS:
        for dom in ["ALL", "INVENTORY", "PEOPLE"]:
            x = [r for r in st if r["arm"] == arm and r["domain"] == dom]
            if not x: continue
            m = lambda k: mean([r[k] for r in x])
            print(f"{arm:19s} {dom:9s} recall {100*m('recall'):5.1f}%  precision {100*m('precision'):5.1f}%  writes/unit {m('writes_per_unit'):6.1f}  "
                  f"non-entity writes {m('non_entity_writes'):7.1f} ({100*m('share_non_entity_writes'):.1f}%)  spurious slots/unit {m('mean_spurious_slots_per_unit'):.2f}")
    for arm, o in S.get("train_candidates", {}).items():
        for dom, x in o.items():
            print(f"Train candidates {arm} {dom}: {x['candidates_per_unit']:.1f}/unit, positive share {100*x['positive_share']:.2f}%")
else:
    print("summary.json missing or without write statistics")
print(f"wordings in the run: {S.get('wordings_move')} move + {S.get('wordings_discard')} discard")
n_nopast = len({(r["domain"], r["unit"]) for r in rows if r["past_n"] == 0})
print(f"\nTest units with no PAST questions (scored on NOW alone): {n_nopast}")

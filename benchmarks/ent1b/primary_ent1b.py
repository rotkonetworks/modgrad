#!/usr/bin/env python3
"""ENT-1b scorer (docs/design/ent1b-wide-item-vocabulary.md, Rules).
   python3 -I primary_ent1b.py DIR [VOCAB_SHA256_FILE]
DIR holds rows.jsonl and summary.json. VOCAB_SHA256_FILE defaults to benchmarks/ent1b/vocab/vocab.sha256
next to this script. Stdlib only."""
import sys, json, math, os
from collections import defaultdict

D = sys.argv[1].rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
HASH_FILE = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "vocab", "vocab.sha256")
rows = [json.loads(l) for l in open(D + "/rows.jsonl")]
S = json.load(open(D + "/summary.json")) if os.path.exists(D + "/summary.json") else {}
DROPS = ["FIFO", "SYM", "RL-DROP", "ORACLE-DROP"]
MS = [1.5, 2.0, 3.0]
DARMS = ["DISCOVERED-12", "DISCOVERED-48", "DISCOVERED-WIDE"]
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

print("== (a) VALIDITY ==")
ok = True
orc = sel("ORACLE-WRITE", "renamed", INF)
no, pa = pooled(orc, "now"), pooled(orc, "past")
good = no == 100.0 and pa == 100.0; ok &= good
print(f"ORACLE-WRITE m=inf pooled exact (renamed Test): NOW {no:.1f}  PAST {pa:.1f}  -> {'OK' if good else 'FAIL (must be 100 / 100)'}")
for arm, names, want in [("DISCOVERED-12", "renamed", 64.3), ("GIVEN-LIST", "renamed", 87.1)]:
    got = cell(sel(arm, names, 2.0, "RL-DROP"))[0]
    good = abs(got - want) <= 0.5; ok &= good
    print(f"{arm} ({names}) combined, m=2, RL-DROP, both domains: {got:.1f}  vs ENT-1 {want}  ({got-want:+.2f}) -> {'OK' if good else 'OUTSIDE 0.5'}")
try:
    committed = open(HASH_FILE).read().split()[0].lower()
    got = str(S.get("vocab_sha256", "")).lower()
    good = got == committed and not S.get("smoke"); ok &= good
    print(f"vocabulary hash: run {got[:16]}..  committed {committed[:16]}..  -> {'OK' if good else 'MISMATCH (or smoke run)'}")
except OSError as e:
    ok = False
    print(f"vocabulary hash: cannot read {HASH_FILE}: {e} -> FAIL")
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

print("\n== (c) PRIMARY: INVENTORY, DISCOVERED-WIDE - GIVEN-LIST, combined, RL-DROP, m=2, renamed Test, paired by unit ==")
wv = unit_scores("DISCOVERED-WIDE", "renamed", 2.0, "RL-DROP", "INVENTORY")
gv = unit_scores("GIVEN-LIST", "renamed", 2.0, "RL-DROP", "INVENTORY")
d, s, n = paired(wv, gv)
print(f"DISCOVERED-WIDE {mean(list(wv.values())):.1f}  GIVEN-LIST {mean(list(gv.values())):.1f}  diff {d:+.2f} points, s.e. {s:.2f}, n={n} INVENTORY units (each averaged over the 9 policies)")
if d >= -8: v = "THE ITEM LIST IS NOT NEEDED"
elif d <= -25: v = "NO"
else: v = "INCONCLUSIVE"
print("VERDICT:", v if ok else f"{v}  (but VALIDITY FAILED: the run is void)")

print("\n== (d) SECONDARY: INVENTORY, same cell, paired by unit ==")
d12 = unit_scores("DISCOVERED-12", "renamed", 2.0, "RL-DROP", "INVENTORY")
d48 = unit_scores("DISCOVERED-48", "renamed", 2.0, "RL-DROP", "INVENTORY")
for nm, a, b in [("DISCOVERED-WIDE - DISCOVERED-12", wv, d12), ("DISCOVERED-48 - DISCOVERED-12", d48, d12), ("DISCOVERED-WIDE - DISCOVERED-48", wv, d48), ("DISCOVERED-48 - GIVEN-LIST", d48, gv), ("DISCOVERED-12 - GIVEN-LIST", d12, gv)]:
    d, s, n = paired(a, b)
    print(f"{nm}: {d:+.2f} points, s.e. {s:.2f}, n={n}")
d, s, n = paired(wv, d12)
print("VOCABULARY WIDTH HELPS (>= +15):", "YES" if d >= 15 else "NO", f"({d:+.2f})")
print("curve (INVENTORY, m=2, RL-DROP): DISCOVERED-12 %.1f | DISCOVERED-48 %.1f | DISCOVERED-WIDE %.1f | GIVEN-LIST %.1f" % (mean(list(d12.values())), mean(list(d48.values())), mean(list(wv.values())), mean(list(gv.values()))))

print("\n== (e) GUARD: PEOPLE, DISCOVERED-WIDE - DISCOVERED-12, combined, RL-DROP, m=2, paired by unit ==")
pw = unit_scores("DISCOVERED-WIDE", "renamed", 2.0, "RL-DROP", "PEOPLE"); p12 = unit_scores("DISCOVERED-12", "renamed", 2.0, "RL-DROP", "PEOPLE")
d, s, n = paired(pw, p12)
print(f"PEOPLE WIDE {mean(list(pw.values())):.1f}  DISCOVERED-12 {mean(list(p12.values())):.1f}  diff {d:+.2f}, s.e. {s:.2f}, n={n} -> {'A COST (< -3)' if d < -3 else 'no cost'}")

print("\n== (f) DISCOVERED write statistics on renamed Test (summary.json), mean over write seeds ==")
st = S.get("discovered_test_write_stats_renamed", [])
if st:
    for arm in DARMS:
        for dom in ["ALL", "INVENTORY", "PEOPLE"]:
            x = [r for r in st if r["arm"] == arm and r["domain"] == dom]
            if not x: continue
            m = lambda k: mean([r[k] for r in x])
            print(f"{arm:16s} {dom:9s} recall {100*m('recall'):5.1f}%  precision {100*m('precision'):5.1f}%  writes/unit {m('writes_per_unit'):6.1f}  "
                  f"non-entity writes {m('non_entity_writes'):7.1f} ({100*m('share_non_entity_writes'):.1f}%)  spurious slots/unit {m('mean_spurious_slots_per_unit'):.2f}")
    print("(recall on items alone = the INVENTORY rows)")
    for arm, o in S.get("train_candidates", {}).items():
        for dom, x in o.items():
            print(f"Train candidates {arm} {dom}: {x['candidates_per_unit']:.1f}/unit, positive share {100*x['positive_share']:.2f}%")
else:
    print("summary.json missing or without write statistics")
n_nopast = len({(r["domain"], r["unit"]) for r in rows if r["past_n"] == 0})
print(f"\nTest units with no PAST questions (scored on NOW alone): {n_nopast}")

"""RW-3c primary (rw3c-write-variety.md): RW-3's write policy retrained on training-only wordings (variety level 1).
Usage: python3 -I primary_rw3c.py RW3C_DIR RW3_DIR     (each holds rows.jsonl and decisions.txt)
Level 0 = RW3_DIR (RW-3's recorded rows); level 1 = RW3C_DIR (rw3_slots --variety 1)."""
import json, sys, math, collections, os, re
C1, C0 = sys.argv[1], sys.argv[2]
R1 = [json.loads(l) for l in open(os.path.join(C1, "rows.jsonl"))]
R0 = [json.loads(l) for l in open(os.path.join(C0, "rows.jsonl"))]
assert len(R1) == len(R0), (len(R1), len(R0))
assert all((a["unit"], a["domain"], a["kind"], a["question"], a["last"]) == (b["unit"], b["domain"], b["kind"], b["question"], b["last"]) for a, b in zip(R1, R0)), "Test questions differ between the two dirs"
print(f"variety in RW3C rows: {sorted({r.get('variety', 0) for r in R1})} | RW3 rows: {sorted({r.get('variety', 0) for r in R0})}")
A1, A0 = R1[0]["arms"], R0[0]["arms"]
def col(R, arms, name, key="exact"):
    ix = [i for i, a in enumerate(arms) if a == name or a.startswith(name + "-S")]
    return [sum(r[key][i] for i in ix) / len(ix) for r in R]
NAMES = ("ORACLE", "RULE-ALL", "RULE-FIRST", "SUP", "RL")
L1 = {n: col(R1, A1, n) for n in NAMES}
L0 = {n: col(R0, A0, n) for n in NAMES}

# validity
orc = [r for r in R1 if not r["exact"][A1.index("ORACLE")]]
rule_ok = all(L1[n][i] == L0[n][i] and R1[i]["exact"][A1.index(n)] == R0[i]["exact"][A0.index(n)] for n in ("RULE-ALL", "RULE-FIRST") for i in range(len(R1)))
diffs = {n: sum(L1[n][i] != L0[n][i] for i in range(len(R1))) for n in ("ORACLE", "RULE-ALL", "RULE-FIRST")}
print(f"VALIDITY ORACLE exact {100*(1-len(orc)/len(R1)):.2f}% ({len(orc)} misses); RULE-ALL / RULE-FIRST per-question rows identical to RW-3's: {rule_ok} (differing rows: {diffs['RULE-ALL']} / {diffs['RULE-FIRST']})")
valid = not orc and rule_ok
print(f"  -> {'valid' if valid else 'VOID'}")

def show(mask, label):
    n = sum(mask)
    f = lambda D, k: 100 * sum(v for v, m in zip(D[k], mask) if m) / max(n, 1)
    print(f"{label:22s} n={n:4d} | " + " | ".join(f"{k} {f(L1, k):.1f}" for k in NAMES) + f" || level 0: SUP {f(L0, 'SUP'):.1f} RL {f(L0, 'RL'):.1f}")
print("\nRW-3 tables at level 1 (exact; level-0 SUP / RL, RW-3's rows, at the right)")
show([True] * len(R1), "pooled")
for d in ("PEOPLE", "INVENTORY"):
    show([r["domain"] == d for r in R1], d)
    for b in ("0", "1", "2", "3+"): show([r["domain"] == d and r["bin"] == b for r in R1], f"  {d} age {b}")
for tag, R, A in (("level 1", R1, A1), ("level 0", R0, A0)):
    for n in ("SUP", "RL"):
        ix = [i for i, a in enumerate(A) if a.startswith(n + "-S")]
        print(f"{n} {tag} per seed, pooled exact: " + " / ".join(f"{100*sum(r['exact'][i] for r in R)/len(R):.1f}" for i in ix) + " | PEOPLE: " + " / ".join(f"{100*sum(r['exact'][i] for r in R if r['domain']=='PEOPLE')/sum(r['domain']=='PEOPLE' for r in R):.1f}" for i in ix))

def per_unit(x, y, dom, Ra=R1):
    u = collections.defaultdict(list)
    for r, a, b in zip(Ra, x, y):
        if r["domain"] == dom: u[r["unit"]].append(a - b)
    d = [sum(v) / len(v) for v in u.values()]; n = len(d); md = sum(d) / n
    return md, math.sqrt(sum((v - md) ** 2 for v in d) / (n - 1)) / math.sqrt(n), n
def verdict(md, se):
    return "VARIETY CARRIES THE WRITE POLICY" if md >= 0.08 and md > 2 * se else ("NO" if md < 0.03 else "INCONCLUSIVE")
print()
md, se, n = per_unit(L1["SUP"], L0["SUP"], "PEOPLE")
print(f"PRIMARY SUP, PEOPLE exact, level 1 - level 0 (mean of 3 seeds per question, paired per PEOPLE unit): {100*md:+.1f} points (s.e. {100*se:.1f}, {n} units) -> {verdict(md, se) if valid else 'VOID'}")
md, se, n = per_unit(L1["RL"], L0["RL"], "PEOPLE")
print(f"SECONDARY RL, PEOPLE exact, level 1 - level 0: {100*md:+.1f} points (s.e. {100*se:.1f}, {n} units) -> {verdict(md, se)} (same bars)")
print("PEOPLE by age bin, level 1 - level 0 (per-question, pooled within bin):")
for b in ("0", "1", "2", "3+"):
    m = [r["domain"] == "PEOPLE" and r["bin"] == b for r in R1]; k = sum(m)
    print(f"  age {b:2s} n={k:3d} | " + " | ".join(f"{n} {100*sum(L1[n][i]-L0[n][i] for i in range(len(R1)) if m[i])/k:+.1f}" for n in ("SUP", "RL")))
inv = [i for i, r in enumerate(R1) if r["domain"] == "INVENTORY"]
print("INVENTORY exact at level 1: " + " | ".join(f"{n} {100*sum(L1[n][i] for i in inv)/len(inv):.1f}" for n in ("SUP", "RL")) + f" -> {'stays 100' if all(L1[n][i] == 1.0 for n in ('SUP', 'RL') for i in inv) else 'NOT 100 (per-seed means below 1 on some questions)'}")
for dom in ("PEOPLE", "INVENTORY"):
    md, se, n = per_unit(L1["RL"], L1["SUP"], dom)
    print(f"RL - SUP at level 1, {dom}: {100*md:+.1f} points (s.e. {100*se:.1f}, {n} units)")
pooled = lambda D: 100 * sum(D["SUP"]) / len(R1)
print(f"pooled exact SUP: level 1 {pooled(L1):.1f} vs level 0 {pooled(L0):.1f}; RL: level 1 {100*sum(L1['RL'])/len(R1):.1f} vs level 0 {100*sum(L0['RL'])/len(R1):.1f}")

print("\nWrite decisions vs the log (decisions.txt), level 0 then level 1:")
def lines(d): return open(os.path.join(d, "decisions.txt")).read().splitlines()
l0, l1 = lines(C0), lines(C1)
print("  L0 header:", l0[0]); print("  L1 header:", l1[0])
rx = re.compile(r"write decisions vs log, (\S+): all events P ([\d.]+) R ([\d.]+) F1 ([\d.]+) \| held-out-template events P ([\d.]+) R ([\d.]+) F1 ([\d.]+)")
M = {0: {}, 1: {}}
for lvl, L in ((0, l0), (1, l1)):
    for ln in L[1:]:
        m = rx.match(ln)
        if m: M[lvl][m.group(1)] = [float(x) for x in m.groups()[1:]]
for name in M[1]:
    for lvl, L in ((0, l0), (1, l1)):
        ln = next(x for x in L[1:] if f"log, {name}:" in x)
        print(f"  L{lvl} {ln.split('write decisions vs log, ')[1]}")
for arm in ("SUP", "RL"):
    ks = [k for k in M[1] if k.startswith(arm + "-S")]
    if not ks or any(k not in M[0] for k in ks): continue
    mean = lambda lvl, j: sum(M[lvl][k][j] for k in ks) / len(ks)
    print(f"  {arm} mean over seeds, F1 held-out-template events: level 0 {mean(0, 5):.3f} -> level 1 {mean(1, 5):.3f} (P {mean(0, 3):.3f} -> {mean(1, 3):.3f}, R {mean(0, 4):.3f} -> {mean(1, 4):.3f}); F1 all events: {mean(0, 2):.3f} -> {mean(1, 2):.3f}")

"""HEBB-1 primary (docs/design/hebb1-pair-state.md): HEBB-SPARSE M1 raw on JG-0's test worlds against the
bag-of-words floor of RW-1 (+0.20 BINDS, <+0.10 NO), the secondary HEBB-SPARSE - HEBB-DENSE paired by test
world, and the diagnostic sets A/B/C.
Usage: python3 -I primary_hebb1.py DIR RW1_DIR
  DIR     holds {hebb-sparse,hebb-dense}_s{0,1,2}/summary.json
  RW1_DIR holds {rows,pooled,bag}_s{0,1,2}/summary.json (benchmarks/rw1)"""
import json, sys, math
D, RW = sys.argv[1], sys.argv[2]
load = lambda d, a: [json.load(open(f"{d}/{a}_s{s}/summary.json")) for s in range(3)]
H = {a: load(D, a) for a in ("hebb-sparse", "hebb-dense")}
REF = {a: load(RW, a) for a in ("rows", "pooled", "bag")}
mean = lambda xs: sum(xs) / len(xs)
fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
for a, R in H.items():
    print(f"{a}: params {R[0]['params']}")
    print(f"  M1 raw TEST per seed: {' '.join('%.4f' % r['m1_raw'] for r in R)} | mean {mean([r['m1_raw'] for r in R]):.4f}")
    print("  TEST per-attribute means: " + " ".join(f"{k} {mean([r['attrs'][k] for r in R]):.3f}" for k in R[0]["attrs"]))
    for t in "abc":
        key = f"m1_raw_{t}"
        if key in R[0]:
            print(f"  set {t.upper()}: M1 raw {mean([r[key] for r in R]):.4f} (seeds {' '.join('%.3f' % r[key] for r in R)}) | "
                  + " ".join(f"{k} {mean([r['attrs_' + t][k] for r in R]):.3f}" for k in R[0]["attrs_" + t]))
    act = [r.get("active_frac") for r in R]
    print(f"  active fraction of the key: {fmt(mean(act)) if all(x is not None for x in act) else 'n/a (dense)'} | mean write gate {mean([r['mean_gate'] for r in R]):.3f}")
print("reference arms (RW-1, not rerun):")
for a, R in REF.items():
    print(f"  {a:7s} M1 raw mean {mean([r['m1_raw'] for r in R]):.4f} (seeds {' '.join('%.3f' % r['m1_raw'] for r in R)})")
bag = mean([r["m1_raw"] for r in REF["bag"]])
if abs(bag - 0.390) > 0.0005:
    print(f"WARNING: BAG mean {bag:.4f} is not 0.390 to three decimals; the registered floor differs from RW1_DIR")
sp = mean([r["m1_raw"] for r in H["hebb-sparse"]])
word = "BINDS" if sp >= bag + 0.20 else ("NO" if sp < bag + 0.10 else "INCONCLUSIVE")
print(f"PRIMARY HEBB-SPARSE M1 raw {sp:.4f} vs BAG {bag:.4f}: {100*(sp-bag):+.1f} points (bar {bag+0.20:.3f}, NO below {bag+0.10:.3f}) -> {word}")
pw = lambda a: [mean([r["per_world"][i] for r in H[a]]) for i in range(len(H[a][0]["per_world"]))]
d = [p - q for p, q in zip(pw("hebb-sparse"), pw("hebb-dense"))]
n = len(d); md = mean(d); se = math.sqrt(sum((v - md) ** 2 for v in d) / (n - 1)) / math.sqrt(n)
print(f"SECONDARY HEBB-SPARSE - HEBB-DENSE, M1 raw on TEST, paired by world: {100*md:+.1f} points (s.e. {100*se:.1f}) -> "
      + ("the wide sparse key matters" if md >= 0.10 else "below +10 points: the outer-product write is what matters, or neither"))

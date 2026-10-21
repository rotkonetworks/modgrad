# C25c: does tick 2 use what tick 1 found? Reads dump/{CHAIN,K1}_seed{0,1}.jsonl.
import json, sys, collections
d = sys.argv[1]
def load(arm):
    out = {}
    for s in (0, 1):
        for l in open(f"{d}/{arm}_seed{s}.jsonl"):
            r = json.loads(l); out[(s, r["e"], r["q"])] = r
    return out
ch, k1 = load("CHAIN"), load("K1")
def gap(ok):
    a = [ok(k) for k in ch if ch[k]["tick1"] == ch[k]["hop1"]]
    b = [ok(k) for k in ch if ch[k]["tick1"] != ch[k]["hop1"]]
    pa, pb = 100 * sum(a) / max(len(a), 1), 100 * sum(b) / max(len(b), 1)
    return pa, pb, len(a), len(b)
c = gap(lambda k: ch[k]["k2"] == ch[k]["hop2"])
k = gap(lambda k: k1[k]["k1"] == k1[k]["hop2"])
print(f"h1: {c[2]} / {c[2] + c[3]}")
print(f"CHAIN hop2@K2 | h1 {c[0]:.1f} | not h1 {c[1]:.1f} | gap {c[0] - c[1]:.1f}")
print(f"K1    hop2@K1 | h1 {k[0]:.1f} | not h1 {k[1]:.1f} | gap {k[0] - k[1]:.1f}")
for s in (0, 1):
    t = collections.Counter(r["tick1"] for (ss, _, _), r in ch.items() if ss == s)
    n = sum(t.values())
    print(f"seed {s}: tick-1 argmax on its most common index {100 * t.most_common(1)[0][1] / n:.1f}% (index {t.most_common(1)[0][0]})")
diff = (c[0] - c[1]) - (k[0] - k[1])
print(f"TICK 2 CHAINS: {'YES' if diff >= 15 else 'NO'} (CHAIN gap - K1 gap = {diff:.1f})")

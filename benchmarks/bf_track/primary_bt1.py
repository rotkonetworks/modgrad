"""BT-1 primary (blindfold-chess.md §BT-1): in-length changed-square accuracy, SLOT − GRU-1024,
mean over seeds, paired by test game. Usage: python3 -I primary_bt1.py DIR  (DIR holds {arm}_s{seed}/summary.json)"""
import json, sys, math, os
D = sys.argv[1]
def load(arm, key):
    runs = [json.load(open(f"{D}/{arm}_s{s}/summary.json")) for s in range(3) if os.path.exists(f"{D}/{arm}_s{s}/summary.json")]
    per = [r["test"][key] for r in runs]
    return runs, [sum(p[i] for p in per) / len(per) for i in range(len(per[0]))]
def paired(a, b):
    d = [x - y for x, y in zip(a, b) if x is not None and y is not None]; n = len(d); md = sum(d) / n
    return md, math.sqrt(sum((x - md) ** 2 for x in d) / (n - 1)) / math.sqrt(n)
rows = {}
for arm in ("slot", "slot-noaddr", "gru1024", "gru2048", "rule"):
    if not os.path.exists(f"{D}/{arm}_s0/summary.json"): continue
    runs, _ = load(arm, "per_game_changed_acc_in_length"); rows[arm] = runs
    t = lambda ph, k: sum(r["test"][ph][k]["mean"] for r in runs) / len(runs)
    age = lambda ph: " ".join(f"{b}:{sum(r['test'][ph]['by_age'][b]['acc'] for r in runs)/len(runs):.3f}" for b in ("0-9", "10-19", "20-29", "30+", "untouched"))
    print(f"{arm:12s} seeds {len(runs)} | in length: changed {t('in_length','changed_acc'):.4f} exact {t('in_length','exact'):.3f} | beyond: changed {t('beyond','changed_acc'):.4f} exact {t('beyond','exact'):.3f}")
    print(f"{'':12s} by age in length  {age('in_length')}\n{'':12s} by age beyond     {age('beyond')}")
assert len(rows["slot"]) == 3 and len(rows["gru1024"]) == 3
md, se = paired(load("slot", "per_game_changed_acc_in_length")[1], load("gru1024", "per_game_changed_acc_in_length")[1])
word = "SLOTS CARRY" if md >= 0.10 and md > 2 * se else ("NO" if md < 0.05 else "INCONCLUSIVE")
print(f"PRIMARY SLOT − GRU-1024, in-length changed-square accuracy: {100*md:+.1f} points (s.e. {100*se:.1f}) → {word}")
for other, name in (("slot-noaddr", "SLOT − SLOT-NOROUTE"),):
    a, b = paired(load("slot", "per_game_changed_acc_in_length")[1], load(other, "per_game_changed_acc_in_length")[1]); print(f"  secondary {name}, in length: {100*a:+.1f} points (s.e. {100*b:.1f})")
a, b = paired(load("slot", "per_game_changed_acc_beyond")[1], load("gru1024", "per_game_changed_acc_beyond")[1]); print(f"  secondary SLOT − GRU-1024, beyond length: {100*a:+.1f} points (s.e. {100*b:.1f})")

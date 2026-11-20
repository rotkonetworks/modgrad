#!/usr/bin/env python3
"""RT-2 primary / secondary analysis (stdlib). Reads rt2's rows.jsonl + summary.json and the data (independent MENTION check).

  python3 -I benchmarks/rt2/primary_rt2.py --rows DIR/rows.jsonl --summary DIR/summary.json --data DIR/emnlp18 \
      --extra-hash benchmarks/rt2/paragraphs.sha256 [--rt1-summary benchmarks/rt1/summary.txt] [--out FILE.json]

Validity: ORACLE = 100 and MENTION agrees EXACTLY (integer counts per paragraph) with benchmarks/rt1/mention_check.py on every
unredacted split (dev always; test outside --smoke); PP-PROPARA's combined test score reproduces RT-1's PP combined score
(parsed from the RT-1 summary, 65.4) within 0.5 points; the paragraph file hash recorded by rt2 equals the sealed hash.
Primary: PP-BOTH - MENTION, combined (all questions), per paragraph (mean of the 3 seeds first), paired over the test
paragraphs: WORKS ON REAL TEXT if mean >= +10 points and mean > 2 s.e.; NO if <= 0; else INCONCLUSIVE.
Secondary: PP-GEN - PP-PROPARA (same cell; does generated data beat the real train set?) and recall on unnamed changes per arm.
Also reported: PP-BOTH - PP-PROPARA, and everything RT-1 reports (accuracy, precision / recall / F1, by kind, named / not named).
"""
import argparse, importlib.util, json, math, os, re, sys
from collections import defaultdict

KINDS = ['move', 'create', 'destroy', 'unk']
ARMS = ['ORACLE', 'MENTION', 'PP-PROPARA', 'PP-GEN', 'PP-BOTH']
HERE = os.path.dirname(os.path.abspath(__file__))
RT1_PP_FALLBACK = 65.4

def load_mc():
    spec = importlib.util.spec_from_file_location('mention_check', os.path.join(HERE, '..', 'rt1', 'mention_check.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def mean(x): return sum(x) / len(x)
def se(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float('nan')
def comb(r): return (r['now_exact'] + r['past_exact']) / (r['now_n'] + r['past_n'])

def rt1_pp_combined(path):
    """RT-1's PP combined score: the 'PP' row of the QUESTION ACCURACY table in its summary.txt."""
    try:
        for l in open(path):
            m = re.match(r'^PP\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$', l)
            if m: return float(m.group(3))
    except OSError:
        pass
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True); ap.add_argument('--summary', required=True); ap.add_argument('--data', required=True)
    ap.add_argument('--extra-hash', required=True, help='the sealed paragraphs.sha256'); ap.add_argument('--out')
    ap.add_argument('--rt1-summary', default=os.path.join(HERE, '..', 'rt1', 'summary.txt'))
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
    summ = json.load(open(a.summary))
    mc = load_mc()
    out = {}
    ok_all = True
    print('== VALIDITY ==')
    for split in ('dev', 'test'):
        rs = [r for r in rows if r['split'] == split and not r.get('redacted')]
        if not rs:
            print('%s: no unredacted rows (smoke redaction or none) -> not checked' % split); continue
        ids = [r['para_id'] for r in rs if r['arm'] == 'MENTION']
        ref = mc.compute(a.data, split)
        ref = {k: ref[k] for k in ids}
        bad = 0
        for r in rs:
            if r['arm'] == 'MENTION':
                for f in ('now_exact', 'now_n', 'past_exact', 'past_n', 'tp', 'fp', 'fn'):
                    if r[f] != ref[r['para_id']][f]: bad += 1
        ora = [r for r in rs if r['arm'] == 'ORACLE']
        ora_ok = all(r['now_exact'] == r['now_n'] and r['past_exact'] == r['past_n'] and r['fp'] == 0 and r['fn'] == 0 for r in ora)
        print('%s: ORACLE 100 on %d paragraphs: %s' % (split, len(ora), 'OK' if ora_ok else 'FAIL'))
        print('%s: MENTION matches mention_check.py exactly on %d paragraphs (%d field mismatches): %s' % (split, len(ids), bad, 'OK' if bad == 0 else 'FAIL'))
        ok_all &= ora_ok and bad == 0
        out['validity_' + split] = dict(oracle_ok=ora_ok, mention_mismatches=bad, paragraphs=len(ids))
    # paragraph hash
    sealed = open(a.extra_hash).read().split()[0].lower()
    got = (summ.get('train_extra_sha256') or '').lower()
    hash_ok = bool(got) and got == sealed and not summ.get('smoke')
    print('paragraph hash: rt2 used %s, sealed %s: %s' % (got or 'none', sealed, 'OK' if hash_ok else 'FAIL'))
    ok_all &= hash_ok
    out['validity_hash'] = hash_ok

    test = [r for r in rows if r['split'] == 'test' and not r.get('redacted')]
    if not test:
        print('VALIDITY: %s (no unredacted test rows: nothing more to report)' % ('PASS' if ok_all else 'FAIL'))
        out['validity'] = ok_all
        if a.out: json.dump(out, open(a.out, 'w'), indent=1)
        return
    by = defaultdict(dict)  # (arm, seed) -> para -> row
    for r in test: by[(r['arm'], r['seed'])][r['para_id']] = r
    paras = sorted(by[('MENTION', None)])
    arms = [x for x in ARMS if any(k[0] == x for k in by)]
    seeds = {arm: sorted(s for (x, s) in by if x == arm) for arm in arms}
    for need in ('PP-PROPARA', 'PP-GEN', 'PP-BOTH'):
        if need not in arms: print('MISSING ARM %s' % need); ok_all = False

    def para_scores(arm, f):
        d = {}
        for p in paras:
            v = [f(by[(arm, s)][p]) for s in seeds[arm]]
            v = [x for x in v if x is not None]
            if v: d[p] = mean(v)
        return d

    acc = {}
    accsum = {}
    print('\n== QUESTION ACCURACY (percent; mean over test paragraphs, seeds averaged per paragraph) ==')
    print('%-10s %8s %8s %9s' % ('arm', 'NOW', 'PAST', 'COMBINED'))
    for arm in arms:
        now = para_scores(arm, lambda r: r['now_exact'] / r['now_n'])
        past = para_scores(arm, lambda r: r['past_exact'] / r['past_n'] if r['past_n'] else None)
        cb = para_scores(arm, comb)
        acc[arm] = cb
        accsum[arm] = dict(now=100 * mean(list(now.values())), past=100 * mean(list(past.values())), combined=100 * mean(list(cb.values())))
        print('%-10s %8.1f %8.1f %9.1f' % (arm, accsum[arm]['now'], accsum[arm]['past'], accsum[arm]['combined']))
    out['accuracy'] = accsum

    rt1 = rt1_pp_combined(a.rt1_summary)
    ref1 = rt1 if rt1 is not None else RT1_PP_FALLBACK
    d1 = accsum['PP-PROPARA']['combined'] - ref1 if 'PP-PROPARA' in accsum else float('nan')
    rep_ok = abs(d1) <= 0.5
    print('PP-PROPARA reproduces RT-1 PP combined (%.1f%s): %+.2f points (limit 0.5): %s' % (ref1, '' if rt1 is not None else ' fallback', d1, 'OK' if rep_ok else 'FAIL'))
    ok_all &= rep_ok
    out['validity_pp_propara_vs_rt1'] = dict(rt1=ref1, diff=d1, ok=rep_ok)
    print('VALIDITY: %s\n' % ('PASS' if ok_all else 'FAIL'))
    out['validity'] = ok_all

    def diff(arm, base):
        d = [100 * (acc[arm][p] - acc[base][p]) for p in paras]
        return mean(d), se(d)
    def per_seed(arm, base):
        for sd in seeds[arm]:
            bs = None if base == 'MENTION' else sd
            dd = [100 * (comb(by[(arm, sd)][p]) - comb(by[(base, bs)][p])) for p in paras]
            print('   %s seed %s: %+.2f (s.e. %.2f)' % (arm, sd, mean(dd), se(dd)))
    print('== PRIMARY: PP-BOTH - MENTION, combined, paired by paragraph (%d paragraphs) ==' % len(paras))
    m, s = diff('PP-BOTH', 'MENTION')
    v = 'WORKS ON REAL TEXT' if (m >= 10 and m > 2 * s) else ('NO' if m <= 0 else 'INCONCLUSIVE')
    print('diff %+.2f points, s.e. %.2f (2 s.e. = %.2f): %s' % (m, s, 2 * s, v)); out['primary'] = dict(diff=m, se=s, verdict=v)
    per_seed('PP-BOTH', 'MENTION')
    print('\n== SECONDARY: PP-GEN - PP-PROPARA, combined, paired (does generated data beat the real train set?) ==')
    m, s = diff('PP-GEN', 'PP-PROPARA')
    v = 'GENERATED BEATS REAL TRAIN SET' if (m > 0 and m > 2 * s) else ('GENERATED WORSE' if (m < 0 and -m > 2 * s) else 'NO DIFFERENCE (within 2 s.e.)')
    print('diff %+.2f points, s.e. %.2f (2 s.e. = %.2f): %s' % (m, s, 2 * s, v)); out['secondary_gen_vs_propara'] = dict(diff=m, se=s, verdict=v)
    per_seed('PP-GEN', 'PP-PROPARA')
    print('\n== REPORTED (no rule): other pairs, combined ==')
    for arm, base in (('PP-GEN', 'MENTION'), ('PP-BOTH', 'PP-PROPARA'), ('PP-BOTH', 'PP-GEN'), ('PP-PROPARA', 'MENTION')):
        m, s = diff(arm, base)
        print('%s - %s: %+.2f points, s.e. %.2f' % (arm, base, m, s)); out.setdefault('pairs', {})['%s-%s' % (arm, base)] = dict(diff=m, se=s)

    def pooled(arm, sd):
        rs = list(by[(arm, sd)].values())
        S = lambda f: sum(f(r) for r in rs)
        tp, fp, fn = S(lambda r: r['tp']), S(lambda r: r['fp']), S(lambda r: r['fn'])
        pr = tp / (tp + fp) if tp + fp else float('nan'); rc = tp / (tp + fn) if tp + fn else float('nan')
        f1 = 2 * pr * rc / (pr + rc) if pr + rc > 0 else 0.0
        kind = {k: (S(lambda r: r['kind'][k][0]), S(lambda r: r['kind'][k][1])) for k in KINDS}
        nm = {k: (S(lambda r: r[k]['tp']), S(lambda r: r[k]['fp']), S(lambda r: r[k]['n_gold'])) for k in ('named', 'not_named')}
        return pr, rc, f1, kind, nm
    fmt = lambda x: '%5.1f' % (100 * x) if x == x else '  n/a'
    print('\n== CHANGE DETECTION (percent; pooled over (participant, sentence) pairs, mean of seeds) ==')
    print('%-10s %6s %6s %6s | recall by kind: %s | recall named / NOT NAMED | precision named / not named' % ('arm', 'prec', 'rec', 'F1', ' '.join('%7s' % k for k in KINDS)))
    for arm in arms:
        ps = [pooled(arm, sd) for sd in seeds[arm]]
        mm = lambda i: mean([x[i] for x in ps if x[i] == x[i]]) if any(x[i] == x[i] for x in ps) else float('nan')
        kr = {k: mean([x[3][k][0] / x[3][k][1] for x in ps if x[3][k][1]]) if any(x[3][k][1] for x in ps) else float('nan') for k in KINDS}
        nr = {k: mean([x[4][k][0] / x[4][k][2] for x in ps if x[4][k][2]]) if any(x[4][k][2] for x in ps) else float('nan') for k in ('named', 'not_named')}
        npc = {k: mean([x[4][k][0] / (x[4][k][0] + x[4][k][1]) for x in ps if x[4][k][0] + x[4][k][1]]) if any(x[4][k][0] + x[4][k][1] for x in ps) else float('nan') for k in ('named', 'not_named')}
        print('%-10s %s %s %s |                 %s | %s / %s | %s / %s' % (arm, fmt(mm(0)), fmt(mm(1)), fmt(mm(2)), ' '.join('%7s' % fmt(kr[k]) for k in KINDS), fmt(nr['named']), fmt(nr['not_named']), fmt(npc['named']), fmt(npc['not_named'])))
        out.setdefault('detection', {})[arm] = dict(precision=mm(0), recall=mm(1), f1=mm(2), recall_by_kind=kr, recall_named=nr, precision_named=npc)
    print('\n== UNNAMED-CHANGE RECALL per arm (RT-1: PP 18.2; predictions: PP-GEN 35, PP-BOTH 40) ==')
    for arm in arms:
        print('%-10s %s' % (arm, fmt(out['detection'][arm]['recall_named']['not_named'])))
    if a.out: json.dump(out, open(a.out, 'w'), indent=1)

main()

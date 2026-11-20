#!/usr/bin/env python3
"""RT-1 primary / secondary analysis (stdlib). Reads rt1's rows.jsonl and the data (for the independent MENTION check).

  python3 -I benchmarks/rt1/primary_rt1.py --rows DIR/rows.jsonl --data DIR/emnlp18 [--out FILE.json]

Validity: ORACLE = 100 and MENTION agrees EXACTLY (integer counts per paragraph) with mention_check.py, on every split
whose rows are present unredacted (dev always; test outside --smoke).
Primary: PP - MENTION, combined (all questions), per paragraph (mean of the 3 seeds first), paired over the test
paragraphs: WORKS ON REAL TEXT if mean >= +10 points and mean > 2 s.e.; NO if <= 0; else INCONCLUSIVE.
Secondary: SYN - MENTION, same cell: TRANSFERS if >= +5 and > 2 s.e.; NO if <= 0; else INCONCLUSIVE.
"""
import argparse, importlib.util, json, math, os, sys
from collections import defaultdict

KINDS = ['move', 'create', 'destroy', 'unk']

def load_mc():
    spec = importlib.util.spec_from_file_location('mention_check', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mention_check.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def mean(x): return sum(x) / len(x)
def se(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float('nan')

def comb(r): return (r['now_exact'] + r['past_exact']) / (r['now_n'] + r['past_n'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True); ap.add_argument('--data', required=True); ap.add_argument('--out')
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.rows) if l.strip()]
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
    print('VALIDITY: %s\n' % ('PASS' if ok_all else 'FAIL'))
    out['validity'] = ok_all

    test = [r for r in rows if r['split'] == 'test' and not r.get('redacted')]
    if not test:
        print('no unredacted test rows: nothing more to report'); 
        if a.out: json.dump(out, open(a.out, 'w'), indent=1)
        return
    by = defaultdict(dict)  # (arm, seed) -> para -> row
    for r in test: by[(r['arm'], r['seed'])][r['para_id']] = r
    paras = sorted(by[('MENTION', None)])
    seeds = {arm: sorted(s for (x, s) in by if x == arm) for arm in ('ORACLE', 'MENTION', 'SYN', 'PP')}

    def para_scores(arm, f):
        """per-paragraph value, averaged over the arm's seeds (paragraphs where f is undefined are dropped)."""
        d = {}
        for p in paras:
            v = [f(by[(arm, s)][p]) for s in seeds[arm]]
            v = [x for x in v if x is not None]
            if v: d[p] = mean(v)
        return d

    print('== QUESTION ACCURACY (percent; mean over test paragraphs, seeds averaged per paragraph) ==')
    print('%-8s %8s %8s %9s' % ('arm', 'NOW', 'PAST', 'COMBINED'))
    acc = {}
    for arm in ('ORACLE', 'MENTION', 'SYN', 'PP'):
        now = para_scores(arm, lambda r: r['now_exact'] / r['now_n'])
        past = para_scores(arm, lambda r: r['past_exact'] / r['past_n'] if r['past_n'] else None)
        cb = para_scores(arm, comb)
        acc[arm] = cb
        print('%-8s %8.1f %8.1f %9.1f' % (arm, 100 * mean(list(now.values())), 100 * mean(list(past.values())), 100 * mean(list(cb.values()))))
        out.setdefault('accuracy', {})[arm] = dict(now=100 * mean(list(now.values())), past=100 * mean(list(past.values())), combined=100 * mean(list(cb.values())))

    def verdict(arm, need, name_yes):
        d = [100 * (acc[arm][p] - acc['MENTION'][p]) for p in paras]
        m, s = mean(d), se(d)
        v = name_yes if (m >= need and m > 2 * s) else ('NO' if m <= 0 else 'INCONCLUSIVE')
        return m, s, v, d
    print('\n== PRIMARY: PP - MENTION, combined, paired by paragraph (%d paragraphs) ==' % len(paras))
    m, s, v, d = verdict('PP', 10, 'WORKS ON REAL TEXT')
    print('diff %+.2f points, s.e. %.2f (2 s.e. = %.2f): %s' % (m, s, 2 * s, v)); out['primary'] = dict(diff=m, se=s, verdict=v)
    # per seed, for transparency
    for sd in seeds['PP']:
        dd = [100 * (comb(by[('PP', sd)][p]) - comb(by[('MENTION', None)][p])) for p in paras]
        print('   PP seed %s: %+.2f (s.e. %.2f)' % (sd, mean(dd), se(dd)))
    print('\n== SECONDARY: SYN - MENTION, combined, paired ==')
    m, s, v, d = verdict('SYN', 5, 'TRANSFERS')
    print('diff %+.2f points, s.e. %.2f (2 s.e. = %.2f): %s' % (m, s, 2 * s, v)); out['secondary'] = dict(diff=m, se=s, verdict=v)
    for sd in seeds['SYN']:
        dd = [100 * (comb(by[('SYN', sd)][p]) - comb(by[('MENTION', None)][p])) for p in paras]
        print('   SYN seed %s: %+.2f (s.e. %.2f)' % (sd, mean(dd), se(dd)))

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
    print('%-8s %6s %6s %6s | recall by kind: %s | recall named / not named | precision named / not named' % ('arm', 'prec', 'rec', 'F1', ' '.join('%7s' % k for k in KINDS)))
    for arm in ('ORACLE', 'MENTION', 'SYN', 'PP'):
        ps = [pooled(arm, sd) for sd in seeds[arm]]
        mm = lambda i: mean([x[i] for x in ps if x[i] == x[i]]) if any(x[i] == x[i] for x in ps) else float('nan')
        kr = {k: mean([x[3][k][0] / x[3][k][1] for x in ps if x[3][k][1]]) if any(x[3][k][1] for x in ps) else float('nan') for k in KINDS}
        nr = {k: mean([x[4][k][0] / x[4][k][2] for x in ps if x[4][k][2]]) if any(x[4][k][2] for x in ps) else float('nan') for k in ('named', 'not_named')}
        npc = {k: mean([x[4][k][0] / (x[4][k][0] + x[4][k][1]) for x in ps if x[4][k][0] + x[4][k][1]]) if any(x[4][k][0] + x[4][k][1] for x in ps) else float('nan') for k in ('named', 'not_named')}
        print('%-8s %s %s %s |                 %s | %s / %s | %s / %s' % (arm, fmt(mm(0)), fmt(mm(1)), fmt(mm(2)), ' '.join('%7s' % fmt(kr[k]) for k in KINDS), fmt(nr['named']), fmt(nr['not_named']), fmt(npc['named']), fmt(npc['not_named'])))
        out.setdefault('detection', {})[arm] = dict(precision=mm(0), recall=mm(1), f1=mm(2), recall_by_kind=kr, recall_named=nr, precision_named=npc)
    if a.out: json.dump(out, open(a.out, 'w'), indent=1)

main()

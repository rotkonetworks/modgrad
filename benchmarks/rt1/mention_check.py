#!/usr/bin/env python3
"""RT-1 validity: MENTION's per-paragraph scores, computed from the ProPara data alone (stdlib; independent of rt1.rs).

  python3 -I benchmarks/rt1/mention_check.py --data DIR/emnlp18 --split test [--limit N] [--out FILE]

MENTION (docs/design/rt1-propara.md): participant p changes at sentence k iff one of p's names (any word of any of its
';'-separated names, lower-cased, whole ASCII-alphanumeric word) occurs in sentence k. Gold change = states[p][k] !=
states[p][k-1] (strings compared exactly). Questions: every participant x every k = 1..n, "last change at or before k,
or none"; NOW = k = n, PAST = k < n. Prints one JSON object per paragraph with integer counts.
The data files are JSON Lines (one paragraph per line); a JSON list is also accepted. Only parsed, never executed.
"""
import argparse, json, os, re, sys

WORD = re.compile(r'[A-Za-z0-9]+')

def load(path):
    text = open(path, encoding='utf-8').read()
    if text.lstrip().startswith('['):
        return json.loads(text)
    return [json.loads(l) for l in text.splitlines() if l.strip()]

def words(s):
    return set(w.lower() for w in WORD.findall(s))

def mention_counts(p):
    n = len(p['sentence_texts'])
    sw = [words(s) for s in p['sentence_texts']]
    c = dict(now_exact=0, now_n=0, past_exact=0, past_n=0, tp=0, fp=0, fn=0)
    for names, st in zip(p['participants'], p['states']):
        assert len(st) == n + 1
        nw = set()
        for nm in names.split(';'):
            nw |= words(nm.strip())
        lg = lp = None
        for k in range(1, n + 1):
            gold = st[k - 1] != st[k]
            pred = bool(nw & sw[k - 1])
            if gold: lg = k
            if pred: lp = k
            ok = int(lg == lp)
            if k == n: c['now_exact'] += ok; c['now_n'] += 1
            else: c['past_exact'] += ok; c['past_n'] += 1
            if gold and pred: c['tp'] += 1
            elif gold: c['fn'] += 1
            elif pred: c['fp'] += 1
    return c

def compute(data_dir, split, limit=None):
    ps = load(os.path.join(data_dir, 'grids.v1.%s.json' % split))
    if limit is not None: ps = ps[:limit]
    return {str(p['para_id']): mention_counts(p) for p in ps}

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--out')
    a = ap.parse_args()
    res = compute(a.data, a.split, a.limit)
    lines = [json.dumps(dict(para_id=k, **v)) for k, v in res.items()]
    if a.out: open(a.out, 'w').write('\n'.join(lines) + '\n')
    else: print('\n'.join(lines))

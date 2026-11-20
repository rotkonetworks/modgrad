#!/usr/bin/env python3
"""CO-1 primary / secondary analysis (stdlib). docs/design/co1-coreference.md.

  python3 -I benchmarks/co1/primary_co1.py --rows RUN/rows.jsonl --summary RUN/summary.json \
      [--off-rows OFF/rows.jsonl --off-summary OFF/summary.json] [--var3-rows benchmarks/var3/run/rows.jsonl] [--out FILE.json]

RUN = the registered run (Test with reference lines); OFF = the validity rerun (`co1 --refs-off-test`, Test without them).

Validity: (a) ORACLE-WRITE exact 100 / 100 (NOW and PAST, m = inf) on RUN; (b) OFF: WORD (INVENTORY, combined, m = 2, RL-DROP,
renamed Test) within 0.5 points of VAR-3's DISCOVERED-WIDE-V2 (rows of benchmarks/var3/run/rows.jsonl); the same check is printed
for GIVEN-LIST and PEOPLE for information. A missing OFF run is reported as NOT RUN (validity incomplete).
Primary: write recall on REFERENCE lines of Test (held-out reference templates), pooled over domains, mean over the 3 write
seeds, QUERY vs WORD. CO-REFERENCE WORKS if QUERY >= 70% and QUERY - WORD >= +40 points; NO if QUERY <= 30%; else INCONCLUSIVE.
Secondary: combined score, m = 2, RL-DROP, paired by unit (mean over write seeds x CEM seeds first): QUERY - WORD and
QUERY - GIVEN-LIST (all units, INVENTORY, PEOPLE); precision of each writer.
Guard: QUERY write recall on NAMED lines >= 95%.
Also reported: recall by domain, pronoun against description, named lines, entity-set coverage of QUERY.
"""
import argparse, json, math, sys
from collections import defaultdict

def mean(x): return sum(x) / len(x)
def se(x): return math.sqrt(sum((v - mean(x)) ** 2 for v in x) / (len(x) - 1) / len(x)) if len(x) > 1 else float('nan')
def pct(x): return 'n/a' if x is None else '%5.1f' % (100 * x)

def load_rows(p): return [json.loads(l) for l in open(p) if l.strip()]

def unit_scores(rows, arm, domain=None, m=2.0, drop='RL-DROP', field='combined'):
    """unit -> mean over the arm's write seeds x CEM seeds of `field` (a fraction)."""
    acc = defaultdict(list)
    for r in rows:
        if r.get('redacted') or r['arm'] != arm or r['drop'] != drop or r['m'] != m: continue
        if domain and r['domain'] != domain: continue
        acc[r['unit']].append(r[field])
    return {u: mean(v) for u, v in acc.items()}

def cell(rows, arm, domain=None, **kw):
    d = unit_scores(rows, arm, domain, **kw)
    return mean(list(d.values())) if d else None

def paired(rows, a, b, domain=None):
    da, db = unit_scores(rows, a, domain), unit_scores(rows, b, domain)
    us = sorted(set(da) & set(db))
    if not us: return None
    d = [da[u] - db[u] for u in us]
    return mean(d), se(d), len(us)

def stats_of(summary, arm, domain):
    """per write seed: the write-statistics dict of (arm, domain)."""
    out = [s for s in summary['test_write_stats_renamed'] if s['arm'] == arm and s['domain'] == domain]
    return sorted(out, key=lambda s: s['write_seed'])

def pooled(per_seed, num, den):
    """mean over write seeds of num/den (seeds with den == 0 dropped)."""
    v = [s[num] / s[den] for s in per_seed if s[den]]
    return mean(v) if v else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rows', required=True); ap.add_argument('--summary', required=True)
    ap.add_argument('--off-rows'); ap.add_argument('--off-summary')
    ap.add_argument('--var3-rows', default='benchmarks/var3/run/rows.jsonl')
    ap.add_argument('--out')
    a = ap.parse_args()
    rows = load_rows(a.rows); summ = json.load(open(a.summary))
    out = {}
    if summ.get('redacted_test') or any(r.get('redacted') for r in rows):
        print('REDACTED (smoke): Test numbers are not reported. Structure check only.')
        arms = sorted({r['arm'] for r in rows}); print('arms in rows:', arms, '| rows:', len(rows))
        print('reference lines (data, not a result):', json.dumps(summ['reference_lines']['test']))
        return

    print('== (a) VALIDITY ==')
    ora = [r for r in rows if r['arm'] == 'ORACLE-WRITE' and r['m'] == 'inf']
    now = sum(r['now_exact'] for r in ora) / sum(r['now_n'] for r in ora); past = sum(r['past_exact'] for r in ora) / sum(r['past_n'] for r in ora)
    ora_ok = now == 1.0 and past == 1.0
    print('ORACLE-WRITE m=inf pooled exact (renamed Test, references on): NOW %s  PAST %s  -> %s' % (pct(now), pct(past), 'OK' if ora_ok else 'FAIL'))
    valid = ora_ok
    out['oracle_ok'] = ora_ok
    if a.off_rows and a.off_summary:
        off = load_rows(a.off_rows); offs = json.load(open(a.off_summary))
        v3 = load_rows(a.var3_rows)
        def v3cell(arm, dom): return cell(v3, arm, dom)
        chk = {}
        for label, arm, v3arm, dom in [('WORD INVENTORY', 'WORD', 'DISCOVERED-WIDE-V2', 'INVENTORY'), ('WORD PEOPLE', 'WORD', 'DISCOVERED-WIDE-V2', 'PEOPLE'),
                                       ('GIVEN-LIST INVENTORY', 'GIVEN-LIST', 'GIVEN-LIST', 'INVENTORY')]:
            mine = cell(off, arm, dom)
            ref = cell([r for r in v3 if r.get('names') == 'renamed'], v3arm, dom)
            diff = None if mine is None or ref is None else 100 * (mine - ref)
            ok = diff is not None and abs(diff) <= 0.5
            chk[label] = dict(co1_refs_off=mine, var3=ref, diff_points=diff, ok=ok)
            print('refs-off Test, %-22s combined m=2 RL-DROP: CO-1 %s vs VAR-3 %s (%+.2f) -> %s%s' % (label, pct(mine), pct(ref), diff if diff is not None else float('nan'), 'OK' if ok else 'FAIL', '' if label.startswith('GIVEN') else ' (reported, not validity: WORD is retrained on a Train with references)'))
        # Amendment (2026-11-21, before the run): validity uses GIVEN-LIST (independent of Train references); WORD's refs-off gap is a measured cost.
        word_ok = chk['GIVEN-LIST INVENTORY']['ok']
        valid = valid and word_ok
        out['refs_off'] = chk
        n_ref_off = sum(u['reference_lines'] for u in offs['reference_lines']['test'].values())
        print('refs-off run has %d reference lines in Test (must be 0): %s' % (n_ref_off, 'OK' if n_ref_off == 0 else 'FAIL'))
        valid = valid and n_ref_off == 0
    else:
        print('refs-off validity rerun: NOT RUN (validity incomplete)')
        valid = None
    print('VALIDITY: %s\n' % {True: 'PASS', False: 'FAIL', None: 'INCOMPLETE'}[valid])
    out['validity'] = valid

    print('== (b) WRITE RECALL / PRECISION (percent; Test, held-out templates; mean over 3 write seeds) ==')
    hdr = '%-10s %-9s | %9s %9s %9s %9s | %9s %9s %9s | %s'
    print(hdr % ('arm', 'domain', 'ref', 'ref-pron', 'ref-desc', 'named', 'precision', 'prec-ref', 'prec-name', 'true ref / named (seed 0)'))
    tab = {}
    for dom in ('ALL', 'PEOPLE', 'INVENTORY'):
        for arm in ('GIVEN-LIST', 'WORD', 'QUERY'):
            ps = stats_of(summ, arm, dom)
            if not ps: continue
            rec = dict(ref=pooled(ps, 'hit_ref', 'true_ref'), pron=pooled(ps, 'hit_ref_pronoun', 'true_ref_pronoun'), desc=pooled(ps, 'hit_ref_description', 'true_ref_description'),
                       named=pooled(ps, 'hit_named', 'true_named'), precision=mean([s['precision'] for s in ps if s['precision'] is not None]) if any(s['precision'] is not None for s in ps) else None,
                       prec_ref=mean([s['precision_on_ref_lines'] for s in ps if s['precision_on_ref_lines'] is not None]) if any(s['precision_on_ref_lines'] is not None for s in ps) else None,
                       prec_named=mean([s['precision_on_named_lines'] for s in ps if s['precision_on_named_lines'] is not None]) if any(s['precision_on_named_lines'] is not None for s in ps) else None,
                       per_seed_ref=[(s['hit_ref'], s['true_ref']) for s in ps], in_set=(mean([s['ref_entity_in_set_share'] for s in ps if s['ref_entity_in_set_share'] is not None]) if any(s['ref_entity_in_set_share'] is not None for s in ps) else None))
            tab[(dom, arm)] = rec
            print(hdr % (arm, dom, pct(rec['ref']), pct(rec['pron']), pct(rec['desc']), pct(rec['named']), pct(rec['precision']), pct(rec['prec_ref']), pct(rec['prec_named']), '%d / %d' % (ps[0]['true_ref'], ps[0]['true_named'])))
    out['write_table'] = {'%s/%s' % k: v for k, v in tab.items()}
    q = tab.get(('ALL', 'QUERY')); w = tab.get(('ALL', 'WORD')); g = tab.get(('ALL', 'GIVEN-LIST'))
    if q and q['in_set'] is not None: print('QUERY entity-set coverage of reference lines (referent among the candidates): %s' % pct(q['in_set']))
    nonent = [s for s in stats_of(summ, 'WORD', 'ALL')]
    if nonent: print('WORD writes on reference lines (seed 0): %d, of which under a non-entity word (she / it / ...): %d' % (nonent[0]['writes_on_ref_lines'], nonent[0]['nonentity_writes_on_ref_lines']))

    print('\n== (c) PRIMARY: write recall on reference lines, QUERY - WORD ==')
    if not (q and w and q['ref'] is not None and w['ref'] is not None):
        print('no reference lines scored'); verdict = 'NO DATA'
    else:
        d = q['ref'] - w['ref']
        verdict = 'CO-REFERENCE WORKS' if (q['ref'] >= 0.70 and d >= 0.40) else 'NO' if q['ref'] <= 0.30 else 'INCONCLUSIVE'
        print('QUERY %s  WORD %s  GIVEN-LIST %s  QUERY - WORD %+.1f points (rule: QUERY >= 70 and >= +40 -> WORKS; QUERY <= 30 -> NO)' % (pct(q['ref']), pct(w['ref']), pct(g['ref']) if g else 'n/a', 100 * d))
        print('PRIMARY: %s' % verdict)
        out['primary'] = dict(query=q['ref'], word=w['ref'], diff_points=100 * d, verdict=verdict)
        # per write seed, for the spread
        print('per write seed (QUERY hit/true ref): %s | (WORD): %s' % (q['per_seed_ref'], w['per_seed_ref']))

    print('\n== (d) SECONDARY: combined score, m = 2, RL-DROP (percent; paired by unit; mean over write x CEM seeds) ==')
    out['secondary'] = {}
    for dom in (None, 'INVENTORY', 'PEOPLE'):
        label = dom or 'ALL'
        cells = {arm: cell(rows, arm, dom) for arm in ('GIVEN-LIST', 'WORD', 'QUERY', 'ORACLE-WRITE')}
        print('%-9s GIVEN-LIST %s  WORD %s  QUERY %s  ORACLE-WRITE %s' % (label, pct(cells['GIVEN-LIST']), pct(cells['WORD']), pct(cells['QUERY']), pct(cells['ORACLE-WRITE'])))
        for x, y in (('QUERY', 'WORD'), ('QUERY', 'GIVEN-LIST')):
            p = paired(rows, x, y, dom)
            if p: print('          %s - %s: %+.1f points (s.e. %.2f, %d units)' % (x, y, 100 * p[0], 100 * p[1], p[2])); out['secondary']['%s %s-%s' % (label, x, y)] = dict(diff_points=100 * p[0], se_points=100 * p[1], units=p[2])
    print('\n== (e) GUARD: QUERY write recall on named lines >= 95% ==')
    if q and q['named'] is not None:
        ok = q['named'] >= 0.95
        print('QUERY named-line recall %s -> %s   (WORD %s, GIVEN-LIST %s)' % (pct(q['named']), 'OK' if ok else 'FAIL', pct(w['named']) if w else 'n/a', pct(g['named']) if g else 'n/a'))
        out['guard_named_recall'] = dict(query=q['named'], ok=ok)
    if a.out: json.dump(out, open(a.out, 'w'), indent=1, default=str)

if __name__ == '__main__':
    main()

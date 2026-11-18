#!/usr/bin/env python3
"""Summarize verifier_k15_raw.jsonl. usage: verifier_k15_summ.py [check|hash|time|cmp|fp64|err]"""
import json, sys, collections, statistics
rows = []
for line in open('/home/blythboy/serving/bench/notes/verifier_k15_raw.jsonl'):
    try: d = json.loads(line)
    except Exception: continue
    rows.append(d)
what = sys.argv[1] if len(sys.argv) > 1 else 'check'
by = collections.defaultdict(list)
for d in rows:
    r = d['r']; by[(r['component'], r['users'], r['tree'].replace('wt/', ''))].append((d['tag'], r))
comps = []
for d in rows:
    if d['r']['component'] not in comps: comps.append(d['r']['component'])
if what == 'err':
    for d in rows:
        if 'error' in d['r']: print(d['tag'], d['r']['error'][-300:])
if what == 'check':
    for c in comps:
        for u in (1, 4, 16, 32):
            for t in ('stock', 'integration', 'k15', 'k15-nok1'):
                rs = [r for _, r in by.get((c, u, t), []) if 'bit_exact_eager' in r]
                if not rs: continue
                e = sum(r['bit_exact_eager'] for r in rs); g = sum(r['bit_exact_graph'] for r in rs)
                print(f"{c:34s} u{u:<2d} {t:11s} runs={len(rs)} exact_eager={e} exact_graph={g}")
if what == 'hash':
    for c in comps:
        for u in (1, 4, 16, 32):
            allh = {}
            for t in ('stock', 'integration', 'k15', 'k15-nok1'):
                rs = [r for _, r in by.get((c, u, t), []) if 'sha256_eager' in r]
                if not rs: continue
                he = collections.Counter(r['sha256_eager'] for r in rs); hg = collections.Counter(r['sha256_graph'] for r in rs)
                eq = sum(r['eager_equals_graph'] for r in rs)
                allh[t] = set(he) | set(hg)
                print(f"{c:34s} u{u:<2d} {t:11s} runs={len(rs)} distinct_eager={len(he)} distinct_graph={len(hg)} distinct_all={len(allh[t])} eager==graph {eq}/{len(rs)}  top={(he+hg).most_common(1)[0]}")
            if 'k15' in allh and 'k15-nok1' in allh:
                print(f"{'':34s}     k15 vs nok1: same_set={allh['k15']==allh['k15-nok1']} overlap={len(allh['k15']&allh['k15-nok1'])}")
            if 'stock' in allh and 'integration' in allh:
                print(f"{'':34s}     stock vs integration: same_set={allh['stock']==allh['integration']}")
if what == 'time':
    for c in comps:
        for u in (1, 4, 16, 32):
            out = {}
            for t in ('integration', 'k15'):
                rs = [r for tag, r in by.get((c, u, t), []) if 'graph' in r and isinstance(r['graph'], dict) and tag.startswith('t')]
                if rs: out[t] = ([r['graph']['median_us'] for r in rs], [r['eager']['median_us'] for r in rs])
            if len(out) == 2:
                gi, ei = out['integration']; gk, ek = out['k15']
                mgi, mgk, mei, mek = map(statistics.median, (gi, gk, ei, ek))
                print(f"{c:26s} u{u:<2d} n={len(gi)}/{len(gk)} graph int {mgi:8.1f} [{min(gi):.1f}-{max(gi):.1f}] k15 {mgk:8.1f} [{min(gk):.1f}-{max(gk):.1f}] x{mgi/mgk:.3f} saved {mgi-mgk:7.1f}us | eager int {mei:8.1f} [{min(ei):.1f}-{max(ei):.1f}] k15 {mek:8.1f} [{min(ek):.1f}-{max(ek):.1f}] x{mei/mek:.3f} saved {mei-mek:7.1f}us")
if what == 'cmp':
    keys = ('frac_diff', 'n_diff', 'n_ulp_1', 'n_ulp_2', 'n_ulp_gt2', 'max_ulp', 'mean_ulp_of_diff', 'max_abs', 'max_abs_over_golden_rms', 'mean_abs', 'nonfinite_out')
    trees = sys.argv[2:] or ['k15']
    for c in comps:
        for u in (1, 4, 16, 32):
            for t in trees:
                rs = [r for _, r in by.get((c, u, t), []) if 'compare' in r]
                seen = set()
                for r in rs:
                    for m in ('eager', 'graph'):
                        x = r['compare'][m]; sig = tuple(x.get(k) for k in keys)
                        if sig in seen: continue
                        seen.add(sig)
                        print(f"{c:30s} u{u:<2d} {t:11s} {m:5s} shape_ok={x['match_shape'] and x['match_dtype']} " + ' '.join(f"{k}={x.get(k)}" for k in keys))

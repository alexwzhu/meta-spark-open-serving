#!/usr/bin/env python3
"""Summarize bench/notes/k15_worker_raw.jsonl: bit checks, k15 vs k15-nok1 hashes, interleaved timing."""
import collections
import json
import statistics as st

rows = [json.loads(l) for l in open('/home/blythboy/serving/bench/notes/k15_worker_raw.jsonl') if l.strip()]
bit = collections.defaultdict(list)
tim = collections.defaultdict(list)
obs = {}
errs = []
for row in rows:
    r = row['r']
    key = (r['component'], r['users'], r['tree'].replace('wt/', ''))
    if 'error' in r:
        errs.append((row['tag'], key, r['error'][-200:]))
        continue
    bit[key].append((r.get('bit_exact_eager'), r.get('bit_exact_graph'), r.get('eager_equals_graph'), r['sha256_eager'], r['sha256_graph'], r.get('finite')))
    if row.get('obs'):
        obs[key] = row['obs']
    if 'graph' in r:
        tim[key].append((r['graph']['median_us'], r['eager']['median_us']))
print('errors:', errs)
comps = []
for k in bit:
    if k[0] not in comps:
        comps.append(k[0])
print('\nBIT CHECK vs stock golden (passes eager/graph of n; eager==graph count; finite; distinct shas)')
for c in comps:
    for u in (1, 4, 16, 32):
        for t in ('stock', 'integration', 'k15', 'k15-nok1'):
            v = bit.get((c, u, t))
            if not v:
                continue
            shas = sorted(set(x[3] for x in v) | set(x[4] for x in v))
            print(f"{c:28s} u{u:<3d} {t:12s} eager {sum(1 for x in v if x[0])}/{len(v)} graph {sum(1 for x in v if x[1])}/{len(v)} e==g {sum(1 for x in v if x[2])}/{len(v)} finite {sum(1 for x in v if x[5])}/{len(v)} shas {shas}")
print('\nK1 INTERACTION: k15 vs k15-nok1 (reproducible = one sha over all runs, eager and graph)')
for c in comps:
    for u in (1, 4, 16, 32):
        a = bit.get((c, u, 'k15'))
        b = bit.get((c, u, 'k15-nok1'))
        if not a or not b:
            continue
        sa = set(x[3] for x in a) | set(x[4] for x in a)
        sb = set(x[3] for x in b) | set(x[4] for x in b)
        if len(sa) == 1 and len(sb) == 1:
            verdict = 'EQUAL' if sa == sb else 'DIFFERENT (K1 FAILURE)'
        else:
            verdict = f'not reproducible (k15 {len(sa)} shas / {2 * len(a)} samples, nok1 {len(sb)} / {2 * len(b)}); common {len(sa & sb)}'
        print(f"{c:28s} u{u:<3d} k15 n={len(a)} nok1 n={len(b)}: {verdict}")
print('\nOBSERVED GEMM ARGS')
for k in sorted(obs):
    print(k, obs[k][:400])


def med(key, i):
    v = [x[i] for x in tim.get(key, [])]
    return (st.median(v), min(v), max(v), len(v)) if v else None


print('\nTIMING median of run medians (us) [min-max] n; speedup = integration/k15 - 1')
for c in comps:
    for i, name in ((0, 'graph'), (1, 'eager')):
        for u in (1, 4, 16, 32):
            b = med((c, u, 'integration'), i)
            k = med((c, u, 'k15'), i)
            s = med((c, u, 'stock'), i)
            n = med((c, u, 'k15-nok1'), i)
            if not b or not k:
                continue
            line = (f"{c:28s} u{u:<3d} {name}: int {b[0]:8.2f} [{b[1]:.1f}-{b[2]:.1f}] n={b[3]} rng {100*(b[2]-b[1])/b[0]:.2f}% | "
                    f"k15 {k[0]:8.2f} [{k[1]:.1f}-{k[2]:.1f}] n={k[3]} rng {100*(k[2]-k[1])/k[0]:.2f}% | {100*(b[0]/k[0]-1):+.1f}% save {b[0]-k[0]:+.1f}us")
            if s:
                line += f" | stock {s[0]:.2f} (k15 vs stock {100*(s[0]/k[0]-1):+.1f}%, {s[0]-k[0]:+.1f}us)"
            if n:
                line += f" | nok1 {n[0]:.2f}"
            print(line)

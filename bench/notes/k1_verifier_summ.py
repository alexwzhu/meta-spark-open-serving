#!/usr/bin/env python3
"""Summarize bench/notes/k1_verifier_raw.jsonl: bit checks and interleaved timing."""
import json, statistics as st, collections, sys
rows = [json.loads(l) for l in open('/home/blythboy/serving/bench/notes/k1_verifier_raw.jsonl') if l.strip()]
bit = collections.defaultdict(list); tim = collections.defaultdict(list); errs = []
for row in rows:
    r = row['r']
    key = (r['component'], r['users'], r['tree'].replace('wt/', ''))
    if 'error' in r: errs.append((row['tag'], key, r['error'][-200:])); continue
    bit[key].append((r.get('bit_exact_eager'), r.get('bit_exact_graph'), r.get('eager_equals_graph'), r['sha256_eager'], r['sha256_graph']))
    if 'graph' in r and row['tag'] != 'probe':
        tim[key].append((r['graph']['median_us'], r['eager']['median_us']))
print('errors:', errs)
print('\nBIT CHECK (runs passing eager/graph of total; distinct sha eager|graph)')
for key in sorted(bit):
    v = bit[key]
    print(f"{key[0]:24s} u{key[1]:<3d} {key[2]:12s} eager {sum(1 for x in v if x[0])}/{len(v)} graph {sum(1 for x in v if x[1])}/{len(v)}  shas e={sorted(set(x[3] for x in v))} g={sorted(set(x[4] for x in v))}")
print('\nTIMING median of run medians (us); range; n')
def med(key, i):
    v = [x[i] for x in tim.get(key, [])]
    return (st.median(v), min(v), max(v), len(v)) if v else None
comps = sorted(set(k[0] for k in tim))
for c in comps:
    for u in (1, 4, 16, 32):
        for i, name in ((0, 'graph'), (1, 'eager')):
            b = med((c, u, 'integration'), i); k = med((c, u, 'k1'), i); s = med((c, u, 'stock'), i)
            if not b or not k: continue
            line = f"{c:24s} u{u:<3d} {name}: int {b[0]:9.2f} [{b[1]:.1f}-{b[2]:.1f}] n={b[3]} spread {100*(b[2]-b[1])/b[0]:.2f}% | k1 {k[0]:9.2f} [{k[1]:.1f}-{k[2]:.1f}] n={k[3]} spread {100*(k[2]-k[1])/k[0]:.2f}% | speedup {100*(b[0]-k[0])/b[0]:+.2f}% save {b[0]-k[0]:+.1f}us"
            if s: line += f" | stock {s[0]:.2f} [{s[1]:.1f}-{s[2]:.1f}] n={s[3]}"
            print(line)

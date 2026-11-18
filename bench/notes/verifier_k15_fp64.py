#!/usr/bin/env python3
"""fp64 reference summary. usage: verifier_k15_fp64.py [ref|sweep]"""
import json, sys, collections, statistics as st
rows = [json.loads(l) for l in open('/home/blythboy/serving/bench/notes/verifier_k15_raw.jsonl') if l.startswith('{')]
what = sys.argv[1] if len(sys.argv) > 1 else 'ref'
TOK = {'marlin_experts': {1: 8, 4: 32, 16: 128, 32: 256}, 'marlin_experts_midbatch': {1: 64, 4: 80, 16: 96, 32: 112}}
def stock_block(t):
    for b in (8, 16, 32, 48, 64):
        if t * 8 / 32 / b < 0.9: return b
    return 64
def k15_block(t):
    for b in (8, 16, 32, 48, 64):
        if t * 8 / 256 / b < 0.9: return b
    return 64
if what == 'ref':
    print("comp users tree run mode block | g1 mean/rms/max ulp  eqKM notKM | g2 mean/rms/max  eqKM | pipe: fracCR mean_ulp rms_err max_abs | fp64: fracCR mean_ulp rms_err | sha_final")
    for d in rows:
        r = d['r']
        if not d['tag'].startswith('f') or 'reference' not in r: continue
        ref = r['reference']
        for m in ('eager', 'graph'):
            a = ref[m]; g1 = a['gemm1']; g2 = a['gemm2']; p = a['final_vs_pipeline']; f = a['final_vs_fp64']
            print(f"{r['component'].replace('marlin_experts','me'):16s} u{r['users']:<2d} {r['tree'][3:]:11s} {d['tag'][:2]} {m[0]} b{ref['moe_block_size'][0]:<2d} | {g1['mean_ulp_err']:.5f} {g1['rms_ulp_err']:.5f} {g1['max_ulp_err']:.3f} {g1['frac_equal_kernel_model']:.6f} {g1['n_not_kernel_model']:5d} | {g2['mean_ulp_err']:.5f} {g2['rms_ulp_err']:.5f} {g2['max_ulp_err']:.3f} {g2['frac_equal_kernel_model']:.6f} | {p['frac_correctly_rounded']:.5f} {p['mean_ulp_err']:.5f} {p['rms_err']:.4g} {p['max_abs_err']:.4g} | {f['frac_correctly_rounded']:.5f} {f['mean_ulp_err']:.5f} {f['rms_err']:.4g} | {a['sha_final']} order_chk={ref['fp64_gemm_order_check_max_rel']}")
if what == 'sweep':
    METRICS = [('gemm1', 'n_not_kernel_model'), ('gemm1', 'rms_ulp_err'), ('gemm1', 'mean_ulp_err'), ('gemm2', 'n_not_kernel_model'), ('gemm2', 'rms_ulp_err'),
               ('final_vs_pipeline', 'frac_correctly_rounded'), ('final_vs_pipeline', 'mean_ulp_err'), ('final_vs_pipeline', 'rms_err'), ('final_vs_fp64', 'mean_ulp_err'), ('final_vs_fp64', 'rms_err')]
    for d in rows:
        r = d['r']
        if not d['tag'].startswith('s') or 'reference' not in r: continue
        ref = r['reference']; base = r['component'].replace('_sweep_fp64', ''); t = TOK[base][r['users']]
        sb, kb = stock_block(t), k15_block(t)
        samples = [ref['block_sweep']] + [e['sweep'] for e in ref['resamples']]
        print(f"\n== {base} {t} tokens: stock block {sb}, k15 block {kb}; {len(samples)} samples; g1 n={samples[0][str(sb)]['gemm1']['n']}")
        print("   repro distinct_in_5 / spanning experts per block (base sample): " + ' '.join(f"b{b}:{s['distinct_outputs_in_5_runs']}/{s['experts_spanning_blocks']}" for b, s in samples[0].items()))
        print("   repro distinct_in_5 max over resamples: " + ' '.join(f"b{b}:{max(s[b]['distinct_outputs_in_5_runs'] for s in samples)}(span max {max(s[b]['experts_spanning_blocks'] for s in samples)})" for b in samples[0]))
        for stage, key in METRICS:
            vals = {b: [s[b][stage][key] for s in samples] for b in samples[0]}
            line = ' '.join(f"b{b}:{st.mean(v):.6g}" for b, v in vals.items())
            dif = [k - s for k, s in zip(vals[str(kb)], vals[str(sb)])]
            sd = st.stdev(dif) if len(dif) > 1 else 0
            tstat = st.mean(dif) / (sd / len(dif) ** 0.5) if sd > 0 else float('nan')
            pos = sum(x > 0 for x in dif); neg = sum(x < 0 for x in dif)
            allmeans = [st.mean(v) for v in vals.values()]
            print(f"   {stage[:9]:9s}.{key:22s} means {line} | k15-stock paired: mean {st.mean(dif):+.4g} sd {sd:.3g} t {tstat:+.2f} (+{pos}/-{neg}) rel {st.mean(dif)/st.mean(vals[str(sb)]) if st.mean(vals[str(sb)]) else 0:+.3%} | spread over blocks {min(allmeans):.6g}..{max(allmeans):.6g}")

# K3 verifier notes (running log; a successor continues from the last entry)

Started 2026-11-18. Branch k3 HEAD 0f337d5 (wt/k3), base integration 105cd0f, stock 297e54f.
Blind: have NOT read the K3 entry in LEDGER.md nor bench/notes/k3_*.

## Resume
- `nohup bench/notes/verifier_k3_matrix.sh &` is resumable (skips finished tags). Raw: verifier_k3_raw.jsonl, stderr/fp8_probe: verifier_k3_stderr.log.
- Tags: st_ = attn_qk_kv_store, ex_ = attn_qk_kv_store_exhaustive; r1 has stock too; r1..r5 interleave integration/k3.
- After matrix: summarize, append LEDGER block (one `cat >>`), only then read worker entry.

## Diff (integration..k3, 5 files, +63/-18)
- kernels/ops/attention/muse_spark_qk_norm_rope_store.py: FP8 clamp now tl.maximum/minimum(..., propagate_nan=ALL). SHARED with the TRT-LLM path.
- base_attn_backend.py: new hook get_fused_fp8_kv_write_buffers -> None. hybrid_attn_backend.py forwards it.
- flashattention_backend.py: gate extracted to _casts_query_to_kv_dtype; get_fused_kv_write_buffers split (bf16 check kept in front, rest in _fused_kv_write_buffers); new fp8 getter.
- models/muse_spark.py: _fused_kv_store: TRT-LLM branch as before; else asks backend.get_fused_fp8_kv_write_buffers.
- Components that run it: attn_qk_kv_store, attn_qk_kv_store_exhaustive (only ones that import MuseSpark1xAttention / FusedQKNorm).

## 07:0x UTC first results (raw in verifier_k3_raw.jsonl)
- ex u1 k3: bit_exact eager+graph TRUE, graph 12.45us. st u1: k3 TRUE graph 9.80 / eager 228.7; integration TRUE graph 20.05 / eager 318.4.
- fp8_probe (stderr log, diagnostic printed by the component on k3 run): torch 2.14.1+cu130 CUDA bf16->fp8 cast SATURATES (465, 1e3, inf -> 0x7E; -inf -> 0xFE),
  NaN of either sign -> 0x7F (torch CPU gives 0xFF for negative NaN: 127 mismatches, all NaN). Triton 3.8.0 f32->fp8e4nv store == torch CUDA on all 65536 bf16
  patterns with no clamp and with the NaN-propagating clamp; old non-propagating clamp differs on all 254 NaN patterns (0xFE instead of 0x7F).

## Static findings
- Container: torch 2.14.1+cu130, triton 3.8.0. torch/headeronly/util/Float8_e4m3fn.h fp8e4m3fn_from_fp32_value: >=480 or inf -> 0x7e, NaN -> 0x7f,
  RNE, carry into 0x7f -> 0x7e, then |= sign (so CPU -NaN = 0xff; CUDA build gives 0x7f per probe). Older torch returned 0x7f for overflow => version dependent.
- Stock path on FA backend: FusedQKNorm(kv_store=None) -> bf16 q,k; forward_extend/decode: pool.set_kv_buffer -> k.to(fp8), v.to(fp8) (torch CUDA cast), JIT store_cache
  (reserved_skip_index=0: slot 0 NOT written by stock on CUDA), then prepare_paged_mha_query q.to(fp8).
- k3 path: one Triton kernel: x->bf16->f32 (Q,K) / raw bf16->f32 (V), NaN-propagating clamp +-448, implicit f32->fp8 store to Q_OUT / K_CACHE / V_CACHE; loc==0 skipped.
  Input domain of the cast = bf16-representable values only => 65536 patterns is exhaustive.
- Gate: FA backend only when kv_cache_dtype==fp8_e4m3fn, k/v_scale None, _casts_query_to_kv_dtype (dtype_str!=auto, head_dim<=256, not mxfp8, not (prefill and FA4)),
  + pre-existing guards (no MLA, cross-attn, index translation, shard pool, fa_skip_kv_cache, CP, dcp mask, K/V head mismatch, buffer shape/stride), + muse gate
  (not unified memory, decode or target_verify only). bf16 getter (mimo_v2) logic unchanged (bf16 check first, same guards).
- BLOCK_M differs stock vs k3 at T=56 (bs 7 verify): n_rows T*(Hq+Hkv) vs T*(Hq+2Hkv) straddles 1024 (TP8 rank 16/2 heads: 1008 vs 1120) / 8192 (TP1: 8064 vs 8960).
  Checked by CPU-only triton compile (bench/notes/k3v/ttgir.py, outputs in k3v/): reduce operand layout is sizePerThread [1,1], threadsPerWarp [1,32], warpsPerCTA [2,2]
  for BLOCK_M 4/8/16, with and without the KV store => per-row reduction order independent of BLOCK_M; PTX fma/mul/add counts identical kv0 vs kv1. Not bench-testable (T fixed).
- Clamp lowers to PTX max.NaN.f32 / min.NaN.f32 (llvm.maximum/minimum).
- Mutation test (scratch copies of wt/k3/python under bench/notes/k3v/mutA|mutB, NOT worktrees; delete when done; run with bench/notes/k3v/mut.sh, tags mutA_*/mutB_*):
  mutA = k3 with the old non-NaN-propagating clamp (expect FAIL on ex and st => fused path is the one running and NaN bytes are checked);
  mutB = k3 without the slot-0 skip (expect FAIL on st which has a padding row, PASS on ex which has none).

## ~07:15 UTC
- mutA (old clamp) FAILS check on ex u1 and st u1 (bit_exact eager+graph false) => the fused path is what runs on k3 in the bench, and NaN-only byte differences are caught.
- r1 u1,u4: k3 / integration / stock all bit-exact on st and ex. st graph u1 9.80 (k3) vs 20.05 (int) vs 20.14 (stock); u4 11.0 vs 21.43 vs 21.5.
- PDL: fused kernel does gdc_wait + gdc_launch_dependents at its top (pre-existing). On k3 the next launch after it is FA3's first kernel (stubbed in the bench) instead of
  torch casts. Stock store_cache (kvcache.cuh) also triggers its secondary before its stores, and on a bf16-KV FA config is directly followed by FA3, so the same assumption
  (FA3's first launch is not a PDL secondary that skips the wait) already exists in stock; but this adjacency is NOT exercised on the VM. flash_ops.so imports cudaLaunchKernelExC
  (cluster launch at least); cannot tell PDL from the binary.
- Server gate inputs: Muse override sets kv_cache_dtype fp8_e4m3 (arg_groups/overrides.py:317) => dtype_str != auto; RadixAttention built without quant_config => k_scale None.
  Not checkable on VM: kv_index_translator.is_translating, _kv_shard_pool, fa_skip_kv_cache, pool buffer shape/stride under --enable-hierarchical-cache; if any fails the
  getter returns None and the stock path runs (no gain, no risk).
- Rules: 5 files all under python/sglang, none under srt/model_loader, max added line 87 chars, black clean, diff 7.5 KB, no renames/binaries.
- Bench weakness noted: K/V pool bytes in the graph check were already written by the eager runs (idempotent), so bit_exact_graph proves Q and "no wrong write", not "graph wrote K/V".

## 07:36 UTC matrix DONE (68 raw lines). Summary (python3 bench/notes/verifier_k3_summ.py):
== bit checks (eager, graph, eager==graph) per run
('attn_qk_kv_store', 'wt/integration', 1) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/integration', 4) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/integration', 16) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/integration', 32) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/k3', 1) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/k3', 4) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/k3', 16) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/k3', 32) 5 runs ALL PASS
('attn_qk_kv_store', 'wt/stock', 1) 1 runs ALL PASS
('attn_qk_kv_store', 'wt/stock', 4) 1 runs ALL PASS
('attn_qk_kv_store', 'wt/stock', 16) 1 runs ALL PASS
('attn_qk_kv_store', 'wt/stock', 32) 1 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/integration', 1) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/integration', 4) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/integration', 16) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/integration', 32) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/k3', 1) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/k3', 4) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/k3', 16) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/k3', 32) 2 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/stock', 1) 1 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/stock', 4) 1 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/stock', 16) 1 runs ALL PASS
('attn_qk_kv_store_exhaustive', 'wt/stock', 32) 1 runs ALL PASS
('mut:mutA_oldclamp_ex_u1', 'bench/notes/k3v/mutA', 1) 1 runs [(False, False, True)]
('mut:mutA_oldclamp_st_u1', 'bench/notes/k3v/mutA', 1) 1 runs [(False, False, True)]
('mut:mutB_slot0_ex_u1', 'bench/notes/k3v/mutB', 1) 1 runs ALL PASS
('mut:mutB_slot0_st_u1', 'bench/notes/k3v/mutB', 1) 1 runs [(False, False, True)]
== timing, us per call (2 layers); median of run medians [min..max] n
attn_qk_kv_store
  u1
  stock graph 20.14 [20.14..20.14] n=1
  stock eager 310.68 [310.68..310.68] n=1
  integration graph 20.30 [20.05..20.34] n=5
  integration eager 319.63 [311.07..326.50] n=5
  k3 graph 9.98 [9.80..10.05] n=5
  k3 eager 230.12 [228.66..237.81] n=5
  graph: saving 10.32 us/call = 5.16 us/layer, -50.8% time, speedup 2.034x
  eager: saving 89.51 us/call = 44.75 us/layer, -28.0% time, speedup 1.389x
attn_qk_kv_store
  u4
  stock graph 21.50 [21.50..21.50] n=1
  stock eager 328.65 [328.65..328.65] n=1
  integration graph 21.49 [21.43..21.53] n=5
  integration eager 326.54 [314.17..333.49] n=5
  k3 graph 11.07 [10.98..11.17] n=5
  k3 eager 233.81 [229.01..242.40] n=5
  graph: saving 10.42 us/call = 5.21 us/layer, -48.5% time, speedup 1.941x
  eager: saving 92.73 us/call = 46.37 us/layer, -28.4% time, speedup 1.397x
attn_qk_kv_store
  u16
  stock graph 26.19 [26.19..26.19] n=1
  stock eager 316.89 [316.89..316.89] n=1
  integration graph 26.27 [26.20..26.34] n=5
  integration eager 325.57 [312.85..335.81] n=5
  k3 graph 15.78 [15.73..15.87] n=5
  k3 eager 235.85 [230.31..244.83] n=5
  graph: saving 10.49 us/call = 5.25 us/layer, -39.9% time, speedup 1.665x
  eager: saving 89.72 us/call = 44.86 us/layer, -27.6% time, speedup 1.380x
attn_qk_kv_store
  u32
  stock graph 33.43 [33.43..33.43] n=1
  stock eager 321.02 [321.02..321.02] n=1
  integration graph 33.35 [33.24..33.48] n=5
  integration eager 320.54 [313.73..330.67] n=5
  k3 graph 22.21 [22.09..22.30] n=5
  k3 eager 234.44 [228.66..240.36] n=5
  graph: saving 11.14 us/call = 5.57 us/layer, -33.4% time, speedup 1.502x
  eager: saving 86.10 us/call = 43.05 us/layer, -26.9% time, speedup 1.367x
attn_qk_kv_store_exhaustive
  u1
  stock graph 23.24 [23.24..23.24] n=1
  stock eager 323.50 [323.50..323.50] n=1
  integration graph 23.21 [23.19..23.23] n=2
  integration eager 332.75 [326.62..338.89] n=2
  k3 graph 12.61 [12.45..12.77] n=2
  k3 eager 226.65 [217.94..235.36] n=2
  graph: saving 10.60 us/call = 5.30 us/layer, -45.7% time, speedup 1.841x
  eager: saving 106.10 us/call = 53.05 us/layer, -31.9% time, speedup 1.468x
attn_qk_kv_store_exhaustive
  u4
  stock graph 23.30 [23.30..23.30] n=1
  stock eager 314.53 [314.53..314.53] n=1
  integration graph 23.29 [23.28..23.30] n=2
  integration eager 327.65 [324.61..330.70] n=2
  k3 graph 12.62 [12.58..12.67] n=2
  k3 eager 232.46 [230.68..234.24] n=2
  graph: saving 10.66 us/call = 5.33 us/layer, -45.8% time, speedup 1.845x
  eager: saving 95.19 us/call = 47.60 us/layer, -29.1% time, speedup 1.410x
attn_qk_kv_store_exhaustive
  u16
  stock graph 23.30 [23.30..23.30] n=1
  stock eager 316.35 [316.35..316.35] n=1
  integration graph 23.28 [23.22..23.34] n=2
  integration eager 327.00 [324.03..329.97] n=2
  k3 graph 12.62 [12.60..12.64] n=2
  k3 eager 231.64 [227.90..235.38] n=2
  graph: saving 10.66 us/call = 5.33 us/layer, -45.8% time, speedup 1.845x
  eager: saving 95.36 us/call = 47.68 us/layer, -29.2% time, speedup 1.412x
attn_qk_kv_store_exhaustive
  u32
  stock graph 23.22 [23.22..23.22] n=1
  stock eager 320.82 [320.82..320.82] n=1
  integration graph 23.32 [23.32..23.33] n=2
  integration eager 325.64 [323.79..327.50] n=2
  k3 graph 12.64 [12.60..12.69] n=2
  k3 eager 235.71 [230.80..240.61] n=2
  graph: saving 10.68 us/call = 5.34 us/layer, -45.8% time, speedup 1.845x
  eager: saving 89.94 us/call = 44.97 us/layer, -27.6% time, speedup 1.382x
- mutation copies deleted. Next: ledger append, then compare with worker.
- 07:40 UTC ledger block + comparison appended. DONE.

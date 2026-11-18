# K15 precision evidence + bench --compare (running notes; successor: continue from last entry)

Started 2026-11-18. Owner: precision/tooling worker. Do NOT edit sglang/ or wt/. No okc.
Raw results: bench/notes/k15_precision_raw.jsonl. Backups: bench/notes/k15_backup/ (bench.py.orig = before my edits).

## Plan
1. bench/precision.py: golden parser + compare stats (ulps etc). bench.py: `--compare` (lazy import, no change otherwise).
2. bench/components/marlin_experts_fp64.py (+ _midbatch_fp64): run() = same as base component;
   `reference_report(state, eager, graph)` hook -> result["reference"] in bench.py.
3. Matrix: stock/candidate/k15 x 8 shapes on fp64; k15 --compare on all Marlin components; 1-user --check.
4. README section, LEDGER append (one cat >> heredoc).

## Kernel facts (read from source, stock tree)
- Block size: stock tokens*8/32/bs < 0.9 (tokens < 3.6*bs); k15 tokens*8/256/bs < 0.9 (tokens < 28.8*bs); candidates 8,16,32,48,64, falls through to 64.
  tokens: 8 -> 8/8; 32 -> 16/8; 64,80,96,112 -> 32/8; 128 -> 48/8; 256 -> 64/16; 512 -> 64/32; >=2048 -> 64/64 (same).
- NVFP4 Marlin dequant (marlin/dequant.h kFE2M1f skip_flop, marlin_template.h write()):
  fp4 nibble -> bf16 bits = fp4 * 2^-126 (subnormal for 0.5); block scale e4m3 -> bf16 = s * 2^7; w' = hmul(fp4', s') exact (<= 6 bits);
  mma fp32 accumulate (use_fp32_reduce) of x_bf16 * w'; out = hmul2(float2bf16(acc), G) with G = bf16(global_scale) * 2^119.
  So real path = rn_bf16( rn_bf16(sum x*fp4*s * 2^-119) * g_bf16 * 2^119 ): TWO bf16 roundings per GEMM even with exact accumulation.
- silu_and_mul: fp32 x/(1+expf(-x)) * up -> bf16. finalize (triton): fp32 y=x*w; var=mean(y^2); y*=rsqrt(var+eps); acc+=y*s over live slots -> bf16.

## Log
- bench/precision.py + `--compare` in bench.py done and tested (--list, stock --check u1 ok). NOTE another agent edits bench.py concurrently (added marlin_experts_bigbatch): re-read before every edit, edit via read+os.replace.
- components marlin_experts_fp64 / marlin_experts_midbatch_fp64 done (hook `reference_report` -> result["reference"]).
  First run stock u1: gemm1 tree == kernel_model on 99.97% (29/98304 differ), gemm2 99.93%; silu_mul and finalize kernels correctly rounded ~100%.
  => dequant (low nibble = even column, e4m3 block scale, bf16 global scale) and two-rounding model proven.
- wt/k15 HEAD is c78ce07 (other worker's WIP on top of 16631d2: divides by global_num_experts unconditionally; same numerics here).
- Surprise: k15 u4 (32 tokens, block 8 vs stock 16) is BYTE-EQUAL to stock (--check passes). u16/u32 differ on ~0.15% of elements.
- Matrix: `nohup python3 bench/notes/k15_precision_run.py > bench/notes/k15_precision_run.log 2>&1 &` (resumable; raw -> k15_precision_raw.jsonl)
- CPU unit test of precision.py passed (ulp line, +-0, NaN/inf counting, int/bool/scalar/empty tensors, mismatch -> not ok; rn_bf16 == torch cast on 2M fp32 values). Fixed empty-tensor parse bug.
- `--compare --check` on verify_input_load (int64), attn_decode_metadata (4 int32 tensors), attn_qk_kv_store: no crash, n_diff 0, rc 0.
- README section appended (cat >>). Summary script: python3 bench/notes/k15_precision_summ.py > bench/notes/k15_precision_summary.txt
- Why u4 is byte-equal: marlin_template.h:479 iters = div_ceil(k_tiles*n_tiles*parallel, gridDim.x), parallel = ACTIVE block count.
  Block 16 -> 8 keeps thread_m_blocks=1 (same tile config, same grid); if no expert has > 8 routes the active block count is the same -> same k-split -> same bytes. Data dependent.
- Interim (marlin_experts, 3 trees): candidate == stock everywhere (same shas). k15 == stock at 8 and 32 tokens. At 128/256: GEMM-level stats identical
  (mean_ulp_err 0.3489 both; n_not_kernel_model g1 257 vs 263 / 476 vs 482, g2 401 vs 387 / 722 vs 684). final_vs_pipeline frac_correctly_rounded
  stock 0.9888/0.9885 vs k15 0.9878/0.9873 -> looked slightly worse, so built an ordering-noise measurement:
- Added block sweep: components marlin_experts_sweep_fp64 / marlin_experts_midbatch_sweep_fp64 (stock tree forced to each block size by overriding
  module tuple _MARLIN_BLOCK_SIZE_M_CANDIDATES at runtime, + 8 resampled hidden/routes seeds 10000..10007 with same weights).
  Finding at 128 tokens: only TWO distinct byte results when active-block count is equal: {8,16} (thread_m_blocks=1, small-batch tile config) vs {32,48,64}.
  stock-forced-8 sha == k15 sha (cc327f4e). Resamples at 128 tok: frac_CR k15-order better in 5/8, worse 3/8 -> the 0.001 gap is ordering noise.
  GEMM-level n_not_kernel_model: small-config order lower in 7/8 (g1) and 6/8 (g2).
- Sweep matrix: `nohup python3 bench/notes/k15_precision_run.py sweep > bench/notes/k15_precision_run_sweep.log 2>&1 &` (kind "sweep" in raw jsonl)
- fp64 matrix (24 runs, 3 trees x 8 shapes) and sweep matrix (8 stock runs) DONE, all rc 0. Summary: bench/notes/k15_precision_summary.txt.
  Ordering noise totals over the 5 shapes where orders differ (45 paired samples, k15-order better/equal/worse):
  final_vs_pipeline frac_correctly_rounded 26/1/18, rms_err 25/4/16; final_vs_fp64 rms_err 6/31/8; gemm1 n_not_kernel_model 31/2/12; gemm2 37/1/7.
  => k15 not worse; main-seed gap at 128/256 (0.9888->0.9878, 0.9885->0.9873) is within ordering noise.
- Driver prefill reps trimmed to stock x2, k15 x2 (file edited; running driver still has old list -> kill and restart it when it reaches rep>=1 or candidate prefill).
- Remaining: compare jobs (k15 on 5 Marlin comps x 4 loads, candidate on 2), prefill noise floor, LEDGER append, final report.
- 09:5x: background bash will kill the old driver at 56 log lines and restart 'k15_precision_run.py fp64 compare' with the trimmed prefill list (if lost in a reboot: just rerun that command; it resumes).
- k15 --compare rows done for marlin_experts, midbatch, marlin_moe_routed, moe_routed_experts, prefill (see summary). --compare alone exits 0 on a differing shape; with --check it exits 1 (BIT CHECK FAILED) as before.
- Byte-equal (check pass) on k15: marlin_experts u1,u4; marlin_moe_routed u1,u4; moe_routed_experts u1,u4; prefill u1 (512 tok, block 64->32, still equal).
- SURPRISE 2: k15 marlin_moe_routed u16/u32 has eager != graph (stock passes --check there, i.e. is reproducible). Hypothesis: with block ~ average load, experts with > block
  routes span 2+ blocks; the aligner's order inside an expert bucket is not deterministic, and a row's k-split depends on which block (par_id) it lands in
  (marlin_template.h slice_col_par). Stock only has multi-block experts in prefill >= ~1500 tokens (its known non-reproducibility); k15 brings it to decode.
  Testing: bench/notes/k15_repro.sh (3 reps k15+stock, marlin_moe_routed u16/u32, kind=repro in raw; log bench/notes/k15_repro.log).
- CONFIRMED (bench/notes/k15_repro.log): k15 marlin_moe_routed u16: eager/graph shas over 2 reps = 426adf9d/3e6ace58, 336aa468/3e6ace58 (+336aa468/426adf9d in the matrix run) -> run-to-run
  NON-reproducible; u32 likewise (4 distinct shas in 2 reps). Stock same component: one sha per load, --check passes every rep.
- Mechanism proven on the STOCK tree (sweep now records distinct_outputs_in_5_runs + experts_spanning_blocks; raw kind=sweep_repro, u16/u32):
  0 experts with routes > block -> always 1 distinct output (all 72 such cells); >=1 spanning expert -> up to 5 distinct in 5 runs (128 tok block 8: 2 of 4 samples varied; 256 tok block 8: 9/9 samples, 5 distinct each).
  So: aligner's order inside an expert bucket is not deterministic + a row's k-split depends on its block index => multi-block experts are non-reproducible.
  Stock rule keeps block >= 8.9x mean local load (never multi-block in decode); k15 rule block >= 1.11x mean local load (multi-block is common).
- ALL RUNS DONE. Prefill >= 2048: k15-vs-stock-golden n_diff is inside the stock-vs-stock-golden range (see summary). Summary regenerated; backups refreshed.
- Remaining: LEDGER append (single cat >> heredoc), final report.
- LEDGER appended (block '#### K15 - precision evidence and compare mode').
- LEDGER correction line appended (54 paired samples; prefill 8192 wording). DONE; final report sent.

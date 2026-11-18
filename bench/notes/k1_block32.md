# K1 block-size-32 coverage (component marlin_experts_midbatch)

Raw results: bench/notes/k1_block32_raw.jsonl (one JSON line per bench run, tag says the phase).
Runner: bench/notes/k1b32_run.sh. Mapping: --users 1/4/16/32 -> 64/80/96/112 tokens.
Selection rule (stock muse_spark_fp4_moe.py:410): first block in (8,16,32,48,64) with tokens*8/32/block < 0.9
-> tokens 1..28: 8, 29..57: 16, 58..115: 32, 116..172: 48, 173+: 64.

## Log
- Goldens saved from wt/stock only (07:11-07:12 UTC): u1/64tok sha 620b37e56b990332, u4/80tok 279c34df7104eb02, u16/96tok 46ed9fb6f9773552, u32/112tok fec7dc750700cd83.
- Observed in every run (stderr diag, wrapped moe_wna16_marlin_gemm): both GEMMs get moe_block_size=32, is_ep=True, caller flag expert_ids_are_sorted=True at all four loads (size_m 64/512, 80/640, 96/768, 112/896).
- Stock reproducibility: 4/4 --check passes per load on wt/stock (eager and graph), same sha as the golden each time -> 5 identical stock samples per shape. Stock IS reproducible at these shapes.
- Negative test: component temporarily changed to add 0.03125 to hidden[:, 0] (file restored afterwards, verified); wt/stock --check fails eager and graph at all four loads (shas 6fb527f2b04558d4 / 4da87e684cc8bf39 / 909e0167d22b50c3 / f85b9592c0b2e6d3).
- Next: bench/notes/k1b32_rounds.sh 1 3 (interleaved wt/integration, wt/k1, --check with timing). If the VM rebooted, rerun the missing rounds; summary: python3 bench/notes/k1b32_summ.py
- Rounds 1-3 done (wt/integration 105cd0f vs wt/k1 2b96683, --check --json with timing): bit check 3/3 pass eager and graph at every load on both trees, shas equal stock's. Timing (median of run medians, us):
  graph u1/64tok: 493.47 -> 477.32 us  +3.38%  runs [492.51, 493.47, 494.64] / [477.07, 477.32, 478.07]  range 0.43% / 0.21%
  graph u4/80tok: 524.55 -> 506.26 us  +3.61%  runs [523.96, 524.55, 524.59] / [507.28, 506.01, 506.26]  range 0.12% / 0.25%
  graph u16/96tok: 480.48 -> 465.09 us  +3.31%  runs [480.48, 480.43, 481.6] / [465.01, 465.09, 466.6]  range 0.24% / 0.34%
  graph u32/112tok: 498.93 -> 481.18 us  +3.69%  runs [499.11, 498.93, 498.46] / [481.36, 480.84, 481.18]  range 0.13% / 0.11%
  eager u1/64tok: 669.01 -> 654.68 us  +2.19%  runs [669.01, 670.97, 667.49] / [654.64, 659.84, 654.68]  range 0.52% / 0.79%
  eager u4/80tok: 698.01 -> 690.45 us  +1.09%  runs [698.01, 705.09, 695.48] / [690.45, 693.57, 683.78]  range 1.38% / 1.42%
  eager u16/96tok: 660.59 -> 644.30 us  +2.53%  runs [657.48, 671.84, 660.59] / [644.3, 643.29, 657.01]  range 2.17% / 2.13%
  eager u32/112tok: 677.43 -> 663.33 us  +2.13%  runs [676.66, 683.94, 677.43] / [663.33, 654.46, 665.96]  range 1.07% / 1.73%

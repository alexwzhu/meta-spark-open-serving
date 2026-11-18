# Profiler notes (started 2026-11-18, integration 105cd0f)

Running log; newest last. Raw ncu reports and CSV exports are in `bench/profiles/`.

## Setup
- ncu 2025.3.1 at /usr/local/cuda/bin/ncu inside `okc`; container runs as root.
- Lock: `bench.py` itself takes `flock(/tmp/gpu.lock, LOCK_EX)` on its own fd before any CUDA
  work (bench.py:119-120). Wrapping the ncu command in `flock /tmp/gpu.lock` would deadlock
  (second open file description on the same file). So ncu runs UNWRAPPED, as SWARM.md and
  bench/README.md say; the profiled python holds the lock from before CUDA init until exit,
  so ncu runs still never overlap a bench run. bench.py not edited.
- Driver: `bench/profiles/prof.sh` (resumable: skips a run whose report exists).

## Method (05:25)
- ncu works: counters readable as root in the container (smoke test verify_input_load u1).
- Pass A (`*_t.csv`): every launch in the process, `--metrics gpu__time_duration.sum
  --cache-control none --clock-control none`. With those two switches the sum of kernel durations of
  one step matches the bench `graph` median (marlin_experts u1: 156 us vs 152 us), so pass-A
  durations are used for time shares. ncu default (base clocks + cache flush, files `*_time.csv`)
  inflates by ~1.3x (205 us / 1071 us at u1 / u32) - do not use those for shares.
- bench.py --no-time runs the step 5x after build: 1 eager, 3 eager warm-ups, 1 graph replay. ncu
  profiles graph nodes too. `step.py` takes the last repetition (= the replay).
- Pass B (`*_d.csv`): `--launch-skip total-per --launch-count per` + sections SpeedOfLight,
  Memory*, Compute*, Occupancy, LaunchStats, SchedulerStats, WarpStateStats, InstructionStats on the
  replay step only (default cache/clock control, so cold caches - right for a 62-layer model where
  each layer's weights are evicted between steps).
- Tools: bench/profiles/{prof.sh,sweep_time.sh,sweep_detail.sh,parse.py,step.py,detail.py}.
  To resume after a reboot: rerun sweep_time.sh then sweep_detail.sh (both skip finished runs).
- GPU: H200, 132 SMs, 64 warps/SM.

## marlin_experts u1 (8 tokens), pass A, step = 14 launches, 156.4 us
- Marlin gate_up 77.7 us (49.7%), Marlin down 43.3 us (27.7%), layer_norm 6.9, align 4.5,
  post_norm_weighted_sum 4.3, add 3.0, act_and_mul 2.9, remap chain (compare, clamp, copy, index,
  fill, where) 12.2 total, workspace fill 1.6. 12 small launches = 35 us = 23% of the step.
- Marlin (pass B): grid 396 = 132 SMs x 3 blocks, 128 thr, 128 regs, 77.5 KB smem/block (smem
  limits to 3 blocks/SM, regs to 4). Theoretical occupancy 18.8% (12 warps/SM), achieved 16.6%.
  gate_up reads 190 MB DRAM (down: 95 MB) at 1.9 TB/s = 41% of peak; L2 hit 4%; issue slots 67%
  busy, ALU pipe 62%, FMA 25%, tensor (hmma) 4%. => bound by dequant ALU work per weight byte at
  low occupancy, not by DRAM bandwidth and not by tensor cores. Weight traffic is fixed per touched
  expert (16 MB gate_up + 8 MB down), independent of how many tokens hit it.
- Marlin u1 stall reasons (warps per issue-active cycle): wait 0.85, not_selected 0.71,
  math_pipe_throttle 0.54, barrier 0.21, long_scoreboard 0.07. => compute (math pipe) bound.

## marlin_experts u32 (256 tokens), pass A, step = 15 launches, 824 us (bench graph 807)
- Marlin gate_up 510.6 us (61.9%), Marlin down 265.2 us (32.2%); 13 small launches total 48 us (5.8%).
- Marlin (pass B): different instantiation (thread_m_blocks=4, block_size_m 64): grid 264 = 132 x 2,
  128 thr, 255 regs/thread (the cap; kernel spills: 257k local loads + 211k local stores vs 1.54M
  global load requests in gate_up), smem 116 KB/block. Occupancy limit 2 blocks/SM by BOTH regs and
  smem. Theoretical occupancy 12.5% (8 warps/SM), achieved 12.0%.
  gate_up reads 610 MB at 0.91 TB/s = 19% of DRAM peak; L2 hit 17%; issue slots 46%, ALU 36%,
  LSU 19%, FMA 15%. Stalls: wait 1.36, dispatch 0.40, short_scoreboard 0.38, math_throttle 0.34,
  not_selected 0.31, long_scoreboard 0.13. Warps active/eligible per SMSP 1.92/0.60.
  => neither memory-bound nor compute-saturated: occupancy-bound. 2 warps per SM sub-partition
  cannot fill the issue slots (54% idle) while each waits on its own dependency chain.
  Raising blocks/SM is on the Leave-alone list (changes k-split). Register spills are exact to fix.

## Routed components (pass A + B), 05:40
- moe_routed_experts u1: 14 launches, 188.7 us: Marlin 79.0 + 43.6 (65%), pre-proj GEMM
  nvjet splitK 20.7 + splitKreduce 2.7 + a 128-block copy 5.5 (15%), router GEMM+reduce+routing
  7.0+4.2+4.0 on side stream 142 (8%), layer_norm 5.5, align 4.7, post_norm 4.5, act_mul 3.2, add 2.1,
  fill 2.1.
- marlin_moe_routed u1: 147.2 us: Marlin 42.9 + 27.2 (48%; seed hits fewer local experts),
  pre-proj 20.3+2.7+4.9 (19%), router (fp32 xmma) 13.8+10.4+4.0 (19%), rest 18.
- u32 (both): 16 launches, 864-865 us: Marlin 508 + 265 (89.5%), pre-proj GEMM 34-36 (4%),
  router 2x(7+2.5) + add 2.2 + routing 4.4 = 26 (3%, side stream), rest 30.
- pre-proj GEMM (nvjet, 8192->4096 bf16): reads the whole 67 MB weight every call. u1: 3.1 TB/s =
  67% of DRAM peak, L2 hit 2%, stall long_scoreboard 11.3, issue slots 13% => DRAM-bandwidth bound,
  time independent of token count (20.7 us at 8 tok). u32: 71 MB, L2 hit 54% (re-reads), mem_thr 76%,
  33-36 us => memory bound. This is what K2 attacks (1/8 of the weight per rank).
- Marlin per-expert cost: weights+scales ~20 MB (gate_up) / ~10 MB (down) of DRAM per touched
  expert. u1 (m_blocks=1 kernel): 190 MB = 9.5 experts -> 8.3 us/expert, 4.8M warp-inst/expert.
  u32 (m_blocks=4 kernel, block_size_m 64): 610 MB = all 32 experts -> 16 us/expert, 7.1M
  warp-inst/expert, with only ~8 real rows per 64-row block.
  Cause: block-size heuristic (fp4_moe.py:417-419) divides ALL routes (tokens*topk) by the 32 LOCAL
  experts; under EP only 1/8 of routes are local, so blocks are ~8x oversized: u1->8, u4->16,
  u16->48, u32->64. On the Leave-alone list (changes active block count -> `iters` k-split in
  marlin_template.h:479 -> fp32 reduce order). Not proposed; recorded as the largest measured
  inefficiency (up to ~2x on Marlin at 32 users).
- Marlin fixed vs per-expert (two seeds at u1, pass A): gate_up 79.0 us @ 9.5 experts, 42.9 us @
  4.75 experts -> 7.6 us/expert + 6.8 us fixed. down 43.6 / 27.2 -> 3.45 us/expert + 10.8 us fixed.
  (DRAM read 190/95 MB and 95/47 MB confirm the expert counts.)

## Metadata components (once per decode STEP, not per layer), 05:45
- One launch: `_fused_decode_metadata_kernel`, grid (users, 1024) x 128 threads.
  pass A us: typical u1 3.4, u32 29.4; short u1 3.1, u32 21.8; long u1 4.2, u32 69.1.
  (bench graph, k9_raw: typical 8.5 / 10.1 / 20.9 / 35.2 at 1/4/16/32.)
- u32: 32768 CTAs = 15.5 waves/SM. Short contexts (<=4k of 131k columns live) still cost 21.8 us:
  that is CTA scheduling of mostly-empty blocks (2.6M warp-inst, DRAM 4.6 MB, issue slots 18%).
  typical u32: 45 MB read at 1.48 TB/s (35% of peak), stall long_scoreboard 40.7 => gather latency
  on random req_to_token slots (bench worst case). long u32 69 us.
  => K9 (bound the grid) can remove up to ~20 us/step at 32 users, nothing at 1 user. Tiny vs MoE.

## More components (pass A), 05:52
- attn_decode_metadata_reuse: one run() = 6 launches (3 long + 3 short); step.py reports period 3
  (short half). u32: long 70.7 + 9.5 + 10.4, short 21.8 + 5.1 + 9.3 = 127 us. u1: 4.2+2.6+2.3,
  2.4+2.5+2.1 = 16 us. Pass B for this component covers the short half only.
- verify_input_load: u1 13 kernel launches / 24.6 us, u32 28 launches / 45.7 us per run of six
  steps (bench graph 59 / 72 us: the rest is memcpy graph nodes ncu does not list). All launches are
  1-5 block copies at 1.8-2.1 us each = pure launch floor. Host-side in the server.
- marlin_experts_prefill u1 (512 tok): 15 launches, 850.5 us: Marlin 522.9 + 273.2 (93.6%).
  NOTE: 512 tokens costs the same as 256 tokens at decode u32 (510.6 + 265.2): both use 64-row
  blocks; decode u32 fills ~8 of 64 rows per block, 512 tok fills ~16. Confirms the padding cost.
- marlin_experts_prefill u32 (16384 tok): 15 launches, 7437 us: Marlin 4527 + 2371 (92.8%),
  act_and_mul 229 (grid 262144), count_and_sort 93, post_norm 88, layer_norm 79, align 28.
- Bench artifact: the `CUDAFunctorOnSelf_add<BFloat16>` launch (2-3 us, first in each expert step) is
  `weight + gain_center` in MuseSpark1xRMSNorm; the server precomputes it at load
  (muse_spark.py:1641, precompute_effective_weight), the bench components do not. Not a candidate.
- parse.py now normalises gpu__time_duration units (ncu switched to ms for the 16k-token report).
- Host cost of an eager launch (from ledger, eager - graph): marlin_experts u1 (331-152)/14 = 12.8
  us, u32 (977-807)/15 = 11.3 us per launch. Use ~12 us/launch for eager-tail items (K10, K11).

## Marlin scaling across loads (pass A, marlin_experts, gate_up kernel), 06:00
| users | block_size_m | template m_blocks | regs | grid | DRAM read | time | us/MB |
| 1  | 8  | 1 | 128 | 396 | 190 MB | 77.7  | 0.41 |
| 4  | 16 | 1 | 158 | 396 | 473 MB | 193.3 | 0.41 |
| 16 | 48 | 3 | 254 | 264 | 605 MB | 406.7 | 0.67 |
| 32 | 64 | 4 | 255 | 264 | 610 MB | 510.6 | 0.84 |
| 512 tok | 64 | 4 | 255 | 264 | 614 MB | 522.9 | 0.85 |
down kernel: 43.3 / 101.4 / 211.6 / 265.2 / 273.2 us (half the bytes, same us/MB).
=> the 1-m-block kernel streams weights at 0.41 us/MB; the 3/4-m-block kernels at 0.67/0.84 us/MB
for the same bytes, with ~4 (u16) / ~8 (u32) real rows per block. At m_blocks=1 cost, u32 Marlin would
be ~380 us instead of 776 us (-46% of the layer), u16 ~375 instead of 618. Leave-alone item.
- The kernel already knows block_num_valid_tokens (marlin_template.h:514-593) and skips A loads and C
  writes for padded rows, but runs dequant + mma for all thread_m_blocks.

## Status 06:00: all 18 pass-A and 18 pass-B runs done, plus pass A at u4/u16 for marlin_experts and
moe_routed_experts. No failed runs. Summary tables: `python3 bench/profiles/summary.py`.
Next: BACKLOG.md section + final report.
- 06:05 BACKLOG.md section '## Profile (2026-11-18, integration 105cd0f)' appended (+ one correction line for the u4 small-launch cell). Done.

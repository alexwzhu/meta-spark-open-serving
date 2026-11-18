# K15 worker notes (running log; successor: continue from the last entry)

Started 2026-11-18 ~08:50 UTC. Item: Marlin block-size rule under EP (muse_spark_fp4_moe.py).
Branch k15 (wt/k15) on integration 63c7862. Draft 16631d2 reviewed; simplified to divide by
self.global_num_experts unconditionally (== num_local_experts without EP, by __init__), WIP commit c78ce07.
Scratch: branch k15-nok1 (wt/k15-nok1) = k15 + git revert 2b96683, 169c652 (K1 removed).
User's probe: bench/notes/k15_probe.jsonl (copied from /tmp).

## Block sizes (top_k 8, 256 experts, 32 local): stock tokens<3.6*bs, k15 tokens<28.8*bs
stock: 1..28->8, 29..57->16, 58..115->32, 116..172->48, 173+->64
k15:   1..230->8, 231..460->16, 461..921->32, 922..1382->48, 1383+->64
coincide: <=28 tokens and >=1383 tokens.

## How to resume
- nohup bench/notes/k15_matrix.sh > bench/notes/k15_matrix.log 2>&1 &   (resumable, raw: k15_worker_raw.jsonl)
- then cold JIT (step 6), summary, final commit (squash to one commit on 63c7862), ledger append.

## Log
- 08:55 UTC matrix started (k15_matrix.sh). ~45 s per run incl. queue.
- 09:05 UTC added component marlin_experts_bigbatch (176/208/224/240 tokens = batch 22/26/28/30; stock block 64, k15 block 8/8/8/16;
  many experts span 2 blocks) + one-line COMPONENTS append. Driver: bench/notes/k15_bigbatch.sh (resumable; goldens from wt/stock).
  After reboot restart BOTH drivers: (setsid nohup bench/notes/k15_matrix.sh > bench/notes/k15_matrix.log 2>&1 &) and same for k15_bigbatch.sh.
- Other callers with the same rule (E = local experts under EP, all tokens reach the rank via StandardDispatcher id localisation):
  fused_marlin_moe.py:249, lora_moe_runner_marlin.py:90, marlin_lora_temp/moe_runner.py:329, lora/moe/base_gemm_provider/marlin_nvfp4.py:77.
  moe_runner/marlin.py has no rule of its own (calls fused_marlin_moe).
- 09:12 UTC FINDING: marlin_experts_bigbatch u1 (176 tokens, block 8 under k15, 2 experts with 9 rows) on wt/k15: sha_eager != sha_graph.
  Hypothesis: aligner (moe_align_block_size, AOT/JIT) places rows in a bucket by atomicAdd -> in-bucket order racy once numel > 1024
  (multi thread-block); matters only when an expert spans >1 Marlin block (rows of the same expert land in different blocks -> different k-split).
  Stock has that at >=2048 tokens (known irreproducible) and plausibly at 129..172 tokens (block 48); k15 has it at 129..230 (block 8), 231+.
- Added bytes-only components marlin_experts_bigbatch_canon / marlin_experts_prefill_canon (bench/components/_canonical_align.py wraps the
  tree's aligner and substitutes a canonical in-bucket order). Driver bench/notes/k15_canon.sh (resumable; restart after reboot like the others).
- Seeded routing, rows per local expert (CPU, bench/notes/k15_rows_cpu.py): the standard shapes never have an expert spanning >1 block under k15
  (128 tok: max 8 rows @ block 8; 256: max 14 @ 16; 512: max 24 @ 32; midbatch max 4..7 @ 8). Only bigbatch does (176: 2 experts >8, 208: 9, 224: 6; 240 @ block 16: 0).
  So multi-block experts in decode are exercised ONLY by marlin_experts_bigbatch u1/u4/u16.
- Binomial(T, 1/32) per expert: P(some local expert spans 2 blocks) under k15 = 0.5% @64 tok, 10% @96, 47% @128, 88% @160, ~100% @176..224, 5% @240, 10% @256, 0.3% @512;
  under stock = 0 at every decode shape (blocks 8x oversized), ~1 at >= 2048 tokens.
- First results (r1): marlin_experts graph us int -> k15: u1 147.5 -> 147.9, u4 313.5 -> 298.5, u16 619.2 -> 373.5, u32 751.1 -> 397.9. nok1: 152.1/312.0/402.5/421.8.
  k15 hash == stock at u1 AND u4 (u4: block 16 -> 8 but same thread config, grid and 25 active blocks). k15 == nok1 at all four.
  bigbatch u1/u4 (176/208 tok): k15 and nok1 both eager != graph (irreproducible), stock/integration reproducible.
- ~09:30 UTC (72 raw lines): CONFIRMED cause. bigbatch plain, 176/208/224 tok (block 8, experts spanning 2 blocks): every sample a different sha on k15 AND k15-nok1
  (eager != graph, run to run); 240 tok (block 16, no expert > 16 rows) reproducible and k15 == nok1. With canonical in-bucket order (bigbatch_canon)
  k15 and nok1 are each eager == graph and EQUAL to each other at 176/208/224. Stock/integration canon == their plain hash (rows in one block are independent).
  JIT twin of the aligner (kernels/jit/csrc/moe/moe_align_kernel.cu, count_and_sort_expert_tokens_kernel) places rows by atomicAdd over ceil(numel/256) blocks of 256 threads.
- Cold JIT script ready: bench/notes/k15_cold.sh (run after the matrices; log k15_cold.log). Shared-cache module for K1's .cuh: build-3bf2ef0e56bff0b0, 364 Marlin<> (cuobjdump -res-usage).
- ~09:50 UTC (122 raw lines): prefill_canon: stock IS reproducible at 2048/8192 tokens with canonical in-bucket order (eager == graph), and
  stock == integration == k15 == k15-nok1 at 512 (k15 block 32 vs stock 64: same thread config, grid, 32 active blocks), 2048, 8192. 16384 pending.
  marlin_moe_routed u16/u32 (router-made routing): k15 and nok1 eager != graph -> the standard 16/32-user loads DO hit multi-block experts with other routing samples.
  Added marlin_moe_routed_canon / moe_routed_experts_canon + driver bench/notes/k15_canon2.sh (resumable).
- 10:22 UTC (205 raw lines): round 1 of main matrix done; no errors. `python3 bench/notes/k15_summ.py` prints everything.
  k15 == k15-nok1 wherever reproducible (marlin_experts, midbatch, moe_routed_experts all loads; marlin_moe_routed u1/u4; prefill u1; bigbatch u32) and on every *_canon shape so far.
  Irreproducible on k15 AND nok1: bigbatch 176/208/224, marlin_moe_routed u16/u32, prefill u4/u16/u32 (the last also on stock).
  r1 graph us (stock / integration / nok1 / k15): marlin_experts 151.7/147.5/152.1/147.9, 321.3/313.5/312.0/298.5, 647.6/619.2/402.5/373.5, 808.5/751.1/421.8/397.9;
  prefill 834/764/557/529, 1255/1145/1263/1146, 3976/3652/3972/3688, 7732/7186/7683/7111.
- 10:51 UTC bigbatch/canon/canon2 drivers DONE; main matrix in rounds 2-3 (325 raw lines); cold JIT script started (k15_cold.log).
- 11:08 UTC cold JIT DONE (k15_cold.log): wt/k15 nvcc 433.3 s, wt/integration (63c7862) 437.4 s, both build-3bf2ef0e56bff0b0/deps-e4476df1dcc6a797
  (the same key as K1's module in the shared cache; integration run in k15's private dir = cache hit, 29.8 s wall, no second build dir). 364 Marlin<> instantiations.
  k15 changes nothing that is compiled, only which block-size variants are launched. Register table of the fresh module: bench/notes/k15_regs.txt
  (m8 127/128 -> 3 blocks/SM @128 thr; m16 157/158 -> 3; m32 211/210 -> 2; m48 244/254 -> 2; m64 255/255 -> 2, with stack spills only at m64). Private caches removed.
- All *_canon results in: k15 == k15-nok1 at every shape (3 runs each); stock reproducible at 2048/8192/16384 with canonical order and k15 == stock there and at 512.
- 11:20 UTC MATRIX_DONE (392 raw lines, 0 errors). Full tables: bench/notes/k15_summary.txt (python3 bench/notes/k15_summ.py).
- 11:25 UTC final commit e55ac58 on k15 (= 63c7862 + 1 commit, +3/-1, one file); differs from the benched tree c78ce07 only in the comment text.
  Sanity after the amend (tag "final"): marlin_experts u1 check pass, u16 sha 011ea38c16b5eb96 as before. k15-nok1 rebuilt on e55ac58 (c652425), same tree as benched.
- Remaining: ledger append, report. Nothing left to run.

## Result summary
- Gate 1: k15 passes the stock golden wherever thread config, grid and active block count coincide: all Marlin components at u1 (8 tok), marlin_experts /
  marlin_moe_routed / moe_routed_experts at u4 (32 tok, block 16 -> 8), prefill u1 (512 tok, block 64 -> 32), and every prefill_canon shape (512..16384).
  Fails (as intended) at midbatch 64..112, 128, 176..240, 256 tokens; finite everywhere. Non-Marlin components 28/28 pass.
- Determinism: eager == graph and one sha on k15 except where an expert has more rows than the block: bigbatch 176/208/224, marlin_moe_routed u16/u32
  (and prefill >= 2048 as on stock). Same on k15-nok1. Cause: aligner's atomic in-bucket order (see above); canonical order removes it on every tree.
- Gate 2 (K1): k15 == k15-nok1 at every reproducible shape and at every shape with canonical order (3 runs per tree). No K1 failure.
- 11:35 UTC ledger entry '### K15 - Marlin block-size rule under EP ...' appended. DONE; nothing left to run. Scratch worktree wt/k15-nok1 (branch k15-nok1, c652425) kept for the verifier.

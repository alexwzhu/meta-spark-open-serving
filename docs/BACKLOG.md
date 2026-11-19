# Backlog

Candidates for the serving-track patch, from a read of SGLang v0.5.23 (`297e54fd`).
Nothing here has been run or measured. Line numbers are from reading; re-check before editing.
Paths are relative to `sglang/python/sglang/`.

Status values: `open`, `in-progress`, `verified`, `merged`, `rejected` (see `LEDGER.md`).

## How this config runs

- Model: 62 layers, hidden 8192, 128 heads / 16 KV heads / head dim 64, 256 experts top-8,
  expert input width 4096, intermediate 4096, no shared experts, vocab 202048, sliding window 2048.
  Defaults in `srt/configs/muse_spark.py:9-45`; no JSON config in tree.
- TP 8 / EP 8: each rank holds 32 whole experts. No token dispatch. Every rank routes all
  tokens, computes its local experts, partial `[T, 4096]` bf16 outputs are all-reduced
  (`srt/models/muse_spark.py:719-725`).
- Expert path: `MuseSpark1xFp4Experts._forward_marlin`
  (`srt/layers/muse_spark/muse_spark_fp4_moe.py:380-561`) calls the Marlin kernel directly.
  The generic `srt/layers/moe/moe_runner/marlin.py` and `fused_marlin_moe.py` are NOT on this path.
  Layers 0 and 61 are bf16 experts (`muse_spark_bf16_moe.py`).
- Marlin kernel: JIT CUDA in tree, `kernels/jit/csrc/gemm/marlin_moe/`
  (`moe_wna16_marlin.cuh`, `marlin_template.h`); wrapper `kernels/ops/moe/moe_wna16_marlin.py`.
  JIT cache key includes sources, so editing a `.cuh` rebuilds.
- Target attention: FA3 from the prebuilt `sgl_kernel` wheel (not patchable). FP8 KV cache is
  read directly by the kernel, never dequantized. Q is cast to FP8 per layer.
- Draft attention: FA4 CuTe-DSL in tree (`kernels/ops/attention/flash_attn/cute/`), bf16 KV.
- Decode step: one draft forward (proposes 7 tokens), one target verify over T = batch x 8
  tokens (8, 32, 128, 256 at 1/4/16/32 users). Both are full CUDA graphs; 20 batch sizes
  captured each (1-8, then even sizes to 32).
- No GPU-to-CPU sync in the steady-state step.
- Scheduler: overlap on, FCFS, mixed chunk off, every prefill chunk stalls all running decodes.
- Prefill: breakable CUDA graph, attention runs eagerly at each break.

## Candidates

### Kernel-level (testable on the VM)

| # | Candidate | Where | Bit-exactness | Status |
|---|---|---|---|---|
| K1 | Use Marlin's sorted-prefix specialization on the EP path | `muse_spark_fp4_moe.py:414-482`, `kernels/ops/moe/moe_wna16_marlin.py:171-173` | Should be exact; check | merged |
| K2 | Slice the replicated 8192<->4096 projections per rank + all-gather | `srt/models/muse_spark.py:812-821, 726-738` | Unknown; check | open |
| K3 | Fuse FP8 KV write + Q cast into the QK-norm/RoPE kernel | `srt/models/muse_spark.py:377-394`, `kernels/ops/attention/muse_spark_qk_norm_rope_store.py` | Cast saturation differs; check | merged |
| K4 | Reuse the load-time Marlin workspace instead of a per-call `torch.zeros` | `muse_spark_fp4_moe.py:439`, `srt/layers/quantization/marlin_utils_fp4.py:497` | Exact | rejected |
| K5 | Apply the global->local expert map inside the routing kernel | `muse_spark_fp4_moe.py:404-407`, `kernels/ops/moe/muse_spark_routing.py:730` | Exact | merged |
| K6 | Do not request packed top-k ids on the Marlin path | `srt/models/muse_spark.py:837` | Exact | rejected |
| K7 | Move `pre_expert_norm` before the router join so it overlaps the router | `muse_spark_fp4_moe.py:539-540`, `srt/models/muse_spark.py:839` | Exact | merged |
| K8 | Skip the second input copy on verify (already filled by `prepare_for_verify`) | `srt/model_executor/runner/decode_cuda_graph_runner.py:1567, 1908-1928` | Exact | merged |
| K9 | Bound the metadata kernel grid by actual context, not max context | `kernels/ops/attention/metadata.py:505-592` | Exact (keep page-table width) | rejected |
| K10 | Graph-capture the eager per-step tail: draft-KV materialization | `srt/speculative/dflash_worker_v2.py:2976-2992` | Exact | open |
| K11 | Move the eager draft-embedding all-reduce into the draft graph | `srt/speculative/dflash_worker_v2.py:2572-2582` | Exact | open |
| K12 | Stop requesting the unused LSE output in the FA4 wrapper | `kernels/ops/attention/flash_attention_v4.py:403` | Draft only; check variant | open |

Notes:
- K1: under EP the wrapper forces `expert_ids_are_sorted and not is_ep`, so the kernel takes
  the generic path (`marlin_template.h:458-475, 606-619`) and each CTA rescans the inactive
  block prefix. The aligner already puts inactive rows first. Fix sketch: align over 32 local
  experts with `return_inactive_prefix_count=True`, pass `is_ep=False`. Risks: a different
  template instantiation can change `blocks_per_sm`; AOT and JIT aligners may order tokens
  differently inside a bucket spanning several blocks. Largest in prefill (16k chunk).
- K2: every rank runs both projections in full (~134 MB of weights per layer per rank). The
  slice + all-gather machinery exists (`srt/layers/communication/muse_spark_gemm_ag.py`) but
  is gated to SM 10.3 (`muse_spark.py:812-815`). Needs 8 GPUs to exercise the collective; on
  one GPU only the sliced GEMM's bit-equality vs the full GEMM can be tested.
- K3: saves about 4 launches and 3 temporaries per layer. The fused kernel exists and is gated
  to `TRTLLMHAAttnBackend` (`muse_spark.py:380`). It clamps to +-448 and saturates; torch's
  `.to(float8_e4m3fn)` does not. Needs per-layer SWA cache locations
  (see `srt/layers/attention/trtllm_mha_backend.py:605-627`). The fused store is noted as
  segfaulting under breakable prefill (`muse_spark.py:387`), so decode/verify only.
- K4: `moe_runner/marlin.py:157-158` says a per-call workspace was chosen to avoid lock
  aliasing in captured graphs. Safe only with one stream per layer at a time.
- K5: the expert capturer (`muse_spark.py:851-859`) expects global ids when enabled.

### Scheduler, flags and defaults (NOT testable on the VM; check runs only)

| # | Candidate | Where | Output risk | Status |
|---|---|---|---|---|
| S1 | Disable the admission throttle that auto-enables for DFlash | flag `--min-free-slots-delay 1`; logic `srt/managers/scheduler.py:4104-4115`, `min_free_slots_delayer.py:18-22` | Scheduling only | open |
| S2 | Keep decodes running during prefill | flag `--prefill-decode-interval N` (`fields/schedule.py:56-66`) | Scheduling only; TTFT cap 2x | open |
| S3 | Drop the redundant per-step NCCL broadcast of the target argmax | default of `SGLANG_SPEC_TP_SYNC` (`srt/environ.py:1580`); call at `dflash_worker_v2.py:2229` | Exact if ranks deterministic | open |
| S4 | Thin the per-iteration CPU collectives | flag `--scheduler-recv-interval K` (`fields/schedule.py:204`) | Scheduling only | open |
| S5 | Limit draft attention to a window | flag `--speculative-draft-window-size W` (`fields/spec.py:165`) | Draft only; may lower acceptance | open |

Notes:
- S1: with max running 32 the threshold is 4 free slots, so at 32 users a new turn waits for
  4 requests to finish. No effect at 1/4/16 users.
- S3: `deferred_argmax` already all-gathers (max, idx) to every rank
  (`srt/layers/logits_processor.py:1103-1119`). Env vars cannot be set from `flags`, so this
  is a change to the default in `environ.py`; read `.claude/skills/env-var-conventions` first.
- Check which flags `okc` accepts before spending a run; refused flags (422) do not use one.

## Leave alone

These change reduction order or verify batch shape and can flip greedy argmax at near-ties:

- `--speculative-num-draft-tokens` (keep 8).
- (Lifted 2026-11-18 by user decision, see K15: reduction-order changes are acceptable if not lower precision.) Marlin block size selection (`muse_spark_fp4_moe.py:410-412`) and anything that changes the
  block count or exec config; the k-split across CTAs sets the fp32 reduction order.
- FA3 page-table width, `max_seqlen_k`, `num_splits` (FA3 sizes splits from the table width).
- All-reduce algorithm choice (`SGLANG_*CUSTOM_ALL_REDUCE_V2*` size thresholds).
- `--enable-mixed-chunk` (decode rows would come from an extend forward, not verify).
- Masking CUDA-graph padding rows in the MoE (changes block counts).
- Switching to `fused_marlin_moe` (different atomic-add and reduce numerics).
- Merging the split router GEMMs (`muse_spark.py:243-244`).

## Not patchable

- FA3 kernels and `moe_align_block_size` (AOT path) live in the prebuilt `sgl_kernel` wheel.
- Anything under `srt/model_loader/`.

## Profile (2026-11-18, integration 105cd0f)

Nsight Compute 2025.3.1 on the VM's H200 (132 SMs), every bench component at 1 and 32 users
(plus 4 and 16 for the two expert components). Raw reports, CSV exports and the scripts are in
`bench/profiles/`; running notes in `bench/notes/profiler.md`; `python3 bench/profiles/summary.py`
reprints every kernel table. Times below are ncu kernel durations of one CUDA-graph replay with
`--cache-control none --clock-control none`; their sum matches the bench `graph` median within
3% (156 vs 152 us, 824 vs 807 us). Counters are from a second pass with ncu defaults (cold caches).

### Where one MoE layer goes (server path = `moe_routed_experts` / `marlin_moe_routed`)

| users | launches | layer time | Marlin gate_up + down | pre-proj GEMM | router (side stream) | launches under 10 us |
|---|---|---|---|---|---|---|
| 1 | 14 | 147-189 us | 70-123 us (48-65%) | 23-29 us (15-19%) | 15-28 us (8-19%) | 9-11 = 33-45 us (22-24%) |
| 4 | 17 | 335 us | 260 us (78%) | 21 us | 16 us | 12 = 43 us |
| 16 | 16 | 684 us | 601 us (88%) | 29 us | 26 us | 13 = 54 us |
| 32 | 16 | 864 us | 773 us (89.5%) | 34-36 us (4%) | 26 us (3%) | 13 = 56 us (7%) |

The 1-user range is two routing seeds touching 4.75 and 9.5 local experts. One launch in each
bench step (`weight + gain_center`, 2-3 us) does not exist in the server, which precomputes it.

### What limits the top kernels

- Marlin, 1 and 4 users (64-thread-k x 128-n tile, 1 m-block, grid 396 = 3 blocks/SM, limited by
  77 KB shared memory per block): math-pipe bound. Issue slots 67% busy, ALU 62%, FMA 25%, tensor
  cores 4%; stalls are wait / not-selected / math-throttle, not memory. DRAM 1.9 TB/s = 41% of
  peak, L2 hit 4%. Occupancy 18.8% theoretical, 16.6% achieved. Time is 7.6 us (gate_up) + 3.5 us
  (down) per touched expert plus 6.8 + 10.8 us fixed; each touched expert streams about 20 + 10 MB
  of weights and scales whatever the token count.
- Marlin, 16 and 32 users (3 / 4 m-blocks, 254 / 255 registers per thread with spills to local
  memory, 116 KB shared memory, grid 264 = 2 blocks/SM by both limits): occupancy bound. 8 warps
  per SM (12.5%), issue slots 46% busy, DRAM 0.9 TB/s = 19% of peak, L2 hit 17%; the dominant
  stall is fixed-latency wait, not memory. Same weight bytes cost 0.41 us/MB at 1 and 4 users,
  0.67 at 16, 0.84 at 32.
- Pre-expert projection GEMM (cuBLAS, 8192 -> 4096): DRAM-bandwidth bound. It reads the whole
  67 MB weight per call at 3.1 TB/s (67% of peak) at 8 tokens; 20.7 us at 1 user, 34-36 us at 32.
- Decode metadata kernel: once per step, 3-4 us at 1 user, 22 / 29 / 69 us at 32 users for
  short / typical / long contexts. Grid is (users, 1024) blocks = 15.5 waves per SM at 32 users;
  with short contexts 21.8 us is spent scheduling mostly empty blocks.

### Launch-bound vs data-dependent

A 1-block elementwise kernel costs 1.6-3.0 us, small custom kernels 4-7 us, at any load. At 1 user
the layer is about one third fixed per-launch cost (33-45 us of small launches plus 18 us of
Marlin fixed cost), the rest scales with experts touched (Marlin) or is a fixed 67 MB weight read
(projection). At 32 users the same small launches are 7% of the layer. An eager launch costs about
12 us of host time on top (bench eager minus graph, per launch).

### In proportion

- Verify step, MoE part: 60 Marlin layers x the layer time above = about 9-11 ms at 1 user,
  20 ms at 4, 41 ms at 16, 52 ms at 32. Layers 0 and 61 (bf16 experts) are not benched.
- Not visible on the VM, so no share can be given for them: FA3 attention and its qkv / o
  projections, QK-norm / RoPE / KV write, every all-reduce and all-gather, the 4096 -> 8192
  post-expert projection, the LM head, the draft model forward (FA4), the eager per-step tail,
  the scheduler and all host time. Routing is synthetic and uniform; real expert load is not.

### Open items by measured time at stake (per verify step, 62 layers)

1. K2 - up to 2.5 ms at 1 user, 3.7 ms at 32. Measured: the pre-projection GEMM is 23 us (1 user)
   to 35 us (32 users) per layer and DRAM bound, so reading 1/8 of the weight can remove up to
   7/8 of it; the post-projection is the same size but not benched (assumed equal). The two
   all-gathers per layer it adds cannot be measured here and may cancel the gain. Check run only.
2. K3 - about 0.4-0.75 ms at every load: 4 launches x 1.6-3.0 us launch floor x 62 layers. Not
   measured directly (no attention component). About 5% of the measured 1-user MoE time, 1% at 32.
3. K10 - host time only: about 12 us host + 2-3 us GPU per eager launch removed, once per step.
   Launch count of the tail is not measured (no component).
4. K11 - about 3 launches, so about 35 us host per step, plus a collective the VM cannot see.
5. K12 - one extra output write per draft attention call; nothing here can measure it. Smallest.

For scale, the in-progress items: K1 is 58 us/layer at 32 users (3.5 ms per step) and 3.7 us at
1 user by its worker's numbers, K7 is 5-7 us/layer (0.3-0.45 ms), K9 is at most about 20 us per
step at 32 users and nothing at 1 user.

### New candidates from the profile

- K13 - Skip dequant/mma work for padded m-blocks inside a Marlin block. At 16 / 32 users a
  48 / 64-row block holds about 4 / 8 real rows; the kernel already skips their loads and stores
  (`marlin_template.h:514-593, 983, 1488-1583`) but still runs every m-block. Expected: 10-25% of
  Marlin at 16 and 32 users (80-190 us/layer at 32), nothing at 1 and 4. Bit-exactness: rows are
  independent and the block count, grid and k-split stay as they are, so exact in arithmetic;
  the real risk is K1's: any codegen change can move `numRegs` and with it `blocks_per_sm`.
  Fixing the register spills of the 254 / 255-register variants belongs to the same attempt.
- K14 - At 8 tokens the projection path launches a 65536-element copy of the input (5 us) and a
  `splitKreduce` (2.7 us) around the 20.7 us GEMM. Find which `bf16_gemm_dispatch` route the
  server takes for (8, 4096, 8192) and whether the copy is avoidable with the same GEMM kernel.
  Expected: up to 5 us per projection per layer at 1 user (0.6 ms per step if both projections do
  it). Exact only if the GEMM kernel is unchanged; a different GEMM route changes reduction order.
- Not worth a worker alone: the remaining small launches (norm 5.5 us, align 4.5, post-norm 4.3,
  routing 4.0, act-mul 3, workspace fill 1.9) are each under 3% of the 1-user layer.
- Observation on a Leave-alone item, not a proposal: the block-size rule
  (`muse_spark_fp4_moe.py:417-419`) divides all routes by the 32 local experts although only 1/8
  of routes are local under EP, so blocks are about 8x oversized (8 / 16 / 48 / 64 rows at
  1 / 4 / 16 / 32 users) and 16 and 32 users run the slow 3 / 4 m-block kernels. At the 1-m-block
  rate the 32-user layer would be about 380 us of Marlin instead of 773 (24 ms per step), the
  16-user layer about 375 instead of 601. It changes the active block count and so the k-split
  (`marlin_template.h:479`); it stays on the Leave-alone list unless the user decides otherwise.

Correction to the layer table above: at 4 users the launches under 10 us are 14 = 54 us (16%),
not 12 = 43 us. That column counts every launch under 10 us, including the router's small ones.

## Added 2026-11-18

| # | Candidate | Where | Bit-exactness | Status |
|---|---|---|---|---|
| K15 | Size Marlin blocks by the routes that reach this EP rank (divide by global, not local, expert count) | `srt/layers/muse_spark/muse_spark_fp4_moe.py` block-size rule | NOT byte-exact where the block size changes (fp32 reduction order); gate is byte-equality at 1 user + error vs fp64 reference no larger than stock + K1 sorted path identical to generic | merged (in the 1.075x scored run) |
| K13 | Skip dequant/mma for padded m-blocks inside a Marlin block | `kernels/jit/csrc/gemm/marlin_moe/marlin_template.h` | Exact in arithmetic; register-count risk as K1 | parked (nothing left for it in decode under K15) |
| K14 | Remove the input copy on the 8-token projection path | `bf16_gemm_dispatch` path of the pre-expert projection | Exact if GEMM kernel unchanged | rejected (bench artifact; the server never runs the copy) |

## Added 2026-11-19 (round after K15; branches and patch files are on the VM, not synced)

| # | Candidate | Where | Bit-exactness | Status |
|---|---|---|---|---|
| K16 | Move Marlin blocks from 8 to 16 rows at 0.7 mean fill (changes selection only at 180-230 tokens) | `srt/layers/muse_spark/muse_spark_fp4_moe.py` block-size rule | K15 gate; bytes equal where the launch is unchanged | verified with conditions, not merged; no gain at 8/32/128/256 tokens |
| K17 | Stable in-bucket row order in the aligner, so K15 outputs are reproducible | new JIT kernel beside `kernels/jit/csrc/moe/moe_align_kernel.cu`, opt-in from the Muse Spark path | Equal to baseline where baseline is reproducible | verified with conditions, not merged; quadratic cost on hot experts in long prefill |
| K17b | K17 only for steps up to 256 tokens, stock aligner above | `muse_spark_fp4_moe.py` | As K17 | worker done; verifier result not synced |
| K18 | Choose the Marlin exec config by resident threads per SM (block-8 kernel 3 x 128 -> 2 x 256 threads) | `kernels/jit/csrc/gemm/marlin_moe/moe_wna16_marlin.cuh` | Changes bytes at every block-8 shape, including 1 and 4 users | partial, no patch; one timing round, gate unfinished |

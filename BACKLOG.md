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
| K1 | Use Marlin's sorted-prefix specialization on the EP path | `muse_spark_fp4_moe.py:414-482`, `kernels/ops/moe/moe_wna16_marlin.py:171-173` | Should be exact; check | in-progress |
| K2 | Slice the replicated 8192<->4096 projections per rank + all-gather | `srt/models/muse_spark.py:812-821, 726-738` | Unknown; check | open |
| K3 | Fuse FP8 KV write + Q cast into the QK-norm/RoPE kernel | `srt/models/muse_spark.py:377-394`, `kernels/ops/attention/muse_spark_qk_norm_rope_store.py` | Cast saturation differs; check | open |
| K4 | Reuse the load-time Marlin workspace instead of a per-call `torch.zeros` | `muse_spark_fp4_moe.py:439`, `srt/layers/quantization/marlin_utils_fp4.py:497` | Exact | rejected |
| K5 | Apply the global->local expert map inside the routing kernel | `muse_spark_fp4_moe.py:404-407`, `kernels/ops/moe/muse_spark_routing.py:730` | Exact | verified |
| K6 | Do not request packed top-k ids on the Marlin path | `srt/models/muse_spark.py:837` | Exact | rejected |
| K7 | Move `pre_expert_norm` before the router join so it overlaps the router | `muse_spark_fp4_moe.py:539-540`, `srt/models/muse_spark.py:839` | Exact | in-progress |
| K8 | Skip the second input copy on verify (already filled by `prepare_for_verify`) | `srt/model_executor/runner/decode_cuda_graph_runner.py:1567, 1908-1928` | Exact | in-progress |
| K9 | Bound the metadata kernel grid by actual context, not max context | `kernels/ops/attention/metadata.py:505-592` | Exact (keep page-table width) | in-progress |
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
- Marlin block size selection (`muse_spark_fp4_moe.py:410-412`) and anything that changes the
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

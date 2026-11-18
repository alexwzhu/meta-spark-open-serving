# K3 worker notes (branch k3, worktree wt/k3, base integration 105cd0f)

Append-only running notes so a successor can continue after a reboot.

## 2026-11-18 reading (no GPU yet)

- Server config: FA3 backend (`FlashAttentionBackend`, fa_impl_ver 3), kv_cache_dtype fp8_e4m3 (Muse Spark override),
  non-unified hybrid `SWAKVPool` (two `MHATokenToKVPool`, nhd layout, store_dtype uint8), page size 1.
- Target verify -> `AttentionBackend.forward` -> `forward_extend` (not forward_decode). Stock per layer after the
  fused QK-norm+RoPE Triton kernel (`FusedQKNorm`, kv_store=None):
  1. `set_kv_buffer` -> `cache_k.to(float8_e4m3fn)` (torch cast kernel)
  2. `cache_v.to(float8_e4m3fn)` (torch cast kernel; v is a strided slice of qkv)
  3. `store_cache` JIT kernel (skips slot 0 = `reserved_skip_index` default 0)
  4. `prepare_paged_mha_query`: `q.to(kv_cache_dtype)` (torch cast kernel)
  = the "4 launches" of the backlog.
- Fused kernel (`_qk_rms_norm_fwd_kernel`, HAS_KV_STORE/FP8_KV_STORE) is gated in
  `MuseSpark1xAttention._fused_kv_store` to `isinstance(backend, TRTLLMHAAttnBackend)`. It clamps to +-448 before the
  f32->fp8 store. It also skips slot 0 (same as store_cache).
- torch's cast (c10 `fp8e4m3fn_from_fp32_value`): RTNE; |x| >= 480 (incl. inf, NaN) -> 0x7F | sign; (464, 480) rounds
  up into 0x7F as well; 464 ties to even -> 448 (0x7E). So stock does NOT saturate: |x| > 464 becomes the NaN code.
  V is the raw projection (unbounded); Q/K after per-head RMS norm (64 dims) + RoPE are bounded by 8*sqrt(2) ~ 11.3
  for finite inputs, but NaN/inf inputs give NaN which the clamp (tl.minimum/maximum drop NaN) would turn into +-448.
  => existing clamp is not stock-exact; kernel needs a non-saturating mode for the FA path.
- `get_fused_kv_write_buffers` (base/hybrid/FA) is an existing generic hook, bf16 only on FA, consumed by mimo_v2
  (`try_bf16_rope_store` does not check cache dtype -> do not relax that hook's bf16 contract).
- FA casts Q to the kv dtype only when `kv_cache_dtype_str != "auto" and head_dim <= 256 and not mxfp8 and
  (not is_prefill or fa_impl_ver != 4)`; verify goes through forward_extend (is_prefill=True) so FA4 verify keeps bf16 Q.
- Per-rank shapes in the server are TP 8: 16 Q heads / 2 KV heads. Task statement asks for 128/16 (TP 1) in the bench.

## Plan
1. bench component `attn_qk_kv_store` (+ `_exhaustive` variant with all 65536 bf16 patterns in V): real
   `MuseSpark1xAttention.forward` -> `RadixAttention` -> `FlashAttentionBackend.forward_extend`, FA3 call stubbed
   to capture (q, k_cache, v_cache). Goldens from wt/stock.
2. Probe Triton's native f32->fp8e4nv cast vs torch on all 65536 patterns (stderr diagnostics from the exhaustive build).
3. Patch: non-saturating FP8 mode in the kernel + FA backend hook + muse_spark gate.

## 2026-11-18 FP8 conversion finding (measured, `fp8_probe` line from attn_qk_kv_store_exhaustive on wt/stock; raw in k3_probe.log)

Stack: torch 2.14.1+cu130, triton 3.8.0, H200. All 65536 bf16 bit patterns.
- torch CUDA `bf16.to(float8_e4m3fn)` SATURATES here (the backlog note and my reading of the old c10 header were wrong):
  448, 463, 464, 465, 480, 1e3, 3e38, +inf -> 0x7E (126 = +448); -465, -inf -> 0xFE. Finite |x|>448 only ever gives 0x7E/0xFE.
  NaN (any payload, either sign) -> 0x7F on CUDA. (torch CPU gives 0xFF for negative NaN: 127 CPU-vs-CUDA mismatches,
  all NaN. Irrelevant: stock casts on the GPU.)
- Triton plain f32->fp8e4nv store: 0 mismatches vs torch CUDA over all 65536.
- Triton with the fused kernel's clamp (tl.minimum(tl.maximum(x,-448),448)): 254 mismatches, all NaN patterns (both
  signs) -> 0xFE (-448) instead of 0x7F. Zero mismatches on every finite value and on +-inf.
=> the ONLY difference between the fused kernel's conversion and stock's is NaN: the clamp swallows NaN.
   `FusedQKNorm.forward_native` (the op's reference) uses torch.clamp, which keeps NaN, so the Triton kernel also
   deviates from its own reference there.

## Decision
- Kernel: make the clamp NaN-preserving (`propagate_nan=tl.PropagateNan.ALL`). No flag: this brings the Triton path in
  line with forward_native. Side effect to report: TRTLLM fused path now stores NaN as 0x7F instead of -448 (NaN inputs only).
- FA backend: new hook `get_fused_fp8_kv_write_buffers` (base returns None, hybrid delegates, FA implements; shares
  the bf16 hook's buffer checks via `_fused_kv_write_buffers`; `_casts_query_to_kv_dtype` factored out of
  `prepare_paged_mha_query`). The bf16 hook keeps its contract (mimo_v2 uses it).
- muse_spark `_fused_kv_store`: TRTLLM branch unchanged in effect; other backends ask the new hook.
- WIP commit dd39b77 on k3.

## Bench components
- `attn_qk_kv_store` (2 layers per call: full + SWA; time/2 = per layer) and `attn_qk_kv_store_exhaustive` (64 tokens,
  V = all 65536 bf16 patterns). Goldens saved from wt/stock only (k3_raw.jsonl).
- runner: bench/notes/k3_run.sh <component> <tree> <users> [args] -> appends to bench/notes/k3_raw.jsonl

## 2026-11-18 first bit checks (raw: k3_raw.jsonl)
- probe third variant (clamp with propagate_nan=ALL): 0 mismatches vs torch CUDA over all 65536 patterns.
- wt/k3 @ dd39b77: `--check` pass eager+graph at 1/4/16/32 on attn_qk_kv_store and attn_qk_kv_store_exhaustive (8/8).
- Negative test (uncommitted, reverted): wt/k3 with the ORIGINAL clamp (NaN -> -448) fails the check on both components
  at u1 (rc=1, eager and graph). So the fused path really runs on k3 and the goldens catch the NaN-only difference.
- Next: k3_checks.sh wt/stock wt/integration, then k3_rounds.sh 1 3 (interleaved integration/k3, --check --json).
- squashed to one commit 0f337d5 on k3 (code unchanged from dd39b77)

## 2026-11-18 final results (k3 @ 0f337d5, tree identical to dd39b77; baseline integration 105cd0f)
`python3 bench/notes/k3_summ.py` reprints this from k3_raw.jsonl.
- Bit checks: stock passes its own goldens 8/8 (both components, 4 loads); integration 4/4 per load on attn_qk_kv_store
  (1 no-time + 3 timed) and 1/1 per load on exhaustive; k3 4/4 per load on attn_qk_kv_store and 1/1 per load on exhaustive.
  Only failures in the raw file are the 2 deliberate negative tests.
- attn_qk_kv_store, 3 interleaved rounds, median of run medians, us per call (2 layers), integration -> k3:
  graph u1 20.20 -> 10.02 (+101.6%, 5.09 us/layer), u4 21.51 -> 11.11 (+93.6%, 5.20), u16 26.18 -> 15.81 (+65.6%, 5.18),
  u32 33.39 -> 22.08 (+51.2%, 5.66). graph range of run medians <= 1.24% (integration), <= 1.80% (k3).
  eager u1 314.43 -> 231.25 (+36.0%, 41.6 us/layer), u4 333.33 -> 230.08 (+44.9%, 51.6), u16 320.76 -> 234.45 (+36.8%, 43.2),
  u32 322.76 -> 227.58 (+41.8%, 47.6). eager range up to 9.8%.
- 62 layers: ~0.32-0.35 ms of GPU kernel time per verify step (below the profiler's 0.4-0.75 ms estimate).
- Remaining: ledger entry, final report.

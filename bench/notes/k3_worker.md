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

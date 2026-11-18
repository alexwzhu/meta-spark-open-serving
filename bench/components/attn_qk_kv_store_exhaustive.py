"""`attn_qk_kv_store` with every bf16 bit pattern in V, and a spread of Q/K magnitudes.

Same code path and outputs as `attn_qk_kv_store` (see its docstring), at a fixed 64
tokens whatever `--users` says: the V slice of the QKV projection is 64 x 1024 = 65536
elements and holds each of the 65536 bf16 bit patterns exactly once (a different seeded
order per layer), so the golden pins stock's bf16 -> float8_e4m3fn byte for every
possible input: rounding, the 448 / 464 / 480 boundaries, inf, every NaN payload and
sign, +-0 and subnormals. No token is a padding row here, so every pattern is written.

V reaches the cache unnormalised, so that covers V completely. Q and K are converted
after the per-head RMS norm and RoPE, where a finite head is bounded by 8 * sqrt(2); their
head rows here are one dominant element plus elements 2^-u smaller (u uniform over
0..18), which spreads the normed values over the whole FP8 range down to its underflow,
plus the inf / NaN / zero / overflow rows of `attn_qk_kv_store`.

On build it also prints one `fp8_probe` JSON line to stderr: torch's CUDA cast against
torch's CPU cast and against Triton's own f32 -> fp8e4nv store (plain, clamped to +-448
dropping NaN, and clamped keeping NaN) over all 65536 patterns. That line is diagnostic only;
the byte check is the golden.
"""

import json
import sys

import torch

from components import attn_qk_kv_store as base

NUM_TOKENS = 64
BATCH_SIZE = 8
SEED = 3304


def _all_bf16_patterns() -> torch.Tensor:
    bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
    return bits.view(torch.bfloat16)


def _make_qkv(generator: torch.Generator) -> torch.Tensor:
    qkv = base.make_qkv(NUM_TOKENS, generator).view(NUM_TOKENS, -1, base.HEAD_DIM)
    qk_heads = base.Q_HEADS + base.KV_HEADS
    # Tokens 8..63: Q/K heads with one dominant element and a geometric spread below it.
    shape = (NUM_TOKENS - 8, qk_heads, base.HEAD_DIM)
    spread = torch.rand(shape, generator=generator) * 18.0
    sign = torch.randint(0, 2, shape, generator=generator) * 2.0 - 1.0
    mantissa = 1.0 + torch.rand(shape, generator=generator)
    rows = sign * mantissa * torch.pow(2.0, -spread)
    dominant = torch.randint(0, base.HEAD_DIM, shape[:2], generator=generator)
    rows.scatter_(2, dominant[..., None], 1.0)
    head_scale = torch.pow(2.0, torch.rand(shape[:2] + (1,), generator=generator) * 80.0 - 20.0)
    qkv[8:, :qk_heads] = (rows * head_scale).to(torch.bfloat16)

    patterns = _all_bf16_patterns()[torch.randperm(65536, generator=generator)]
    v_start = qk_heads
    qkv[:, v_start : v_start + base.KV_HEADS] = patterns.view(
        NUM_TOKENS, base.KV_HEADS, base.HEAD_DIM
    )
    return qkv.reshape(NUM_TOKENS, -1).contiguous()


def _probe() -> None:
    import triton
    import triton.language as tl

    @triton.jit
    def _cast_kernel(SRC, DST, n, CLAMP: tl.constexpr, BLOCK: tl.constexpr):
        offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offsets < n
        x = tl.load(SRC + offsets, mask=mask, other=0.0).to(tl.float32)
        if CLAMP == 1:
            x = tl.minimum(tl.maximum(x, -448.0), 448.0)
        if CLAMP == 2:
            x = tl.maximum(x, -448.0, propagate_nan=tl.PropagateNan.ALL)
            x = tl.minimum(x, 448.0, propagate_nan=tl.PropagateNan.ALL)
        tl.store(DST + offsets, x, mask=mask)

    patterns = _all_bf16_patterns()
    cpu = patterns.to(torch.float8_e4m3fn).view(torch.uint8)
    source = patterns.cuda()
    gpu = source.to(torch.float8_e4m3fn).view(torch.uint8).cpu()
    finite = torch.isfinite(patterns.float())
    magnitude = patterns.float().abs()
    nan = torch.isnan(patterns.float())
    negative = patterns.view(torch.int16) < 0
    samples = [448.0, 463.0, 464.0, 465.0, 480.0, 1e3, 3e38, float("inf"), -465.0, -float("inf")]
    report = {
        "torch_cuda_vs_cpu_mismatches": int((gpu != cpu).sum()),
        "torch_cuda_vs_cpu_mismatches_nan": int(((gpu != cpu) & nan).sum()),
        "torch_cuda_bytes": {
            str(value): int(torch.tensor([value], dtype=torch.bfloat16).cuda().to(torch.float8_e4m3fn).view(torch.uint8)[0])
            for value in samples
        },
        "torch_cuda_nan_bytes_positive": sorted(set(gpu[nan & ~negative].tolist())),
        "torch_cuda_nan_bytes_negative": sorted(set(gpu[nan & negative].tolist())),
        "torch_cpu_nan_bytes_negative": sorted(set(cpu[nan & negative].tolist())),
        "torch_cuda_max_finite_byte_abs_gt_448": sorted(set(gpu[finite & (magnitude > 448)].tolist())),
    }
    variants = (("triton_plain", 0), ("triton_clamped", 1), ("triton_clamped_nan_kept", 2))
    for name, clamp in variants:
        out = torch.zeros(65536, dtype=torch.float8_e4m3fn, device="cuda")
        _cast_kernel[(65536 // 1024,)](source, out, 65536, CLAMP=clamp, BLOCK=1024)
        got = out.view(torch.uint8).cpu()
        bad = got != gpu
        report[name] = {
            "mismatches": int(bad.sum()),
            "finite_abs_le_448": int((bad & finite & (magnitude <= 448)).sum()),
            "finite_448_to_464": int((bad & finite & (magnitude > 448) & (magnitude <= 464)).sum()),
            "finite_gt_464": int((bad & finite & (magnitude > 464)).sum()),
            "inf": int((bad & torch.isinf(patterns.float())).sum()),
            "nan": int((bad & torch.isnan(patterns.float())).sum()),
            "examples": [
                [f"{int(patterns.view(torch.int16)[i]) & 0xFFFF:#06x}", int(gpu[i]), int(got[i])]
                for i in bad.nonzero().flatten()[:: max(1, int(bad.sum()) // 12)][:12].tolist()
            ],
        }
    print("fp8_probe: " + json.dumps(report), file=sys.stderr)


def build(users: int) -> dict:
    _probe()
    generator = torch.Generator().manual_seed(SEED)
    qkv = [_make_qkv(generator), _make_qkv(generator)]
    state = base.build_case(NUM_TOKENS, BATCH_SIZE, qkv, generator)
    # Every token writes: no padding row in this case.
    forward_batch = state["forward_batch"]
    forward_batch.out_cache_loc[-1] = base.FULL_POOL_TOKENS
    from sglang.srt.model_executor.forward_context import get_attn_backend

    get_attn_backend().forward_metadata.swa_out_cache_loc[-1] = base.SWA_POOL_TOKENS
    return state


def run(state: dict):
    return base.run(state)

"""Numeric comparison helpers for bench.py: `--compare` statistics and bf16 rounding in fp64.

Imported lazily (only by `--compare` and the `*_fp64` reference components), so the
default, `--check` and timing paths of bench.py never load it.

Definitions (also in bench/README.md):

- ulp distance (bf16, fp16, fp32, fp64): the element's bit pattern is mapped to a signed
  integer `line = +magnitude_bits` for sign 0 and `-magnitude_bits` for sign 1, where
  magnitude_bits is the pattern without its sign bit. Adjacent representable values are
  1 apart on that line, +0 and -0 are both 0 (distance 0, although their bytes differ),
  and the distance across zero is the sum of both magnitudes. Distance = |line_a - line_b|.
  Only pairs where both values are finite enter the ulp / abs / rel statistics; NaN and
  inf are counted separately.
- relative difference: |a - b| / |b| with b the golden (stock) value, over finite pairs
  with b != 0. Pairs with b == 0 are counted in `rel_skipped_zero` and left out.
"""

import re

import torch

_HEADER = re.compile(rb"torch\.(\w+):\(([0-9, ]*)\);")
_INT_VIEW = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def as_tensors(outputs) -> list:
    tensors = outputs if isinstance(outputs, (tuple, list)) else (outputs,)
    return [tensor.detach().contiguous().cpu() for tensor in tensors]


def parse_golden(blob: bytes) -> list:
    """Invert bench.py `_output_bytes`: a list of CPU tensors."""
    tensors = []
    offset = 0
    while offset < len(blob):
        match = _HEADER.match(blob, offset)
        if match is None:
            raise ValueError(f"bad golden header at byte {offset}")
        dtype = getattr(torch, match.group(1).decode())
        shape = tuple(int(part) for part in match.group(2).decode().split(",") if part.strip())
        numel = 1
        for dim in shape:
            numel *= dim
        start = match.end()
        end = start + numel * dtype.itemsize
        if end > len(blob):
            raise ValueError("golden truncated")
        if numel:
            raw = torch.frombuffer(bytearray(blob[start:end]), dtype=torch.uint8)
            tensors.append(raw.view(dtype).reshape(shape))
        else:
            tensors.append(torch.empty(shape, dtype=dtype))
        offset = end
    return tensors


def float_line(tensor: torch.Tensor) -> torch.Tensor:
    """Monotonic integer line of a float tensor's bit patterns (int64)."""
    int_dtype = _INT_VIEW[tensor.dtype]
    bits = tensor.contiguous().view(int_dtype).to(torch.int64)
    width = tensor.dtype.itemsize * 8
    if width < 64:
        bits = bits & ((1 << width) - 1)
        magnitude = bits & ((1 << (width - 1)) - 1)
        negative = (bits >> (width - 1)) != 0
    else:
        magnitude = bits & 0x7FFFFFFFFFFFFFFF
        negative = bits < 0
    return torch.where(negative, -magnitude, magnitude)


def _sig(value: float) -> float:
    return float(f"{value:.4g}")


def compare_tensor(out: torch.Tensor, gold: torch.Tensor) -> dict:
    stats = {"dtype": str(out.dtype), "shape": list(out.shape)}
    stats["match_dtype"] = out.dtype == gold.dtype
    stats["match_shape"] = tuple(out.shape) == tuple(gold.shape)
    if not (stats["match_dtype"] and stats["match_shape"]):
        stats["golden_dtype"] = str(gold.dtype)
        stats["golden_shape"] = list(gold.shape)
        return stats
    count = out.numel()
    stats["n"] = count
    if count == 0:
        stats["n_diff"] = 0
        return stats
    out = out.reshape(-1)
    gold = gold.reshape(-1)
    raw_differs = (
        out.contiguous().view(torch.uint8).view(count, -1)
        != gold.contiguous().view(torch.uint8).view(count, -1)
    ).any(dim=1)
    stats["n_diff"] = int(raw_differs.sum())
    stats["frac_diff"] = _sig(stats["n_diff"] / count)
    if out.dtype == torch.bool or out.dtype.is_complex:
        return stats
    if not out.dtype.is_floating_point:
        delta = (out.to(torch.float64) - gold.to(torch.float64)).abs()
        stats["n_finite"] = count
        stats["max_abs"] = _sig(float(delta.max()))
        stats["mean_abs"] = _sig(float(delta.mean()))
        return stats

    out_finite = torch.isfinite(out)
    gold_finite = torch.isfinite(gold)
    both = out_finite & gold_finite
    stats["nonfinite_out"] = int((~out_finite).sum())
    stats["nonfinite_golden"] = int((~gold_finite).sum())
    stats["nonfinite_where_golden_finite"] = int((~out_finite & gold_finite).sum())
    stats["n_finite"] = int(both.sum())
    if stats["n_finite"] == 0:
        return stats
    out64 = out[both].to(torch.float64)
    gold64 = gold[both].to(torch.float64)
    delta = (out64 - gold64).abs()
    stats["max_abs"] = _sig(float(delta.max()))
    stats["mean_abs"] = _sig(float(delta.mean()))
    nonzero = gold64 != 0
    stats["rel_skipped_zero"] = int((~nonzero).sum())
    if bool(nonzero.any()):
        rel = delta[nonzero] / gold64[nonzero].abs()
        stats["max_rel"] = _sig(float(rel.max()))
        stats["mean_rel"] = _sig(float(rel.mean()))
    gold_rms = float(gold64.pow(2).mean().sqrt())
    if gold_rms > 0:
        stats["max_abs_over_golden_rms"] = _sig(float(delta.max()) / gold_rms)
    if out.dtype in _INT_VIEW:
        signed = float_line(out)[both] - float_line(gold)[both]
        ulps = signed.abs()
        stats["max_ulp"] = int(ulps.max())
        stats["mean_ulp"] = _sig(float(ulps.double().mean()))
        stats["mean_signed_ulp"] = _sig(float(signed.double().mean()))
        differing = ulps > 0
        if bool(differing.any()):
            stats["mean_ulp_of_diff"] = _sig(float(ulps[differing].double().mean()))
        stats["n_ulp_1"] = int((ulps == 1).sum())
        stats["n_ulp_2"] = int((ulps == 2).sum())
        stats["n_ulp_gt2"] = int((ulps > 2).sum())
    return stats


def _aggregate(per_tensor: list) -> dict:
    if len(per_tensor) == 1:
        return dict(per_tensor[0])
    total = {"tensors": per_tensor}
    total["match_dtype"] = all(item["match_dtype"] for item in per_tensor)
    total["match_shape"] = all(item["match_shape"] for item in per_tensor)
    measured = [item for item in per_tensor if "n" in item]
    total["n"] = sum(item["n"] for item in measured)
    total["n_diff"] = sum(item.get("n_diff", 0) for item in measured)
    if total["n"]:
        total["frac_diff"] = _sig(total["n_diff"] / total["n"])
    for key in ("nonfinite_out", "nonfinite_golden", "nonfinite_where_golden_finite", "n_finite"):
        if any(key in item for item in measured):
            total[key] = sum(item.get(key, 0) for item in measured)
    for key in ("max_abs", "max_rel", "max_ulp", "max_abs_over_golden_rms"):
        values = [item[key] for item in measured if key in item]
        if values:
            total[key] = max(values)
    for key in ("mean_abs", "mean_ulp"):
        pairs = [(item[key], item["n_finite"]) for item in measured if key in item]
        weight = sum(n for _, n in pairs)
        if weight:
            total[key] = _sig(sum(value * n for value, n in pairs) / weight)
    return total


def compare_outputs(outputs, golden_blob: bytes) -> dict:
    """Statistics of `outputs` (tensor or tuple) against a golden file's tensors."""
    out_tensors = as_tensors(outputs)
    gold_tensors = parse_golden(golden_blob)
    if len(out_tensors) != len(gold_tensors):
        return {
            "match_dtype": False,
            "match_shape": False,
            "n_tensors": len(out_tensors),
            "golden_n_tensors": len(gold_tensors),
        }
    return _aggregate([compare_tensor(o, g) for o, g in zip(out_tensors, gold_tensors)])


def compare_ok(stats: dict) -> bool:
    """False on shape/dtype mismatch or a non-finite value where the golden is finite."""
    return bool(
        stats.get("match_dtype")
        and stats.get("match_shape")
        and stats.get("nonfinite_where_golden_finite", 0) == 0
    )


# ---- bf16 arithmetic carried in float64 (used by the fp64 reference components) ----

BF16_MIN_QUANTUM_EXP = -133  # spacing of bf16 subnormals


def bf16_ulp(value: torch.Tensor) -> torch.Tensor:
    """Spacing of bf16 in the binade of |value| (float64 in, float64 out)."""
    _, exponent = torch.frexp(value.abs())
    quantum_exp = (exponent - 8).clamp_min(BF16_MIN_QUANTUM_EXP)
    return torch.ldexp(torch.ones_like(value), quantum_exp)


def rn_bf16(value: torch.Tensor) -> torch.Tensor:
    """Round float64 to the nearest bf16 value (ties to even), result held in float64.

    Done on the float64 directly: a float64 -> float32 -> bf16 cast would round twice.
    """
    quantum = bf16_ulp(value)
    rounded = torch.round(value / quantum) * quantum
    # A value rounding up to the next binade is still representable; nothing to fix.
    return rounded


def f64_to_bf16(value: torch.Tensor) -> torch.Tensor:
    """Exact cast of float64 values that are already bf16-representable."""
    return rn_bf16(value).to(torch.float32).to(torch.bfloat16)

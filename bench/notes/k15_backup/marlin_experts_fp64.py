"""float64 reference for `marlin_experts`: how far is a tree's output from the exact result?

`build` / `run` are `marlin_experts` unchanged (same seeded inputs, weights and routes), so
this component times and hashes like it. bench.py calls `reference_report` and prints its
result under `"reference"`. No goldens: use `--no-time --json`.

What the Marlin NVFP4 path computes for one route (token t, slot j, local expert e), read
from `kernels/jit/csrc/gemm/marlin/dequant.h`, `marlin_moe/marlin_template.h` and
`srt/layers/quantization/marlin_utils_fp4.py`:

    W_e[n, k] = fp4(nibble) * s_e4m3[n, k // 16]      exact in bf16 (<= 6 significant bits)
    acc[n]    = sum_k x[k] * W_e[n, k]                fp32 tensor-core accumulate + fp32 reduce
    out[n]    = rn_bf16( rn_bf16(acc * 2^-119) * (rn_bf16(global_scale_e) * 2^119) )

The weights here are dequantized from the *checkpoint-layout* tensors (regenerated from the
component's seed: packed bytes with the even column in the low nibble, e4m3 block scales,
fp32 global scale), not from the tree's repacked Marlin tensors, so the reference does not
depend on the tree's repack. The float64 GEMM is checked against a second summation order.

Three references, all float64:

- per-stage ("iso"): each stage of the tree is compared with the exact result computed from
  the tree's OWN bf16 input to that stage (captured by wrapping the tree's GEMM entry
  point). `gemm1` / `gemm2` isolate the accumulation error of each Marlin launch, which is
  the only thing a block-size change can alter. For the GEMMs two targets are reported:
  `exact` (acc * g, no rounding) and `kernel_model` (the two bf16 roundings above with an
  exact acc): `frac_equal_kernel_model` near 1 is the proof that the dequantization and the
  rounding model are right.
- `pipeline` (the fair end-to-end reference, "same dtype pipeline, exact accumulation"):
  x0 = the tree's pre-norm output (bf16; identical across trees, hash reported)
  -> GEMM1 kernel_model (bf16) -> rn_bf16(silu(gate) * up) -> GEMM2 kernel_model (bf16)
  -> post-norm and weighted sum in float64, NOT rounded. Intermediates the real path stores
  as bf16 are rounded to bf16; everything inside a stage is exact.
- `fp64` (fully float64): raw hidden -> rms-norm -> GEMM1 -> silu-mul -> GEMM2 -> post-norm
  and weighted sum with no intermediate rounding at all (parameters keep their stored
  values: bf16 norm weights, bf16-rounded global scales).

Error unit: `ulp` = bf16 spacing in the binade of the reference value (2^(floor(log2|ref|)-7),
at least 2^-133). `*_ulp_err` are real-valued |tree - ref| / ulp; `frac_correctly_rounded`
is the fraction of elements whose bf16 value equals rn_bf16(ref); `*_ulp_dist_rn` is the
integer bit-pattern distance (see precision.py) to rn_bf16(ref). Statistics cover only
rows the path writes (routes that land on this rank; tokens with at least one such route).
"""

import hashlib

import torch

import precision
from components import marlin_experts

FP4_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
GROUP = 16
# Kernel carries fp4 as bf16 bits (fp4 * 2^-126) and block scales as s * 2^7.
ACC_SHIFT = -119


def build(users: int) -> dict:
    return marlin_experts.build(users)


def run(state: dict) -> torch.Tensor:
    return marlin_experts.run(state)


def _sig(value) -> float:
    return float(f"{float(value):.4g}")


def _sha(tensor: torch.Tensor) -> str:
    data = tensor.detach().contiguous().cpu()
    return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()[:16]


class _RawWeights:
    """Checkpoint-layout weights regenerated from the component's seed, dequantized to fp64."""

    def __init__(self, tree_experts, device):
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
        from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

        raw = MuseSpark1xFp4Experts(
            num_experts=marlin_experts.NUM_EXPERTS,
            num_local_experts=marlin_experts.NUM_LOCAL_EXPERTS,
            local_expert_offset=marlin_experts.LOCAL_EXPERT_OFFSET,
            hidden_size=marlin_experts.EXPERT_HIDDEN,
            intermediate_size=marlin_experts.INTERMEDIATE,
            top_k=marlin_experts.TOP_K,
            quant_config=ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16),
            params_dtype=torch.bfloat16,
        )
        generator = torch.Generator().manual_seed(marlin_experts.SEED)
        marlin_experts._fill_synthetic_weights(raw, generator)
        table = torch.tensor(
            FP4_MAGNITUDES + tuple(-v for v in FP4_MAGNITUDES), dtype=torch.float64, device=device
        )
        self.weights = {}
        self.global_scale = {}
        for key, name in (("gemm1", "gate_up_proj"), ("gemm2", "down_proj")):
            packed = getattr(raw, name).data.to(device)  # [E, N, K/2] uint8
            scale = getattr(raw, name + "_weight_scale").data.to(torch.float32).to(device)
            per_expert = []
            for expert in range(packed.shape[0]):
                byte = packed[expert].to(torch.int64)
                codes = torch.stack((byte & 0xF, byte >> 4), dim=-1).reshape(byte.shape[0], -1)
                weight = table[codes]
                weight *= scale[expert].to(torch.float64).repeat_interleave(GROUP, dim=1)
                per_expert.append(weight)
            self.weights[key] = per_expert
            scale_2 = getattr(raw, name + "_weight_scale_2").data
            if scale_2.dim() == 2:
                scale_2 = scale_2[:, 0]  # Marlin keeps the gate column for gate and up
            # prepare_moe_nvfp4_layer_for_marlin casts the global scale to the bf16 param dtype
            self.global_scale[key] = scale_2.to(torch.bfloat16).to(torch.float64).to(device)
        del raw
        self.order_check_max_rel = 0.0

    def gemm(self, key: str, inputs: torch.Tensor, row_expert: torch.Tensor):
        """inputs [R, K] float64, row_expert [R] (-1 = not on this rank).

        Returns (exact [R, N] = acc * g, kernel_model [R, N] = the two bf16 roundings).
        """
        rows = inputs.shape[0]
        size_n = self.weights[key][0].shape[0]
        acc = torch.zeros((rows, size_n), dtype=torch.float64, device=inputs.device)
        scale = torch.zeros((rows, 1), dtype=torch.float64, device=inputs.device)
        for expert in torch.unique(row_expert).tolist():
            if expert < 0:
                continue
            index = (row_expert == expert).nonzero().flatten()
            weight = self.weights[key][expert]
            part = inputs[index] @ weight.T
            other = inputs[index].flip(1) @ weight.flip(1).T
            denom = part.abs().clamp_min(1e-300)
            self.order_check_max_rel = max(
                self.order_check_max_rel, float(((part - other).abs() / denom).max())
            )
            acc[index] = part
            scale[index] = self.global_scale[key][expert]
        exact = acc * scale
        stored = precision.rn_bf16(torch.ldexp(acc, torch.tensor(ACC_SHIFT, device=acc.device)))
        model = precision.rn_bf16(
            stored * torch.ldexp(scale, torch.tensor(-ACC_SHIFT, device=acc.device))
        )
        return exact, model


def _silu_mul(gate_up: torch.Tensor) -> torch.Tensor:
    half = gate_up.shape[-1] // 2
    gate, up = gate_up[..., :half], gate_up[..., half:]
    return gate * torch.sigmoid(gate) * up


def _finalize(expert_out, scores, live, weight, eps, weight_first):
    """Post-expert norm and weighted sum in float64. expert_out [T, topk, H], live [T, topk]."""
    x = torch.where(live.unsqueeze(-1), expert_out, torch.zeros_like(expert_out))
    if weight_first:
        y = x * weight
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps)
    else:
        y = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
    y = y * scores.to(torch.float64).unsqueeze(-1)
    return torch.where(live.unsqueeze(-1), y, torch.zeros_like(y)).sum(dim=1)


def _error_stats(tree: torch.Tensor, ref: torch.Tensor, model: torch.Tensor = None) -> dict:
    """tree: bf16 values of the tree; ref: float64 reference, same shape."""
    tree64 = tree.to(torch.float64)
    err = tree64 - ref
    ulp = precision.bf16_ulp(ref)
    ulp_err = err / ulp
    rounded = precision.rn_bf16(ref)
    dist = (
        precision.float_line(tree.to(torch.bfloat16))
        - precision.float_line(precision.f64_to_bf16(rounded))
    ).abs()
    stats = {
        "n": tree.numel(),
        "max_abs_err": _sig(err.abs().max()),
        "mean_abs_err": _sig(err.abs().mean()),
        "rms_err": _sig(err.pow(2).mean().sqrt()),
        "rms_err_over_rms_ref": _sig(err.pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()),
        "max_ulp_err": _sig(ulp_err.abs().max()),
        "mean_ulp_err": _sig(ulp_err.abs().mean()),
        "rms_ulp_err": _sig(ulp_err.pow(2).mean().sqrt()),
        "mean_signed_ulp_err": _sig(ulp_err.mean()),
        "frac_ulp_err_gt_0.5": _sig((ulp_err.abs() > 0.5).double().mean()),
        "frac_ulp_err_gt_1": _sig((ulp_err.abs() > 1.0).double().mean()),
        "frac_correctly_rounded": _sig((tree64 == rounded).double().mean()),
        "max_ulp_dist_rn": int(dist.max()),
        "mean_ulp_dist_rn": _sig(dist.double().mean()),
    }
    if model is not None:
        stats["frac_equal_kernel_model"] = _sig((tree64 == model).double().mean())
        stats["n_not_kernel_model"] = int((tree64 != model).sum())
        model_dist = (
            precision.float_line(tree.to(torch.bfloat16))
            - precision.float_line(precision.f64_to_bf16(model))
        ).abs()
        stats["max_ulp_dist_kernel_model"] = int(model_dist.max())
    return stats


def _capture(state: dict, as_graph: bool) -> dict:
    """Run the tree once with its Marlin GEMM entry point wrapped; keep inputs and outputs."""
    from sglang.kernels.ops.moe import moe_wna16_marlin as marlin_ops

    original = marlin_ops.moe_wna16_marlin_gemm
    calls = []

    def recording_gemm(*args, **kwargs):
        out = original(*args, **kwargs)
        calls.append(
            {"a": args[0].clone(), "out": out.clone(), "block": kwargs.get("moe_block_size")}
        )
        return out

    marlin_ops.moe_wna16_marlin_gemm = recording_gemm
    try:
        if as_graph:
            graph = torch.cuda.CUDAGraph()
            calls.clear()
            with torch.cuda.graph(graph):
                final = marlin_experts.run(state)
            graph.replay()
        else:
            final = marlin_experts.run(state)
        torch.cuda.synchronize()
    finally:
        marlin_ops.moe_wna16_marlin_gemm = original
    assert len(calls) == 2, f"expected 2 Marlin launches, saw {len(calls)}"
    return {"gemm1": calls[0], "gemm2": calls[1], "final": final.clone()}


class _Reference:
    """References and per-stage analysis for one set of inputs and routes."""

    def __init__(self, state: dict, raw: _RawWeights):
        experts = state["experts"]
        device = state["hidden"].device
        topk = marlin_experts.TOP_K
        f64 = torch.float64
        self.state = state
        self.raw = raw
        local_ids = experts._expert_map[state["ids"].long()].to(torch.int64)  # -1 off-rank
        self.live = local_ids >= 0
        self.flat_expert = local_ids.reshape(-1)
        self.live_rows = self.live.reshape(-1).nonzero().flatten()
        self.live_tokens = self.live.any(dim=1).nonzero().flatten()
        self.tokens = int(local_ids.shape[0])
        row_token = torch.arange(self.tokens, device=device).repeat_interleave(topk)

        self.first = _capture(state, as_graph=False)  # also sets the post-norm weight
        self.norm_weight = experts._post_expert_norm_weight.to(f64)
        self.eps = experts._post_expert_norm_eps
        self.weight_first = experts._post_expert_norm_weight_first
        self.x0 = self.first["gemm1"]["a"]  # the tree's pre-norm output, bf16

        # pipeline reference: bf16 between stages, exact inside each stage
        self.g1_exact, self.g1_model = raw.gemm(
            "gemm1", self.x0.to(f64)[row_token], self.flat_expert
        )
        act_pipeline = precision.rn_bf16(_silu_mul(self.g1_model))
        _, g2_model_pipeline = raw.gemm("gemm2", act_pipeline, self.flat_expert)
        self.ref_pipeline = self.finalize(g2_model_pipeline)

        # fully float64 reference: no intermediate rounding
        pre_norm = state["pre_norm"]
        hidden64 = state["hidden"].to(f64)
        x0_exact = hidden64 * torch.rsqrt(hidden64.pow(2).mean(-1, keepdim=True) + pre_norm.eps)
        self.x0_exact = x0_exact * pre_norm._get_effective_weight().to(f64)
        g1_full, _ = raw.gemm("gemm1", self.x0_exact[row_token], self.flat_expert)
        g2_full, _ = raw.gemm("gemm2", _silu_mul(g1_full), self.flat_expert)
        self.ref_full = self.finalize(g2_full)
        self.iso_cache = {}

    def finalize(self, expert_out_flat):
        hidden = expert_out_flat.shape[-1]
        return _finalize(
            expert_out_flat.view(-1, marlin_experts.TOP_K, hidden),
            self.state["scores"],
            self.live,
            self.norm_weight,
            self.eps,
            self.weight_first,
        )

    def routes_per_local_expert(self) -> list:
        return torch.bincount(
            self.flat_expert[self.live_rows], minlength=marlin_experts.NUM_LOCAL_EXPERTS
        ).tolist()

    def analyse(self, captured: dict, tree_final: torch.Tensor) -> dict:
        f64 = torch.float64
        rows, tokens = self.live_rows, self.live_tokens
        out = {}
        out["wrapped_run_equals_bench_output"] = bool(torch.equal(captured["final"], tree_final))
        gemm1_out = captured["gemm1"]["out"].view(-1, self.g1_exact.shape[-1])
        gemm2_in = captured["gemm2"]["a"]
        gemm2_out = captured["gemm2"]["out"].view(-1, self.norm_weight.shape[-1])
        if not torch.equal(captured["gemm1"]["a"], self.x0):
            raise RuntimeError("pre-norm output differs between runs")
        out["gemm1"] = _error_stats(gemm1_out[rows], self.g1_exact[rows], self.g1_model[rows])
        key = (_sha(gemm1_out[rows]), _sha(gemm2_in[rows]), _sha(gemm2_out[rows]))
        if key not in self.iso_cache:
            act_iso = _silu_mul(gemm1_out.to(f64))
            g2_exact, g2_model = self.raw.gemm("gemm2", gemm2_in.to(f64), self.flat_expert)
            self.iso_cache[key] = (act_iso, g2_exact, g2_model, self.finalize(gemm2_out.to(f64)))
        act_iso, g2_exact, g2_model, final_iso = self.iso_cache[key]
        out["silu_mul"] = _error_stats(gemm2_in[rows], act_iso[rows])
        out["gemm2"] = _error_stats(gemm2_out[rows], g2_exact[rows], g2_model[rows])
        out["finalize"] = _error_stats(tree_final[tokens], final_iso[tokens])
        out["final_vs_pipeline"] = _error_stats(tree_final[tokens], self.ref_pipeline[tokens])
        out["final_vs_fp64"] = _error_stats(tree_final[tokens], self.ref_full[tokens])
        out["sha_gemm1_out"], out["sha_gemm2_in"], out["sha_gemm2_out"] = key
        out["sha_final"] = _sha(tree_final)
        return out

    def block_sweep(self) -> dict:
        """The same tree forced to each Marlin block size (eager)."""
        from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as moe_module

        candidates = moe_module._MARLIN_BLOCK_SIZE_M_CANDIDATES
        counts = torch.tensor(self.routes_per_local_expert())
        sweep = {}
        for block in candidates:
            moe_module._MARLIN_BLOCK_SIZE_M_CANDIDATES = (block,)
            try:
                captured = _capture(self.state, as_graph=False)
            finally:
                moe_module._MARLIN_BLOCK_SIZE_M_CANDIDATES = candidates
            if captured["gemm1"]["block"] != block:
                raise RuntimeError("block size override did not take effect")
            out = self.analyse(captured, captured["final"])
            out["active_blocks"] = int(((counts + block - 1) // block).sum())
            # Run-to-run reproducibility at this block size: 4 more eager forwards.
            moe_module._MARLIN_BLOCK_SIZE_M_CANDIDATES = (block,)
            try:
                repeats = {_sha(marlin_experts.run(self.state)) for _ in range(4)}
            finally:
                moe_module._MARLIN_BLOCK_SIZE_M_CANDIDATES = candidates
            out["distinct_outputs_in_5_runs"] = len(repeats | {out["sha_final"]})
            out["experts_spanning_blocks"] = int((counts > block).sum())
            sweep[str(block)] = out
        return sweep


RESAMPLES = 8
_COMPACT = {
    "gemm1": ("n", "n_not_kernel_model", "mean_ulp_err", "rms_ulp_err", "max_ulp_err", "rms_err"),
    "gemm2": ("n", "n_not_kernel_model", "mean_ulp_err", "rms_ulp_err", "max_ulp_err", "rms_err"),
    "final_vs_pipeline": (
        "n", "frac_correctly_rounded", "mean_ulp_err", "rms_err", "mean_abs_err", "max_abs_err",
    ),
    "final_vs_fp64": ("frac_correctly_rounded", "mean_ulp_err", "rms_err", "mean_abs_err"),
}


def _resampled_state(state: dict, seed: int) -> dict:
    """Same experts and norms, fresh seeded hidden states and routes (same token count)."""
    generator = torch.Generator().manual_seed(seed)
    num_tokens = state["hidden"].shape[0]
    hidden = torch.randn((num_tokens, marlin_experts.EXPERT_HIDDEN), generator=generator)
    scores, ids = marlin_experts._synthetic_routes(num_tokens, generator)
    device = state["hidden"].device
    resampled = dict(state)
    resampled["hidden"] = hidden.to(device=device, dtype=torch.bfloat16)
    resampled["scores"] = scores.to(device)
    resampled["ids"] = ids.to(device)
    return resampled


def reference_report(state: dict, eager_outputs, graph_outputs, block_sweep=False) -> dict:
    raw = _RawWeights(state["experts"], state["hidden"].device)
    ref = _Reference(state, raw)
    eager = ref.first
    graph = _capture(state, as_graph=True)
    report = {
        "tokens": ref.tokens,
        "live_routes": int(ref.live_rows.numel()),
        "live_tokens": int(ref.live_tokens.numel()),
        "moe_block_size": [eager["gemm1"]["block"], eager["gemm2"]["block"]],
        "routes_per_local_expert": ref.routes_per_local_expert(),
        "sha_x0_tree_prenorm": _sha(ref.x0),
        "sha_ref_pipeline": _sha(ref.ref_pipeline),
        "sha_ref_fp64": _sha(ref.ref_full),
        "prenorm_vs_fp64": _error_stats(ref.x0, ref.x0_exact),
        "eager": ref.analyse(eager, eager_outputs),
        "graph": ref.analyse(graph, graph_outputs),
    }
    if block_sweep:
        # Every block size is a valid summation order of the same kernel in the same tree.
        report["block_sweep"] = ref.block_sweep()
        # Independent inputs and routes (same weights): paired samples of the same sweep.
        resamples = []
        for index in range(RESAMPLES):
            sample = _Reference(_resampled_state(state, 10_000 + index), raw)
            entry = {
                "seed": 10_000 + index,
                "rule_block": sample.first["gemm1"]["block"],
                "max_routes_per_expert": max(sample.routes_per_local_expert()),
                "sweep": {},
            }
            for block, stats in sample.block_sweep().items():
                compact = {
                    stage: {key: stats[stage][key] for key in keys}
                    for stage, keys in _COMPACT.items()
                }
                compact["sha_final"] = stats["sha_final"]
                compact["active_blocks"] = stats["active_blocks"]
                compact["distinct_outputs_in_5_runs"] = stats["distinct_outputs_in_5_runs"]
                compact["experts_spanning_blocks"] = stats["experts_spanning_blocks"]
                entry["sweep"][block] = compact
            resamples.append(entry)
            del sample
        report["resamples"] = resamples
    report["fp64_gemm_order_check_max_rel"] = _sig(raw.order_check_max_rel)
    return report

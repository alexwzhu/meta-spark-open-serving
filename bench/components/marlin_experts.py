"""Routed NVFP4 experts on the Marlin path, one EP rank of one decoder layer.

Covers MuseSpark1xFp4Experts._forward_marlin: pre-expert norm, id remap, alignment,
gate/up GEMM, SiLU-mul, down GEMM, post-expert norm and weighted sum.
Shapes follow the served config: 256 experts, top-8, 32 local experts per rank,
expert width 4096, T = users * 8 tokens per verify step.
"""

import torch

NUM_EXPERTS = 256
NUM_LOCAL_EXPERTS = 32
LOCAL_EXPERT_OFFSET = 96  # EP rank 3 of 8
EXPERT_HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
TOKENS_PER_USER = 8
SEED = 1234


def _fill_synthetic_weights(experts, generator: torch.Generator) -> None:
    def uniform(shape, low, high):
        return torch.rand(shape, generator=generator) * (high - low) + low

    for name in ("gate_up_proj", "down_proj"):
        param = getattr(experts, name)
        packed = torch.randint(0, 256, param.shape, generator=generator, dtype=torch.int32)
        param.data.copy_(packed.to(torch.uint8))
    for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
        param = getattr(experts, name)
        param.data.copy_(uniform(param.shape, 0.5, 4.0).to(param.dtype))
    # Marlin carries one global scale per expert, so gate and up columns match.
    gate_up_global = uniform((NUM_LOCAL_EXPERTS, 1), 2e-3, 6e-3)
    experts.gate_up_proj_weight_scale_2.data.copy_(gate_up_global.expand(-1, 2))
    experts.down_proj_weight_scale_2.data.copy_(
        uniform((NUM_LOCAL_EXPERTS,), 2e-3, 6e-3)
    )
    experts.gate_up_proj_input_scale.data.fill_(1.0)
    experts.down_proj_input_scale.data.fill_(1.0)


def _synthetic_routes(num_tokens: int, generator: torch.Generator):
    # Top-8 distinct experts per token, uniform over 256; about 1/8 land on this rank.
    logits = torch.rand((num_tokens, NUM_EXPERTS), generator=generator)
    scores, ids = torch.topk(logits, TOP_K, dim=-1)
    return scores.to(torch.float32), ids.to(torch.int32)


def build(users: int) -> dict:
    from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_flags
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

    get_flags().moe.runner_backend = MoeRunnerBackend.MARLIN
    generator = torch.Generator().manual_seed(SEED)
    device = torch.device("cuda")

    experts = MuseSpark1xFp4Experts(
        num_experts=NUM_EXPERTS,
        num_local_experts=NUM_LOCAL_EXPERTS,
        local_expert_offset=LOCAL_EXPERT_OFFSET,
        hidden_size=EXPERT_HIDDEN,
        intermediate_size=INTERMEDIATE,
        top_k=TOP_K,
        quant_config=ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16
        ),
        params_dtype=torch.bfloat16,
    )
    _fill_synthetic_weights(experts, generator)
    experts.to(device)
    experts.quant_method.process_weights_after_loading(experts)

    pre_norm = MuseSpark1xRMSNorm(
        EXPERT_HIDDEN, eps=1e-6, has_weight=True, zero_centered_gamma=True, residual_id=2
    )
    post_norm = MuseSpark1xRMSNormWithInputScale(
        EXPERT_HIDDEN,
        eps=1e-8,
        has_weight=True,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
        residual_id=2,
    )
    for norm in (pre_norm, post_norm):
        for param in norm.parameters():
            param.data.copy_(
                (torch.rand(param.shape, generator=generator) * 0.2 - 0.1).to(param.dtype)
            )
        norm.to(device=device, dtype=torch.bfloat16)

    num_tokens = users * TOKENS_PER_USER
    hidden = torch.randn((num_tokens, EXPERT_HIDDEN), generator=generator)
    scores, ids = _synthetic_routes(num_tokens, generator)
    return {
        "experts": experts,
        "pre_norm": pre_norm,
        "post_norm": post_norm,
        "hidden": hidden.to(device=device, dtype=torch.bfloat16),
        "scores": scores.to(device),
        "ids": ids.to(device),
    }


def run(state: dict) -> torch.Tensor:
    return state["experts"]._forward_marlin(
        state["hidden"],
        state["scores"],
        state["ids"],
        state["post_norm"],
        state["pre_norm"],
    )

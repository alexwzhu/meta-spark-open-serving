"""Router plus routed NVFP4 experts on the Marlin path, one EP rank of one decoder layer.

Covers MuseSpark1xMoE._forward_experts as the server runs it: 8192->4096 pre-expert
projection, router GEMM, fused routing kernel (side stream), then everything
`marlin_experts` covers. Unlike `marlin_experts`, the expert ids here come out of the
tree's own routing kernel and reach the experts through the tree's own wiring, so changes
to the router->experts handoff (ids, packed ids, norm placement) are timed and checked.
Excludes the all-reduce and the 4096->8192 post-expert projection.

The module is assembled without MuseSpark1xMoE.__init__, which needs the server's
parallel context; only attributes read by _forward_experts are set.
"""

import torch
from torch import nn

from components.marlin_experts import (
    EXPERT_HIDDEN,
    INTERMEDIATE,
    LOCAL_EXPERT_OFFSET,
    NUM_EXPERTS,
    NUM_LOCAL_EXPERTS,
    TOKENS_PER_USER,
    TOP_K,
    _fill_synthetic_weights,
)

HIDDEN = 8192
SEED = 4321


def build(users: int) -> dict:
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_flags
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.models.muse_spark import MuseSpark1xMoE, MuseSpark1xRouter

    get_flags().moe.runner_backend = MoeRunnerBackend.MARLIN
    config = MuseSparkTextConfig()
    assert (config.hidden_size, config.moe_hidden_size) == (HIDDEN, EXPERT_HIDDEN)
    assert (config.num_local_experts, config.num_experts_per_tok) == (NUM_EXPERTS, TOP_K)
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
        EXPERT_HIDDEN, eps=config.rms_norm_eps, has_weight=True, zero_centered_gamma=True, residual_id=2
    )
    post_norm = MuseSpark1xRMSNormWithInputScale(
        EXPERT_HIDDEN,
        eps=config.post_norm_eps,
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

    gate = MuseSpark1xRouter(HIDDEN, NUM_EXPERTS, dtype=torch.float32)
    # Unit-variance logits before the output multiplier, small per-expert bias.
    gate.weight.data.copy_(torch.randn(gate.weight.shape, generator=generator) / HIDDEN**0.5)
    gate.e_score_correction_bias.copy_(
        torch.rand((NUM_EXPERTS,), generator=generator) * 0.02 - 0.01
    )
    gate.to(device)

    pre_expert_proj = nn.Linear(HIDDEN, EXPERT_HIDDEN, bias=False)
    pre_expert_proj.weight.requires_grad_(False)
    pre_expert_proj.weight.data.copy_(
        torch.randn(pre_expert_proj.weight.shape, generator=generator) / HIDDEN**0.5
    )
    pre_expert_proj.to(device=device, dtype=torch.bfloat16)

    moe = MuseSpark1xMoE.__new__(MuseSpark1xMoE)
    nn.Module.__init__(moe)
    moe.layer_idx = 1
    moe.tp_size = 1  # no communicator on one GPU: plain bf16 GEMM for the projection
    moe.num_experts = NUM_EXPERTS
    moe.num_local_experts = NUM_LOCAL_EXPERTS
    moe.local_expert_start = LOCAL_EXPERT_OFFSET
    moe.top_k = TOP_K
    moe.route_scale = config.routed_scaling_factor
    moe.route_eps = 1e-15
    moe.router_multiplier = config.output_multiplier
    moe.router_in_fp32 = True
    moe.hidden_size = HIDDEN
    moe.expert_hidden_size = EXPERT_HIDDEN
    moe.intermediate_size = INTERMEDIATE
    moe.nvfp4_checkpoint = True
    moe.use_megamoe = False
    moe.gate = gate
    moe.pre_expert_proj = pre_expert_proj
    moe.post_expert_proj = None
    moe.pre_expert_norm = pre_norm
    moe.experts = experts
    experts.post_expert_norm = post_norm
    experts.use_megamoe = False
    moe.sp_dispatcher = None
    moe.finalize_ar_workspace = None
    moe.unpool_gather_boundary = None
    moe.side_stream = None

    num_tokens = users * TOKENS_PER_USER
    hidden = torch.randn((num_tokens, HIDDEN), generator=generator)
    return {"moe": moe, "hidden": hidden.to(device=device, dtype=torch.bfloat16)}


def run(state: dict) -> torch.Tensor:
    return state["moe"]._forward_experts(state["hidden"])

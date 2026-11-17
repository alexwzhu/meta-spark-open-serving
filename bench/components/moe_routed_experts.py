"""Router plus routed NVFP4 experts on the Marlin path, one EP rank of one decoder layer.

Covers MuseSpark1xMoE._forward_experts: pre-expert projection (8192 -> 4096), the router
GEMM and fused routing kernel on the side stream, the stream join, and then everything
`marlin_experts` covers. Unlike `marlin_experts`, routing is computed by the tree under
test, not handed in, so changes to the router call site or the routing kernel are timed
and bit-checked here.

Topology: TP 1 with 32 of 256 experts local (EP rank 3 of 8). The single GPU has no TP
group, so the cross-rank all-reduce and post-expert projection (`_reduce_and_unpool`)
are not run.
"""

import torch

from components.marlin_experts import (
    LOCAL_EXPERT_OFFSET,
    NUM_LOCAL_EXPERTS,
    SEED,
    TOKENS_PER_USER,
    _fill_synthetic_weights,
)

EP_SIZE = 8


def build(users: int) -> dict:
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_flags
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
    from sglang.srt.models.muse_spark import MuseSpark1xMoE
    from sglang.srt.runtime_context import get_parallel

    get_flags().moe.runner_backend = MoeRunnerBackend.MARLIN
    get_parallel().override_permanently(
        tp_size=1,
        moe_tp_size=1,
        moe_ep_size=EP_SIZE,
        moe_ep_rank=LOCAL_EXPERT_OFFSET // NUM_LOCAL_EXPERTS,
        enable_megamoe_for_layernorm_sp=False,
    )
    # The server builds the model with bf16 as the default dtype and TF32 matmuls on.
    torch.set_float32_matmul_precision("high")
    generator = torch.Generator().manual_seed(SEED)
    device = torch.device("cuda")
    config = MuseSparkTextConfig()

    torch.set_default_dtype(torch.bfloat16)
    try:
        moe = MuseSpark1xMoE(
            config,
            layer_idx=1,
            nvfp4_checkpoint=True,
            prefix="",
            quant_config=ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True, group_size=16
            ),
        )
    finally:
        torch.set_default_dtype(torch.float32)
    assert moe.num_local_experts == NUM_LOCAL_EXPERTS
    assert moe.local_expert_start == LOCAL_EXPERT_OFFSET

    experts = moe.experts
    _fill_synthetic_weights(experts, generator)
    for norm in (moe.pre_expert_norm, experts.post_expert_norm):
        for param in norm.parameters():
            param.data.copy_(
                (torch.rand(param.shape, generator=generator) * 0.2 - 0.1).to(param.dtype)
            )
    for linear in (moe.pre_expert_proj, moe.post_expert_proj):
        linear.weight.data.copy_(
            (torch.randn(linear.weight.shape, generator=generator) * 0.02).to(
                linear.weight.dtype
            )
        )
    # Unit-variance router logits after the model's output multiplier, so the sigmoid
    # does not saturate and the top-8 is spread uniformly over the 256 experts.
    logit_scale = 1.0 / (config.output_multiplier * config.hidden_size**0.5)
    moe.gate.weight.data.copy_(
        torch.randn(moe.gate.weight.shape, generator=generator) * logit_scale
    )
    moe.gate.e_score_correction_bias.copy_(
        torch.rand(moe.gate.e_score_correction_bias.shape, generator=generator) * 0.02
    )
    moe.to(device)
    experts.quant_method.process_weights_after_loading(experts)

    num_tokens = users * TOKENS_PER_USER
    hidden = torch.randn((num_tokens, config.hidden_size), generator=generator)
    return {"moe": moe, "hidden": hidden.to(device=device, dtype=torch.bfloat16)}


def run(state: dict) -> torch.Tensor:
    return state["moe"]._forward_experts(state["hidden"])

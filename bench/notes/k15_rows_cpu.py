"""CPU only (no GPU): rows per local expert of the seeded routing each Marlin component uses."""
import sys

sys.path.insert(0, "/work/wt/k15/python")
sys.path.insert(0, "/work/bench")
import torch

from components import marlin_experts as me
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_flags
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm, MuseSpark1xRMSNormWithInputScale
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config

get_flags().moe.runner_backend = MoeRunnerBackend.MARLIN
for tokens in (8, 32, 64, 80, 96, 112, 128, 176, 208, 224, 240, 256, 512):
    g = torch.Generator().manual_seed(me.SEED)
    experts = MuseSpark1xFp4Experts(num_experts=me.NUM_EXPERTS, num_local_experts=me.NUM_LOCAL_EXPERTS, local_expert_offset=me.LOCAL_EXPERT_OFFSET, hidden_size=me.EXPERT_HIDDEN, intermediate_size=me.INTERMEDIATE, top_k=me.TOP_K, quant_config=ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=16), params_dtype=torch.bfloat16)
    me._fill_synthetic_weights(experts, g)
    pre = MuseSpark1xRMSNorm(me.EXPERT_HIDDEN, eps=1e-6, has_weight=True, zero_centered_gamma=True, residual_id=2)
    post = MuseSpark1xRMSNormWithInputScale(me.EXPERT_HIDDEN, eps=1e-8, has_weight=True, is_post_norm=True, zero_centered_gamma=True, post_norm_gain_center_type="one", residual_id=2)
    for norm in (pre, post):
        for p in norm.parameters():
            torch.rand(p.shape, generator=g)
    torch.randn((tokens, me.EXPERT_HIDDEN), generator=g)
    _, ids = me._synthetic_routes(tokens, g)
    local = ids.long() - me.LOCAL_EXPERT_OFFSET
    local = local[(local >= 0) & (local < me.NUM_LOCAL_EXPERTS)]
    rows = torch.bincount(local, minlength=me.NUM_LOCAL_EXPERTS)
    print(f"tokens={tokens} local_routes={int(rows.sum())} touched={int((rows > 0).sum())} max={int(rows.max())} over8={int((rows > 8).sum())} over16={int((rows > 16).sum())} over32={int((rows > 32).sum())} blocks8={int(((rows + 7) // 8).sum())} blocks16={int(((rows + 15) // 16).sum())} blocks32={int(((rows + 31) // 32).sum())}", flush=True)

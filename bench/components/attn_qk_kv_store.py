"""QK-norm + RoPE + FP8 KV-cache write + Q cast of one target-verify step, two decoder layers.

Covers `MuseSpark1xAttention.forward` from the QKV projection output to the attention
kernel call, as the server runs it on the FlashAttention (FA3) backend with the FP8
E4M3 KV cache: fused per-head RMS norm of Q and K with RoPE (`FusedQKNorm`), then
`RadixAttention.forward` -> `FlashAttentionBackend.forward_extend` (target verify is an
extend), which casts K and V to FP8, scatters them into the pool (`set_kv_buffer` on a
real hybrid `SWAKVPool`) and casts Q to FP8 for the kernel. One full-attention layer
(layer 0, writes at `out_cache_loc`) and one sliding-window layer (layer 1, writes at the
pre-translated `swa_out_cache_loc` in the separate SWA sub-pool) run per call, so the
per-layer time is the reported time / 2.

Excluded: the QKV GEMM, the FA3 attention kernel (prebuilt wheel, not patchable), the
output norm/gate and o_proj. `flash_attn_with_kvcache` is replaced by a stub that records
the tensors it is handed; the module's qkv_proj / o-norm-gate / o_proj are pass-through
stubs. Everything in between is the tree's own code.

Outputs, per layer: the Q handed to the attention kernel and the whole K and V pool
buffers the kernel reads (every slot, including the reserved padding slot 0 and all
untouched slots, which are prefilled with seeded bytes so a stray or missing write shows).
All as raw bytes (uint8 views).

The modules are assembled without `MuseSpark1xAttention.__init__` /
`FlashAttentionBackend.__init__`, which need a model runner and the server's parallel
context; only attributes read on this path are set.

Inputs (seeded CPU generator): mostly unit-scale projections with per-token/per-head
scales over 1e-3..1e3, plus special rows: values above the FP8 E4M3 range (448), the
rounding boundary 464 and the first out-of-range value 480, +-inf, NaN, +-0, bf16
subnormals, all-zero heads, heads with one dominant element. The last token is a
CUDA-graph padding row (cache slot 0, which neither tree may write).

`attn_qk_kv_store_exhaustive` reuses this module with 64 tokens whose V slice holds every
one of the 65536 bf16 bit patterns.

Limits: small pools (1024 / 768 slots), so cache writes are L2-hot; the server's pool is
tens of GB and VA-backed after capture. TP 1 head counts (128 Q / 16 KV); a TP 8 rank
holds 16 / 2. Plain decode (`forward_decode`) is not exercised.
"""

import math
from types import SimpleNamespace

import torch
from torch import nn

Q_HEADS = 128
KV_HEADS = 16
HEAD_DIM = 64
TOKENS_PER_USER = 8
CONTEXT_LEN = 131072
FULL_POOL_TOKENS = 1023  # + the reserved padding slot 0
SWA_POOL_TOKENS = 767
FULL_LAYER = 0
SWA_LAYER = 1
SEED = 3303


def _install_memory_config() -> None:
    """Publish the one config leaf this path reads (`get_memory().enable_unified_memory`)."""
    from sglang.srt import runtime_context

    context = runtime_context.get_context()
    if context.is_config_namespace_published("memory"):
        return
    bag = runtime_context._ConfigBag("memory")
    bag._set("enable_unified_memory", False)
    bags = dict(context._config_bags or {})
    bags["memory"] = bag
    context._config_bags = bags


class _Passthrough(nn.Module):
    """Stands in for qkv_proj / o_proj: returns its input the way a linear layer does."""

    def forward(self, hidden_states):
        return hidden_states, None


class _Capture:
    """Stub for `flash_attn_with_kvcache`: records what the attention kernel is handed."""

    def __init__(self, output: torch.Tensor):
        self.output = output
        self.calls = []

    def __call__(self, *, q, k_cache, v_cache, **kwargs):
        self.calls.append((q, k_cache, v_cache))
        return self.output


def _special_values() -> torch.Tensor:
    inf = float("inf")
    values = [448.0, 449.0, 463.0, 464.0, 465.0, 479.0, 480.0, 481.0, 1e3, 6e4, 3e38]
    values += [-value for value in values]
    values += [inf, -inf, float("nan"), -float("nan"), 0.0, -0.0]
    tiny = torch.tensor([0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x8080], dtype=torch.int32)
    tiny = tiny.to(torch.int16).view(torch.bfloat16)
    return torch.cat([torch.tensor(values, dtype=torch.bfloat16), tiny])


def make_qkv(num_tokens: int, generator: torch.Generator) -> torch.Tensor:
    """[T, (Q + K + V + gate) heads * 64] bf16, the QKV projection output with o-gate."""
    heads = Q_HEADS + 2 * KV_HEADS + Q_HEADS
    qkv = torch.randn((num_tokens, heads, HEAD_DIM), generator=generator)
    # Per-(token, head) scale, log-uniform over 1e-3..1e3.
    scale = torch.rand((num_tokens, heads, 1), generator=generator) * 6.0 - 3.0
    qkv = qkv * torch.pow(10.0, scale)
    qkv = qkv.to(torch.bfloat16)

    specials = _special_values()
    # V: sprinkle specials over about 2% of elements of every token.
    v_view = qkv[:, Q_HEADS + KV_HEADS : Q_HEADS + 2 * KV_HEADS]
    hit = torch.rand(v_view.shape, generator=generator) < 0.02
    pick = torch.randint(0, specials.numel(), v_view.shape, generator=generator)
    v_view[hit] = specials[pick][hit]

    # Q and K: special head rows on token 0 and, when present, token 3.
    for token in (0, 3):
        if token >= num_tokens:
            continue
        for base in (0, Q_HEADS):  # first Q heads, first K heads
            row = qkv[token, base : base + 8]
            row[0].zero_()  # all-zero head
            row[1].zero_()
            row[1, 5] = 3.0  # one dominant element: norm output 8
            row[2, 7] = float("inf")
            row[3, 11] = float("nan")
            row[4, 13] = -float("inf")
            row[4, 14] = float("inf")
            row[5, :6] = specials[-6:]  # subnormals among normal values
            row[6] = row[6] * 0.0 + 3e38  # squares overflow fp32
            row[7, ::2] = -0.0
    return qkv.reshape(num_tokens, heads * HEAD_DIM).contiguous()


def _make_attention(layer_idx: int, sliding_window: int, config):
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.layers.rotary_embedding import get_rope
    from sglang.srt.models.muse_spark import MuseSpark1xAttention

    attention = MuseSpark1xAttention.__new__(MuseSpark1xAttention)
    nn.Module.__init__(attention)
    attention.layer_idx = layer_idx
    attention.head_dim = HEAD_DIM
    attention.use_o_gate = True
    attention.use_o_norm = True
    attention.use_qk_norm = True
    attention.use_rope = True
    attention.num_heads = Q_HEADS
    attention.num_kv_heads = KV_HEADS
    attention.q_size = Q_HEADS * HEAD_DIM
    attention.kv_size = KV_HEADS * HEAD_DIM
    attention.scaling = HEAD_DIM**-0.5 * config.qk_scale_factor
    attention.norm_eps = config.rms_norm_eps
    attention.qkv_proj = _Passthrough()
    attention.o_proj = _Passthrough()
    attention._fused_o_norm_gate = lambda output, o_gate: output
    attention.rotary_emb = get_rope(
        HEAD_DIM,
        rotary_dim=HEAD_DIM,
        max_position=CONTEXT_LEN,
        base=config.layer_rope_theta[layer_idx],
        is_neox_style=False,
        dtype=torch.float32,
    )
    attention.attn = RadixAttention(
        Q_HEADS,
        HEAD_DIM,
        attention.scaling,
        num_kv_heads=KV_HEADS,
        layer_id=layer_idx,
        use_irope=True,
        sliding_window_size=sliding_window,
    )
    attention._fused_qk_norm = FusedQKNorm(
        head_dim=HEAD_DIM,
        num_q_heads=Q_HEADS,
        num_kv_heads=KV_HEADS,
        eps=config.rms_norm_eps,
    )
    return attention.to("cuda")


def _make_pool(generator: torch.Generator):
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    pool = SWAKVPool(
        size=FULL_POOL_TOKENS,
        size_swa=SWA_POOL_TOKENS,
        page_size=1,
        dtype=torch.float8_e4m3fn,
        head_num=KV_HEADS,
        head_dim=HEAD_DIM,
        swa_attention_layer_ids=[SWA_LAYER],
        full_attention_layer_ids=[FULL_LAYER],
        device="cuda",
    )
    for sub_pool in (pool.full_kv_pool, pool.swa_kv_pool):
        for buffers in (sub_pool.k_buffer, sub_pool.v_buffer):
            for buffer in buffers:
                assert buffer.dtype == torch.uint8
                stale = torch.randint(1, 256, buffer.shape, generator=generator)
                buffer.copy_(stale.to(torch.uint8))
    return pool


def _make_backend(pool, swa_out_cache_loc: torch.Tensor):
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
        FlashAttentionMetadata,
    )

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.device = torch.device("cuda")
    backend.token_to_kv_pool = pool
    backend.req_to_token_pool = None
    backend.kv_cache_dtype = torch.float8_e4m3fn
    backend.kv_cache_dtype_str = "fp8_e4m3"
    backend.kv_cache_is_mxfp8 = False
    backend.data_type = torch.bfloat16
    backend.page_size = 1
    backend.fa_impl_ver = 3
    backend.use_mla = False
    backend.fa_skip_kv_cache = False
    backend.use_sliding_window_kv_pool = True
    backend.kv_index_translator = SimpleNamespace(
        is_translating=False, reads_are_translated=False
    )
    backend._kv_shard_pool = None
    backend.local_attn_builder = None
    backend.topk = 0
    backend.num_splits = 0
    backend.full_cg_prefill_metadata = None
    backend.forward_metadata_spec_decode_expand = None

    metadata = FlashAttentionMetadata()
    metadata.swa_out_cache_loc = swa_out_cache_loc
    # Read tables go to the stubbed kernel only; their contents are never used.
    metadata.page_table = torch.zeros((1, 8), dtype=torch.int32, device="cuda")
    metadata.swa_page_table = torch.zeros((1, 8), dtype=torch.int32, device="cuda")
    backend.forward_metadata = metadata
    return backend


def build_case(num_tokens: int, batch_size: int, qkv: torch.Tensor, generator) -> dict:
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang.srt.layers.attention import flashattention_backend
    from sglang.srt.model_executor import forward_context
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    _install_memory_config()
    config = MuseSparkTextConfig()
    assert (config.num_attention_heads, config.num_key_value_heads, config.head_dim) == (
        Q_HEADS,
        KV_HEADS,
        HEAD_DIM,
    )
    device = torch.device("cuda")

    # Verify positions: 8 consecutive positions per request; the first request starts at 0.
    starts = torch.randint(0, CONTEXT_LEN - TOKENS_PER_USER, (math.ceil(num_tokens / 8),), generator=generator)
    starts[0] = 0
    positions = (starts[:, None] + torch.arange(TOKENS_PER_USER)[None, :]).reshape(-1)
    positions = positions[:num_tokens].contiguous()

    # Distinct live slots (never 0); the last token is a padding row and targets slot 0.
    # The top slot of each pool stays free for `attn_qk_kv_store_exhaustive`.
    out_cache_loc = torch.randperm(FULL_POOL_TOKENS - 1, generator=generator)[:num_tokens] + 1
    swa_out_cache_loc = torch.randperm(SWA_POOL_TOKENS - 1, generator=generator)[:num_tokens] + 1
    out_cache_loc[-1] = 0
    swa_out_cache_loc[-1] = 0

    pool = _make_pool(generator)
    backend = _make_backend(pool, swa_out_cache_loc.to(device))
    forward_context.set_forward_context(
        forward_context.ForwardContext(attn_backend=backend)
    )

    attn_output = torch.zeros(
        (num_tokens, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device
    )
    capture = _Capture(attn_output)
    flashattention_backend.flash_attn_with_kvcache = capture

    forward_batch = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=batch_size,
        input_ids=torch.zeros(num_tokens, dtype=torch.int64, device=device),
        req_pool_indices=torch.arange(1, batch_size + 1, device=device),
        seq_lens=torch.full((batch_size,), 4096, dtype=torch.int64, device=device),
        out_cache_loc=out_cache_loc.to(device),
        seq_lens_sum=4096 * batch_size,
    )
    layers = [
        _make_attention(FULL_LAYER, -1, config),
        _make_attention(SWA_LAYER, config.sliding_window - 1, config),
    ]
    return {
        "layers": layers,
        "qkv": [qkv[0].to(device), qkv[1].to(device)],
        "positions": positions.to(device),
        "forward_batch": forward_batch,
        "capture": capture,
        "pool": pool,
    }


def build(users: int) -> dict:
    generator = torch.Generator().manual_seed(SEED)
    num_tokens = users * TOKENS_PER_USER
    qkv = [make_qkv(num_tokens, generator), make_qkv(num_tokens, generator)]
    return build_case(num_tokens, users, qkv, generator)


def run(state: dict):
    capture = state["capture"]
    capture.calls.clear()
    for layer, qkv in zip(state["layers"], state["qkv"]):
        layer(state["positions"], qkv, state["forward_batch"])
    outputs = []
    for q, k_cache, v_cache in capture.calls:
        outputs += [q.view(torch.uint8), k_cache.view(torch.uint8), v_cache.view(torch.uint8)]
    assert len(outputs) == 6
    return tuple(outputs)

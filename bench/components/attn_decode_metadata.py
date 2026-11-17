"""Per-step attention metadata prep for target verify on the FlashAttention backend.

Covers FlashAttentionBackend._set_decode_page_metadata -> normal_decode_set_metadata
(kernels/ops/attention/metadata.py, `_fused_decode_metadata_kernel`): KV lengths, their
prefix sum, and the full and sliding-window page tables for one verify step. One row per
user (not per verify token), page size 1, table width = context length 131072, static
hybrid-SWA pool (token-slot mapping), seq_len_delta = 8 verify tokens.

The outputs are every tensor the op writes, in full: both page tables are returned at
their whole [users, 131072] width, including the columns past each row's live length.
Those are prefilled with a seeded non-zero pattern, so the byte check proves both the
live prefix and the untouched tail are identical to stock.

The backend is assembled without FlashAttentionBackend.__init__, which needs a model
runner; only attributes read by _set_decode_page_metadata are set.

Context lengths: one fixed ladder of 32 lengths per profile, geometrically spaced over the
profile's range with a seeded jitter; row 0 is the ladder's median and the rest follow in
a seeded order, so every load sees a spread around the same centre.

Limits: req_to_token holds random token slots (worst-case gather locality; a real pool is
mostly contiguous runs); the same inputs are replayed every call, so L2 is hot, whereas the
server runs this once per decode step between ~100 ms of other work.
"""

import math
from types import SimpleNamespace

import torch

CONTEXT_LEN = 131072
MAX_RUNNING = 32
PAGE_SIZE = 1
VERIFY_TOKENS = 8
KV_POOL_TOKENS = 1 << 23
SWA_POOL_TOKENS = 1 << 20
SEED = 9109

# (shortest, longest) committed context in tokens.
PROFILES = {
    "typical": (8000, 64000),
    "short": (1000, 4000),
    "long": (100000, 131000),
}


def context_lengths(profile: str, generator: torch.Generator) -> torch.Tensor:
    low, high = PROFILES[profile]
    steps = torch.arange(MAX_RUNNING, dtype=torch.float64) / (MAX_RUNNING - 1)
    ladder = torch.exp(math.log(low) + steps * (math.log(high) - math.log(low)))
    jitter = torch.randint(-37, 38, (MAX_RUNNING,), generator=generator)
    ladder = (ladder.round().to(torch.int64) + jitter).clamp(low, high)
    median = MAX_RUNNING // 2
    rest = torch.cat([torch.arange(median), torch.arange(median + 1, MAX_RUNNING)])
    rest = rest[torch.randperm(MAX_RUNNING - 1, generator=generator)]
    return ladder[torch.cat([torch.tensor([median]), rest])]


def build_profile(users: int, profile: str) -> dict:
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
        FlashAttentionMetadata,
    )

    generator = torch.Generator().manual_seed(SEED)
    device = torch.device("cuda")

    # Row 0 is the pool's reserved padding slot.
    req_to_token = torch.randint(
        0, KV_POOL_TOKENS, (MAX_RUNNING + 1, CONTEXT_LEN), generator=generator
    ).to(torch.int32)
    full_to_swa = torch.randint(
        0, SWA_POOL_TOKENS, (KV_POOL_TOKENS + PAGE_SIZE + 1,), generator=generator
    )
    full_to_swa[-1] = -1
    seq_lens = context_lengths(profile, generator)[:users]
    req_pool_indices = (torch.randperm(MAX_RUNNING, generator=generator) + 1)[:users]
    stale_tables = torch.randint(
        1, 1 << 30, (2, users, CONTEXT_LEN), generator=generator
    ).to(torch.int32)

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.kv_index_translator = SimpleNamespace(reads_are_translated=False)
    backend.req_to_token = req_to_token.to(device)
    backend.page_size = PAGE_SIZE
    backend.max_num_pages = CONTEXT_LEN // PAGE_SIZE
    backend.use_sliding_window_kv_pool = True
    backend.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=full_to_swa.to(device)
    )

    metadata = FlashAttentionMetadata()
    metadata.cache_seqlens_int32 = torch.zeros(users, dtype=torch.int32, device=device)
    metadata.cu_seqlens_k = torch.zeros(users + 1, dtype=torch.int32, device=device)
    metadata.page_table = stale_tables[0].to(device)
    metadata.swa_page_table = stale_tables[1].to(device)

    return {
        "backend": backend,
        "metadata": metadata,
        "req_pool_indices": req_pool_indices.to(device),
        "seq_lens": seq_lens.to(device),
    }


def build(users: int) -> dict:
    return build_profile(users, "typical")


def run(state: dict):
    metadata = state["metadata"]
    state["backend"]._set_decode_page_metadata(
        None,
        metadata,
        state["req_pool_indices"],
        state["seq_lens"],
        VERIFY_TOKENS,
    )
    return (
        metadata.cache_seqlens_int32,
        metadata.cu_seqlens_k,
        metadata.page_table,
        metadata.swa_page_table,
    )

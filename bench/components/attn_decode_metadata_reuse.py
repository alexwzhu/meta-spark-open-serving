"""Decode metadata written twice into the same buffers: long contexts, then short ones.

Same op as attn_decode_metadata (normal_decode_set_metadata, `_fused_decode_metadata_kernel`),
but each run() makes a long-context call followed by a short-context call into the SAME
persistent output buffers, which is what a decode graph's metadata sees when a slot is
handed from a long request to a short one. The golden therefore pins, per row, the short
live prefix, the entries the long call left behind past it, and the never-written seeded
pattern past the long length.

Three configurations of the op, each long-then-short, all in one captured graph:

- "backend": FlashAttentionBackend._set_decode_page_metadata as in attn_decode_metadata
  (page size 1, static SWA token-slot map, 128-column blocks, tail left alone).
- "paged": the op called directly with page size 16, full and SWA virtual-to-physical page
  maps (with unbound -1 pages), zero_tail=True, and max_seq_pages 8185 inside tables 8192
  wide: columns up to 8185 must be cleared to zero by every call, the last 7 never written.
- "plain": page size 1, no SWA table, no page map (the 256-column block variant), tail
  left alone, max_seq_pages 100003 (not a multiple of the block) in tables 100100 wide.

Timing is of all six launches together; use the single-call components for per-call time.
"""

from types import SimpleNamespace

import torch

from components.attn_decode_metadata import (
    CONTEXT_LEN,
    KV_POOL_TOKENS,
    MAX_RUNNING,
    SEED,
    SWA_POOL_TOKENS,
    VERIFY_TOKENS,
    context_lengths,
)

PAGED_PAGE_SIZE = 16
PAGED_TABLE_PAGES = CONTEXT_LEN // PAGED_PAGE_SIZE
PAGED_MAX_SEQ_PAGES = PAGED_TABLE_PAGES - 7
PLAIN_TABLE_PAGES = 100100
PLAIN_MAX_SEQ_PAGES = 100003


def _stale(shape, generator, device):
    return torch.randint(1, 1 << 30, shape, generator=generator).to(torch.int32).to(device)


def build(users: int) -> dict:
    from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
        FlashAttentionMetadata,
    )

    generator = torch.Generator().manual_seed(SEED + 1)
    device = torch.device("cuda")

    req_to_token = torch.randint(
        0, KV_POOL_TOKENS, (MAX_RUNNING + 1, CONTEXT_LEN), generator=generator
    ).to(torch.int32)
    full_to_swa = torch.randint(
        0, SWA_POOL_TOKENS, (KV_POOL_TOKENS + 2,), generator=generator
    )
    full_to_swa[-1] = -1
    kv_pages = KV_POOL_TOKENS // PAGED_PAGE_SIZE
    full_v2p = torch.randint(0, kv_pages, (kv_pages,), generator=generator).to(torch.int32)
    swa_v2p = torch.randint(0, kv_pages, (kv_pages,), generator=generator).to(torch.int32)
    full_v2p[torch.randint(0, kv_pages, (kv_pages // 16,), generator=generator)] = -1
    swa_v2p[torch.randint(0, kv_pages, (kv_pages // 16,), generator=generator)] = -1

    long_lens = context_lengths("long", generator)[:users]
    short_lens = context_lengths("short", generator)[:users]
    # One row shrinks to nothing and one stays long, so both extremes sit next to each other.
    if users >= 4:
        short_lens[1] = 0
        short_lens[2] = long_lens[2]
    req_pool_indices = (torch.randperm(MAX_RUNNING, generator=generator) + 1)[:users]

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend.kv_index_translator = SimpleNamespace(reads_are_translated=False)
    backend.req_to_token = req_to_token.to(device)
    backend.page_size = 1
    backend.max_num_pages = CONTEXT_LEN
    backend.use_sliding_window_kv_pool = True
    backend.token_to_kv_pool = SimpleNamespace(
        full_to_swa_index_mapping=full_to_swa.to(device)
    )

    def lengths():
        return (
            torch.zeros(users, dtype=torch.int32, device=device),
            torch.zeros(users + 1, dtype=torch.int32, device=device),
        )

    metadata = FlashAttentionMetadata()
    metadata.cache_seqlens_int32, metadata.cu_seqlens_k = lengths()
    metadata.page_table = _stale((users, CONTEXT_LEN), generator, device)
    metadata.swa_page_table = _stale((users, CONTEXT_LEN), generator, device)

    paged_seqlens, paged_cu = lengths()
    plain_seqlens, plain_cu = lengths()
    return {
        "op": normal_decode_set_metadata,
        "backend": backend,
        "metadata": metadata,
        "req_pool_indices": req_pool_indices.to(device),
        "long_lens": long_lens.to(device),
        "short_lens": short_lens.to(device),
        "full_v2p": full_v2p.to(device),
        "swa_v2p": swa_v2p.to(device),
        "paged_seqlens": paged_seqlens,
        "paged_cu": paged_cu,
        "paged_table": _stale((users, PAGED_TABLE_PAGES), generator, device),
        "paged_swa_table": _stale((users, PAGED_TABLE_PAGES), generator, device),
        "plain_seqlens": plain_seqlens,
        "plain_cu": plain_cu,
        "plain_table": _stale((users, PLAIN_TABLE_PAGES), generator, device),
    }


def run(state: dict):
    metadata = state["metadata"]
    backend = state["backend"]
    for seq_lens in (state["long_lens"], state["short_lens"]):
        backend._set_decode_page_metadata(
            None, metadata, state["req_pool_indices"], seq_lens, VERIFY_TOKENS
        )
        state["op"](
            cache_seqlens_int32=state["paged_seqlens"],
            cu_seqlens_k=state["paged_cu"],
            page_table=state["paged_table"],
            req_to_token=backend.req_to_token,
            req_pool_indices=state["req_pool_indices"],
            max_seq_pages=PAGED_MAX_SEQ_PAGES,
            seq_lens=seq_lens,
            seq_len_delta=1,
            page_size=PAGED_PAGE_SIZE,
            swa_page_table=state["paged_swa_table"],
            full_v2p=state["full_v2p"],
            swa_v2p=state["swa_v2p"],
            zero_tail=True,
        )
        state["op"](
            cache_seqlens_int32=state["plain_seqlens"],
            cu_seqlens_k=state["plain_cu"],
            page_table=state["plain_table"],
            req_to_token=backend.req_to_token,
            req_pool_indices=state["req_pool_indices"],
            max_seq_pages=PLAIN_MAX_SEQ_PAGES,
            seq_lens=seq_lens,
            seq_len_delta=VERIFY_TOKENS,
            page_size=1,
        )
    return (
        metadata.cache_seqlens_int32,
        metadata.cu_seqlens_k,
        metadata.page_table,
        metadata.swa_page_table,
        state["paged_seqlens"],
        state["paged_cu"],
        state["paged_table"],
        state["paged_swa_table"],
        state["plain_seqlens"],
        state["plain_cu"],
        state["plain_table"],
    )

"""Helper (not a component): make the Marlin routing tables independent of aligner thread timing.

`moe_align_block_size` places a route inside its expert bucket with an atomicAdd on the
bucket cursor, so the order of rows within a bucket can change from call to call once the
kernel uses more than one thread block. Rows in one Marlin block are computed
independently, but when an expert's bucket spans several blocks the order decides which
block a row lands in, and the blocks differ in how K is split across CTAs. `install`
wraps the tree's aligner for this process: the real aligner still runs (its `expert_ids`
and padded count do not depend on the order), and `sorted_token_ids` is replaced by one
canonical table per (shape, block size): rows ascending by token id within each bucket,
padding last. The table is computed on the first call (eager, in `build`) and reused, so
graph replays read a constant.
"""

import torch

_BUCKET_STRIDE = 1 << 32


def _canonical_sorted_ids(sorted_ids, expert_ids, num_post_pad, block_size):
    positions = torch.arange(sorted_ids.numel(), device=sorted_ids.device)
    bucket = expert_ids.long()[positions // block_size] + 1
    used = positions < int(num_post_pad.view(-1)[0])
    key = torch.where(
        used,
        bucket * _BUCKET_STRIDE + sorted_ids.long(),
        (1 << 62) + positions,
    )
    return sorted_ids[torch.argsort(key)].contiguous()


def install() -> dict:
    """Wrap the tree's aligner; returns the cache so callers can report what was built."""
    import sglang.srt.layers.moe.fused_moe_triton as moe_package

    original = moe_package.moe_align_block_size
    cache = {}

    def canonical_align(topk_ids, block_size, num_experts, *args, **kwargs):
        sorted_ids, expert_ids, num_post_pad = original(
            topk_ids, block_size, num_experts, *args, **kwargs
        )
        key = (tuple(topk_ids.shape), block_size, num_experts)
        if key not in cache:
            cache[key] = _canonical_sorted_ids(
                sorted_ids, expert_ids, num_post_pad, block_size
            )
        return cache[key], expert_ids, num_post_pad

    moe_package.moe_align_block_size = canonical_align
    return cache

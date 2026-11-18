"""`marlin_experts` at intermediate decode batches: Marlin block size 32.

Same code path, weights and seeding scheme as `marlin_experts`
(MuseSpark1xFp4Experts._forward_marlin, one EP rank); only the token count differs.
`_marlin_expert_outputs` takes the first block size in (8, 16, 32, 48, 64) with
`tokens * top_k / local_experts / block < 0.9`, i.e. `tokens < 3.6 * block` at top-8 over
32 local experts:

    tokens   1..28 -> 8     29..57 -> 16    58..115 -> 32    116..172 -> 48    173.. -> 64

The four standard loads (8/32/128/256 tokens) therefore run 8, 16, 48 and 64 and never 32
(thread_m_blocks 2), which the server uses whenever a verify step carries 58..115 tokens
(running batch 8..14 at 8 draft tokens). `--users` is only a selector here:

    --users 1 -> 64 tokens (batch 8)     --users 4 -> 80 tokens (batch 10)
    --users 16 -> 96 tokens (batch 12)   --users 32 -> 112 tokens (batch 14)

`build` runs the forward once with the tree's `moe_wna16_marlin_gemm` wrapped and prints
the block size, EP flag and sorted flag the tree actually passed to stderr
(`marlin_experts_midbatch: ...`), so the covered configuration is observed, not assumed.
"""

import sys

import torch

from components import marlin_experts

TOKENS_BY_USERS = {1: 64, 4: 80, 16: 96, 32: 112}


def _observe_gemm_calls(state: dict) -> list:
    """Run the forward once and record what the tree passes to the Marlin GEMM."""
    from sglang.kernels.ops.moe import moe_wna16_marlin as marlin_ops

    original = marlin_ops.moe_wna16_marlin_gemm
    calls = []

    def recording_gemm(*args, **kwargs):
        calls.append(
            {
                "moe_block_size": kwargs.get("moe_block_size"),
                "size_m": kwargs.get("size_m"),
                "is_ep": kwargs.get("is_ep"),
                "expert_ids_are_sorted": kwargs.get("expert_ids_are_sorted", False),
            }
        )
        return original(*args, **kwargs)

    marlin_ops.moe_wna16_marlin_gemm = recording_gemm
    try:
        marlin_experts.run(state)
        torch.cuda.synchronize()
    finally:
        marlin_ops.moe_wna16_marlin_gemm = original
    return calls


def build(users: int) -> dict:
    num_tokens = TOKENS_BY_USERS[users]
    assert num_tokens % marlin_experts.TOKENS_PER_USER == 0
    # marlin_experts.build(n) makes n * TOKENS_PER_USER tokens from its seeded CPU generator.
    state = marlin_experts.build(num_tokens // marlin_experts.TOKENS_PER_USER)
    assert state["hidden"].shape[0] == num_tokens
    calls = _observe_gemm_calls(state)
    print(
        f"marlin_experts_midbatch: users={users} tokens={num_tokens} gemm_calls={calls}",
        file=sys.stderr,
        flush=True,
    )
    return state


def run(state: dict) -> torch.Tensor:
    return marlin_experts.run(state)

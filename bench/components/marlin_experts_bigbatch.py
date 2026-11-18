"""`marlin_experts` at large decode batches: 176..240 tokens (running batch 22..30).

Same code path, weights and seeding scheme as `marlin_experts`
(MuseSpark1xFp4Experts._forward_marlin, one EP rank); only the token count differs.
These shapes sit just under and just over the first threshold of the Marlin block-size
rule when it divides by the global expert count (`tokens * top_k / 256 / block < 0.9`,
block 8 up to 230 tokens), where the mean rows per local expert (tokens / 32) approaches
the block size and many experts span two blocks. With the rule dividing by the 32 local
experts every shape here selects block 64. `--users` is only a selector:

    --users 1 -> 176 tokens (batch 22)    --users 4 -> 208 tokens (batch 26)
    --users 16 -> 224 tokens (batch 28)   --users 32 -> 240 tokens (batch 30)

`build` prints the block size the tree passed to the Marlin GEMM and the rows per local
expert of the seeded routing to stderr (`marlin_experts_bigbatch: ...`).
"""

import sys

import torch

from components import marlin_experts
from components.marlin_experts_midbatch import _observe_gemm_calls

TOKENS_BY_USERS = {1: 176, 4: 208, 16: 224, 32: 240}


def build(users: int) -> dict:
    num_tokens = TOKENS_BY_USERS[users]
    assert num_tokens % marlin_experts.TOKENS_PER_USER == 0
    state = marlin_experts.build(num_tokens // marlin_experts.TOKENS_PER_USER)
    assert state["hidden"].shape[0] == num_tokens
    calls = _observe_gemm_calls(state)
    local = state["ids"].cpu().long() - marlin_experts.LOCAL_EXPERT_OFFSET
    local = local[(local >= 0) & (local < marlin_experts.NUM_LOCAL_EXPERTS)]
    rows = torch.bincount(local, minlength=marlin_experts.NUM_LOCAL_EXPERTS)
    print(
        f"marlin_experts_bigbatch: users={users} tokens={num_tokens} "
        f"rows_per_local_expert min={int(rows.min())} max={int(rows.max())} "
        f"over8={int((rows > 8).sum())} over16={int((rows > 16).sum())} gemm_calls={calls}",
        file=sys.stderr,
        flush=True,
    )
    return state


def run(state: dict) -> torch.Tensor:
    return marlin_experts.run(state)

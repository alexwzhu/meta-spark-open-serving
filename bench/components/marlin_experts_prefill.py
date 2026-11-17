"""`marlin_experts` at prefill-sized batches: T = users * 512 tokens (512 .. 16384).

Same code path, weights and seeding scheme as `marlin_experts`
(MuseSpark1xFp4Experts._forward_marlin with pre-made global ids, one EP rank); only the
token count differs. 16384 tokens at 32 "users" is one `--chunked-prefill-size 16384`
chunk, where about 7/8 of the aligned routing blocks are inactive on a rank. The server
runs prefill eagerly, so `eager` is the relevant number here; `graph` is the same kernels
without host overhead. Use `--repeats 60 --warmup 5`: one call is up to 8 ms.

TIMING ONLY above 1 "user". Validation on wt/stock found that stock is not bitwise
reproducible at 2048, 8192 and 16384 tokens: eager and graph bytes differ and both change
from run to run (512 tokens reproduced). So `--check` is meaningful only at `--users 1`;
the u4/u16/u32 golden files are one arbitrary stock sample and a failed check against
them says nothing about the tree under test.
"""

import torch

from components import marlin_experts

TOKENS_PER_USER = 512
_SCALE = TOKENS_PER_USER // marlin_experts.TOKENS_PER_USER


def build(users: int) -> dict:
    return marlin_experts.build(users * _SCALE)


def run(state: dict) -> torch.Tensor:
    return marlin_experts.run(state)

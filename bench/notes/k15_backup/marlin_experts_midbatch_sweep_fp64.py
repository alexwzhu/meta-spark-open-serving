"""`marlin_experts_midbatch_fp64` plus `reference.block_sweep`: the same tree forced to each Marlin block size.

Every block size is a valid summation order of the same kernel, so the spread of the
reference metrics over the sweep is their ordering noise. See `marlin_experts_fp64`.
"""

import torch

from components import marlin_experts_midbatch, marlin_experts_fp64


def build(users: int) -> dict:
    return marlin_experts_midbatch.build(users)


def run(state: dict) -> torch.Tensor:
    return marlin_experts_midbatch.run(state)


def reference_report(state: dict, eager_outputs, graph_outputs) -> dict:
    return marlin_experts_fp64.reference_report(
        state, eager_outputs, graph_outputs, block_sweep=True
    )

"""float64 reference for `marlin_experts_midbatch` (64 / 80 / 96 / 112 tokens).

Same report as `marlin_experts_fp64`; see that module for the definitions.
"""

import torch

from components import marlin_experts_fp64, marlin_experts_midbatch

reference_report = marlin_experts_fp64.reference_report


def build(users: int) -> dict:
    return marlin_experts_midbatch.build(users)


def run(state: dict) -> torch.Tensor:
    return marlin_experts_midbatch.run(state)

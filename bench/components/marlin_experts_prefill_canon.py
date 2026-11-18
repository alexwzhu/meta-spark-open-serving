"""`marlin_experts_prefill` (512/2048/8192/16384 tokens) with a canonical in-bucket row order.

BYTES ONLY, not for timing. See `marlin_experts_bigbatch_canon` and `_canonical_align`.
"""

import sys

from components import _canonical_align, marlin_experts, marlin_experts_prefill


def build(users: int) -> dict:
    cache = _canonical_align.install()
    state = marlin_experts_prefill.build(users)
    marlin_experts.run(state)
    print(
        f"marlin_experts_prefill_canon: users={users} canonical_tables={sorted(cache)}",
        file=sys.stderr,
        flush=True,
    )
    return state


def run(state: dict):
    return marlin_experts.run(state)

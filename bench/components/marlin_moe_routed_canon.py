"""`marlin_moe_routed` with a canonical in-bucket row order for the Marlin routing tables.

BYTES ONLY, not for timing. See `marlin_experts_bigbatch_canon` and `_canonical_align`.
The canonical table is built from the first forward and reused; the component's inputs
are fixed, so the router emits the same ids on every call.
"""

from components import _canonical_align, marlin_moe_routed


def build(users: int) -> dict:
    _canonical_align.install()
    return marlin_moe_routed.build(users)


def run(state: dict):
    return marlin_moe_routed.run(state)

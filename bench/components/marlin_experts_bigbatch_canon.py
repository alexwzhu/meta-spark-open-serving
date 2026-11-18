"""`marlin_experts_bigbatch` (176/208/224/240 tokens) with a canonical in-bucket row order.

BYTES ONLY, not for timing. The tree's aligner is wrapped (`_canonical_align`) so the row
order inside each expert bucket is fixed; everything else is the tree's own code. Use it
to compare trees bit for bit at shapes where an expert spans several Marlin blocks and
the aligner's atomic placement makes the plain component irreproducible.
"""

import sys

from components import _canonical_align, marlin_experts, marlin_experts_bigbatch


def build(users: int) -> dict:
    cache = _canonical_align.install()
    state = marlin_experts_bigbatch.build(users)
    print(
        f"marlin_experts_bigbatch_canon: users={users} canonical_tables={sorted(cache)}",
        file=sys.stderr,
        flush=True,
    )
    return state


def run(state: dict):
    return marlin_experts.run(state)

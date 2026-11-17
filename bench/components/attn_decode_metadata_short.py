"""attn_decode_metadata with the "short" context profile; see that module."""

from components.attn_decode_metadata import build_profile, run  # noqa: F401


def build(users: int) -> dict:
    return build_profile(users, "short")

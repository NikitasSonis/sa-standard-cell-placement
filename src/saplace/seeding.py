"""Deterministic, process-independent seed derivation."""

from __future__ import annotations

import hashlib


def run_seed(base_seed: int, variant_id: str, run_id: int) -> int:
    """64-bit seed for one run. Uses SHA-256 because built-in hash() is salted per process."""
    digest = hashlib.sha256(f"{base_seed}:{variant_id}:{run_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big")

"""SHA-256 hashing and checkpoint integrity verification primitives."""

from __future__ import annotations

import hashlib
import hmac
import os
from pathlib import Path


def compute_file_sha256(path: str | os.PathLike[str], chunk_bytes: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file on disk."""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_bytes):
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_sha256(path: Path) -> str:
    """Compute lowercase SHA-256 hex digest of a Path."""
    return compute_file_sha256(path)


def verify_checkpoint_integrity(checkpoint: Path, expected_sha256: str) -> str:
    """Verify that a checkpoint file exists and matches the expected 64-hex SHA-256 digest."""
    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("Expected checkpoint SHA-256 digest is missing or malformed.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint}")
    actual = compute_file_sha256(checkpoint)
    if not hmac.compare_digest(actual, expected):
        raise ValueError(f"Checkpoint SHA-256 mismatch: expected {expected[:12]}..., got {actual[:12]}...")
    return actual

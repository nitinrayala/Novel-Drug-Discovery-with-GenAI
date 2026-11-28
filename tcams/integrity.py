"""Checksum comparison that survives a change of operating system.

pandas writes CSV with the platform line ending, so the same table is CRLF on Windows
and LF elsewhere and its raw SHA-256 differs even though every value is identical.
The committed audit was produced on Windows; comparing raw bytes fails on Linux and
macOS. This accepts the recorded hash under either line ending, and nothing else.

Kept out of data.py because that file is covered by the frozen-implementation hashes.
"""
from __future__ import annotations

import hashlib
from pathlib import Path


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalized_sha256(path: Path) -> str:
    """SHA-256 of a text file with CRLF folded to LF, stable across operating systems."""
    return _digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def matches_recorded_hash(path: Path, expected: str) -> bool:
    """True when the text file hashes to `expected` as stored, as LF, or as CRLF."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    return expected in {_digest(raw), _digest(lf), _digest(lf.replace(b"\n", b"\r\n"))}

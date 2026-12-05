"""Canonical serialisation helpers - the basis of the byte-identical determinism invariant."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def canonical_json(obj: Any) -> str:
    """Serialise to JSON with sorted keys, no insignificant whitespace and UTF-8 kept verbatim.

    Two equal objects always produce the same string, so hashes and output files are
    reproducible byte-for-byte across runs and machines.
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_hex(data: str | bytes) -> str:
    if isinstance(data, str):
        data = data.encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def fingerprint(obj: Any) -> str:
    """sha256 of the canonical JSON form of ``obj``."""
    return sha256_hex(canonical_json(obj))

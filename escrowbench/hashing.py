"""Off-chain digest helpers. v0.1 never talks to a chain."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_hex(data: bytes) -> str:
    return "0x" + hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    with open(path, "rb") as handle:
        return sha256_hex(handle.read())


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )


def terms_digest_sha256(terms: dict[str, Any]) -> str:
    """Local stand-in for the on-chain termsHash.

    The x402 outside-verdict draft defines termsHash as keccak256 over ABI-encoded
    fields. v0.1 is off-chain, so escrowbench commits a SHA-256 digest of the
    canonical terms object with criteria.uri excluded, matching the draft rule
    that URIs are not hashed and criteria.sha256 is hashed.
    """
    payload = json.loads(json.dumps(terms))
    criteria = dict(payload.get("criteria") or {})
    criteria.pop("uri", None)
    payload["criteria"] = criteria
    return sha256_hex(canonical_json_bytes(payload))


def reason_digest(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))

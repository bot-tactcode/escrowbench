"""x402 outside-verdict v0.1 JSON validator and attestation builder.

Field names and constraints follow the public draft in
https://github.com/x402-foundation/x402/issues/4324. v0.1 of escrowbench
validates the JSON objects off-chain. It does not compute keccak termsHash
values, sign EIP-712 payloads, or call an operator contract.

INDETERMINATE handling follows the #4324 thread consensus: an abstention
must not settle funds. With onMissedVerdict "void", payoutBps is 0.
"""

from __future__ import annotations

import re
from typing import Any

from escrowbench.hashing import reason_digest, sha256_hex, terms_digest_sha256

HEX32 = re.compile(r"^0x[0-9a-fA-F]{64}$")
CAIP_OR_ID = re.compile(r"^.+$")

INDETERMINATE_REASON_CODES = (
    "SPEC_AMBIGUOUS",
    "EVIDENCE_MISSING",
    "UNVERIFIABLE_CLAIM",
    "CONFLICT",
    "TIMEOUT",
    "OUTPUT_ABSENT",
    "EVALUATOR_TIMEOUT",
)


class OutsideVerdictError(ValueError):
    """Raised when a terms object or attestation violates outside-verdict v0.1."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise OutsideVerdictError(message)


def popcount(mask: int) -> int:
    return int(mask).bit_count()


def payout_for_pass_count(terms: dict[str, Any], checks_passed: int) -> int:
    table = terms["payoutBps"]
    _require(0 <= checks_passed < len(table), "checks_passed is outside payoutBps table")
    return int(table[checks_passed])


def validate_terms(terms: dict[str, Any]) -> dict[str, Any]:
    _require(isinstance(terms, dict), "terms must be an object")
    required = [
        "evaluator",
        "evaluatorRegistry",
        "criteria",
        "requiredChecks",
        "payoutBps",
        "submitBy",
        "evalWindowSeconds",
        "challengeWindowSeconds",
        "onMissedVerdict",
    ]
    for key in required:
        _require(key in terms, f"terms missing {key}")

    _require(isinstance(terms["evaluator"], str) and terms["evaluator"], "evaluator must be a string")
    _require(
        isinstance(terms["evaluatorRegistry"], str) and terms["evaluatorRegistry"],
        "evaluatorRegistry must be a string",
    )

    criteria = terms["criteria"]
    _require(isinstance(criteria, dict), "criteria must be an object")
    _require(isinstance(criteria.get("uri"), str) and criteria["uri"], "criteria.uri required")
    _require(
        isinstance(criteria.get("sha256"), str) and HEX32.match(criteria["sha256"]),
        "criteria.sha256 must be 0x-prefixed 32-byte hex",
    )

    required_checks = terms["requiredChecks"]
    _require(isinstance(required_checks, int) and 1 <= required_checks <= 16, "requiredChecks must be 1..16")

    payout = terms["payoutBps"]
    _require(isinstance(payout, list), "payoutBps must be an array")
    _require(len(payout) == required_checks + 1, "payoutBps length must be requiredChecks + 1")
    previous = -1
    for index, value in enumerate(payout):
        _require(isinstance(value, int) and 0 <= value <= 10000, f"payoutBps[{index}] must be 0..10000")
        _require(value >= previous, "payoutBps must be non-decreasing")
        previous = value
    _require(payout[required_checks] <= 10000, "payoutBps[requiredChecks] must be <= 10000")

    for key in ("submitBy", "evalWindowSeconds"):
        _require(isinstance(terms[key], int) and terms[key] >= 1, f"{key} must be a positive integer")
    _require(
        isinstance(terms["challengeWindowSeconds"], int) and terms["challengeWindowSeconds"] >= 0,
        "challengeWindowSeconds must be a non-negative integer",
    )
    _require(terms["onMissedVerdict"] == "void", 'onMissedVerdict must be "void" in v0.1')
    return terms


def validate_extension(extension: dict[str, Any], *, check_terms_hash: bool = True) -> dict[str, Any]:
    _require(isinstance(extension, dict), "outside-verdict extension must be an object")
    _require(extension.get("version") == "0.1", 'outside-verdict version must be "0.1"')
    _require(isinstance(extension.get("acceptIndex"), int) and extension["acceptIndex"] >= 0, "acceptIndex invalid")
    _require(extension.get("binding") == "salt-commit-v1", 'binding must be "salt-commit-v1"')
    terms = validate_terms(extension.get("terms") or {})
    terms_hash = extension.get("termsHash")
    _require(isinstance(terms_hash, str) and HEX32.match(terms_hash), "termsHash must be 0x-prefixed 32-byte hex")
    if check_terms_hash:
        expected = terms_digest_sha256(terms)
        _require(
            terms_hash.lower() == expected.lower(),
            "termsHash does not match the off-chain SHA-256 stand-in digest",
        )
    return extension


def validate_attestation(attestation: dict[str, Any], terms: dict[str, Any]) -> dict[str, Any]:
    validate_terms(terms)
    _require(isinstance(attestation, dict), "attestation must be an object")
    _require(attestation.get("version") == "0.1", 'attestation version must be "0.1"')
    status = attestation.get("status")
    _require(status in {"VERDICT", "INDETERMINATE", "ERROR"}, "status must be VERDICT, INDETERMINATE, or ERROR")

    for key in ("paymentInfoHash", "termsHash", "deliverableHash", "reasonHash"):
        value = attestation.get(key)
        _require(isinstance(value, str) and HEX32.match(value), f"{key} must be 0x-prefixed 32-byte hex")
    if "resultDigest" in attestation:
        _require(
            isinstance(attestation["resultDigest"], str) and HEX32.match(attestation["resultDigest"]),
            "resultDigest must be 0x-prefixed 32-byte hex",
        )

    payout = attestation.get("payoutBps")
    pass_mask = attestation.get("passMask")
    _require(isinstance(payout, int) and 0 <= payout <= 10000, "payoutBps must be 0..10000")
    _require(isinstance(pass_mask, int) and 0 <= pass_mask <= 65535, "passMask must be uint16")

    if status == "VERDICT":
        checks_passed = popcount(pass_mask)
        _require(
            checks_passed <= terms["requiredChecks"],
            "passMask sets more bits than requiredChecks",
        )
        expected = payout_for_pass_count(terms, checks_passed)
        _require(payout == expected, "payoutBps must equal payoutBps[popcount(passMask)]")
    else:
        # Missed, abstained, or errored verdicts do not settle. v0.1 voids the hold.
        _require(payout == 0, "INDETERMINATE/ERROR attestations must use payoutBps 0")
        _require(pass_mask == 0, "INDETERMINATE/ERROR attestations must use passMask 0")
        _require(
            attestation.get("onMissedVerdict", "void") == "void",
            'INDETERMINATE/ERROR must carry onMissedVerdict "void"',
        )
        if status == "INDETERMINATE" and attestation.get("reasonCode"):
            _require(
                attestation["reasonCode"] in INDETERMINATE_REASON_CODES,
                "unknown INDETERMINATE reasonCode",
            )
    return attestation


def build_attestation(
    *,
    terms: dict[str, Any],
    terms_hash: str,
    deliverable: bytes,
    status: str,
    pass_mask: int,
    payout_bps: int,
    rationale: str,
    reason_code: str | None = None,
    payment_info_hash: str | None = None,
) -> dict[str, Any]:
    deliverable_hash = sha256_hex(deliverable)
    attestation = {
        "version": "0.1",
        "status": status,
        "paymentInfoHash": payment_info_hash or sha256_hex(b"escrowbench-offchain-payment-info"),
        "termsHash": terms_hash,
        "deliverableHash": deliverable_hash,
        "resultDigest": deliverable_hash,
        "passMask": 0 if status != "VERDICT" else pass_mask,
        "payoutBps": 0 if status != "VERDICT" else payout_bps,
        "reasonHash": reason_digest(rationale),
        "rationale": rationale,
    }
    if status != "VERDICT":
        attestation["onMissedVerdict"] = terms.get("onMissedVerdict", "void")
        if reason_code:
            if status == "INDETERMINATE":
                reason_code = coerce_indeterminate_reason_code(reason_code)
            attestation["reasonCode"] = reason_code
    validate_attestation(attestation, terms)
    return attestation


def coerce_indeterminate_reason_code(reason_code: str) -> str:
    """Keep attestations schema-valid when a judge emits a free-form code."""
    code = str(reason_code).strip()
    if code in INDETERMINATE_REASON_CODES:
        return code
    normalised = code.upper()
    if normalised in INDETERMINATE_REASON_CODES:
        return normalised
    return "SPEC_AMBIGUOUS"

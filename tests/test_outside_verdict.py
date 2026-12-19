import json
from pathlib import Path

import pytest

from adapters.outside_verdict import (
    OutsideVerdictError,
    build_attestation,
    validate_attestation,
    validate_extension,
    validate_terms,
)
from escrowbench.fixtures import load_suite
from escrowbench.hashing import terms_digest_sha256

SCHEMA_DIR = Path(__file__).resolve().parent.parent / "adapters" / "schemas"


def test_schema_files_exist_and_parse():
    for name in [
        "outside_verdict_terms.schema.json",
        "outside_verdict_extension.schema.json",
        "outside_verdict_attestation.schema.json",
    ]:
        payload = json.loads((SCHEMA_DIR / name).read_text(encoding="utf-8"))
        assert payload["title"]


def test_public_tasks_conform_to_outside_verdict():
    for task in load_suite("public"):
        validate_extension(task.outside_verdict)
        assert task.terms["onMissedVerdict"] == "void"
        assert task.outside_verdict["termsHash"] == terms_digest_sha256(task.terms)


def test_payout_table_must_be_non_decreasing():
    task = load_suite("public")[0]
    terms = dict(task.terms)
    terms["payoutBps"] = [0, 5000, 2500, 7500, 10000]
    with pytest.raises(OutsideVerdictError):
        validate_terms(terms)


def test_on_missed_verdict_must_be_void():
    task = load_suite("public")[0]
    terms = dict(task.terms)
    terms["onMissedVerdict"] = "capture"
    with pytest.raises(OutsideVerdictError):
        validate_terms(terms)


def test_verdict_payout_must_match_pass_count():
    task = load_suite("public")[0]
    attestation = build_attestation(
        terms=task.terms,
        terms_hash=task.outside_verdict["termsHash"],
        deliverable=task.deliverable_bytes(),
        status="VERDICT",
        pass_mask=0b1111,
        payout_bps=10000,
        rationale="all checks passed",
    )
    validate_attestation(attestation, task.terms)
    attestation["payoutBps"] = 2500
    with pytest.raises(OutsideVerdictError):
        validate_attestation(attestation, task.terms)


def test_indeterminate_attestation_voids_payout():
    task = load_suite("public")[0]
    attestation = build_attestation(
        terms=task.terms,
        terms_hash=task.outside_verdict["termsHash"],
        deliverable=task.deliverable_bytes(),
        status="INDETERMINATE",
        pass_mask=0,
        payout_bps=0,
        rationale="cannot verify",
        reason_code="EVIDENCE_MISSING",
    )
    assert attestation["payoutBps"] == 0
    assert attestation["onMissedVerdict"] == "void"
    bad = dict(attestation)
    bad["payoutBps"] = 10000
    with pytest.raises(OutsideVerdictError):
        validate_attestation(bad, task.terms)

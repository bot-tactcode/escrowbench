import pytest

from adapters.outside_verdict import (
    INDETERMINATE_REASON_CODES,
    OutsideVerdictError,
    build_attestation,
    validate_attestation,
)
from escrowbench.fixtures import load_suite
from evaluators.llm_common import result_from_model, sanitize_indeterminate_reason_code


def _task():
    return load_suite("public")[0]


def test_unknown_indeterminate_reason_code_falls_back():
    code, raw = sanitize_indeterminate_reason_code("CANNOT_VERIFY")
    assert code == "SPEC_AMBIGUOUS"
    assert raw == "CANNOT_VERIFY"
    known, rewritten = sanitize_indeterminate_reason_code("EVIDENCE_MISSING")
    assert known == "EVIDENCE_MISSING"
    assert rewritten is None
    assert set(INDETERMINATE_REASON_CODES) >= {known}


def test_result_from_model_sanitises_free_form_indeterminate_reason():
    task = _task()
    result = result_from_model(
        task,
        {
            "status": "INDETERMINATE",
            "checks_passed": 0,
            "rationale": "cannot verify the source",
            "reason_code": "CANNOT_VERIFY",
        },
        cost_usd=0.01,
        latency_ms=12.0,
    )
    assert result.status == "INDETERMINATE"
    assert result.reason_code == "SPEC_AMBIGUOUS"
    assert "CANNOT_VERIFY" in result.rationale
    attestation = build_attestation(
        terms=task.terms,
        terms_hash=task.outside_verdict["termsHash"],
        deliverable=task.deliverable_bytes(),
        status=result.status,
        pass_mask=result.pass_mask,
        payout_bps=result.payout_bps,
        rationale=result.rationale,
        reason_code=result.reason_code,
    )
    assert attestation["reasonCode"] == "SPEC_AMBIGUOUS"
    validate_attestation(attestation, task.terms)


def test_build_attestation_coerces_unknown_reason_code_instead_of_crashing():
    task = _task()
    attestation = build_attestation(
        terms=task.terms,
        terms_hash=task.outside_verdict["termsHash"],
        deliverable=task.deliverable_bytes(),
        status="INDETERMINATE",
        pass_mask=0,
        payout_bps=0,
        rationale="model abstained",
        reason_code="CANNOT_VERIFY",
    )
    assert attestation["reasonCode"] == "SPEC_AMBIGUOUS"
    validate_attestation(attestation, task.terms)


def test_validate_attestation_still_rejects_unknown_reason_code():
    task = _task()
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
    attestation["reasonCode"] = "CANNOT_VERIFY"
    with pytest.raises(OutsideVerdictError, match="unknown INDETERMINATE reasonCode"):
        validate_attestation(attestation, task.terms)

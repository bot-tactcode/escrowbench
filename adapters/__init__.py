"""Spec adapters for escrowbench evaluators."""

from adapters.outside_verdict import (
    OutsideVerdictError,
    build_attestation,
    validate_attestation,
    validate_extension,
    validate_terms,
)

__all__ = [
    "OutsideVerdictError",
    "build_attestation",
    "validate_attestation",
    "validate_extension",
    "validate_terms",
]

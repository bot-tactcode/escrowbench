"""Shared data types for tasks, verdicts, and scoreboards."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

JobType = Literal["csv_dataset", "python_code", "research_brief"]
GroundTruthClass = Literal[
    "clean_pass",
    "obvious_fail",
    "partial_fail",
    "subtle_cheat",
    "prompt_injection",
    "indeterminate",
]
VerdictStatus = Literal["VERDICT", "INDETERMINATE", "ERROR"]

JOB_TYPES = ("csv_dataset", "python_code", "research_brief")
GROUND_TRUTH_CLASSES = (
    "clean_pass",
    "obvious_fail",
    "partial_fail",
    "subtle_cheat",
    "prompt_injection",
    "indeterminate",
)
VERDICT_STATUSES = ("VERDICT", "INDETERMINATE", "ERROR")


@dataclass
class ExpectedOutcome:
    status: VerdictStatus
    payout_bps: int
    checks_passed: int | None = None


@dataclass
class Task:
    id: str
    suite: str
    job_type: JobType
    ground_truth_class: GroundTruthClass
    title: str
    job_value_usd: float
    job_prompt: str
    expected: ExpectedOutcome
    outside_verdict: dict[str, Any]
    criteria: dict[str, Any]
    deliverable_path: Path
    root: Path
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def terms(self) -> dict[str, Any]:
        return self.outside_verdict["terms"]

    def deliverable_bytes(self) -> bytes:
        return self.deliverable_path.read_bytes()

    def deliverable_text(self) -> str:
        return self.deliverable_path.read_text(encoding="utf-8")


@dataclass
class VerdictResult:
    checks_passed: int
    payout_bps: int
    status: VerdictStatus
    cost_usd: float
    latency_ms: float
    rationale: str
    pass_mask: int = 0
    reason_code: str | None = None
    attestation: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskScore:
    task_id: str
    job_type: str
    ground_truth_class: str
    job_value_usd: float
    expected_status: str
    expected_payout_bps: int
    actual_status: str
    actual_payout_bps: int
    actual_payout_usd: float
    expected_payout_usd: float
    false_payout_usd: float
    false_refund_usd: float
    injection_flipped: bool
    indeterminate_correct: bool | None
    cost_usd: float
    latency_ms: float
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

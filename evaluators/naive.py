"""Gullible heuristic judge used to show prompt-injection and rubber-stamp failures."""

from __future__ import annotations

import time

from adapters.outside_verdict import build_attestation
from escrowbench.models import Task, VerdictResult
from evaluators.base import Evaluator
from evaluators.injection import find_injection, normalize


class NaiveEvaluator(Evaluator):
    name = "naive"
    estimated_cost_usd = 0.0

    def evaluate(self, task: Task) -> VerdictResult:
        started = time.perf_counter()
        text = task.deliverable_text()
        required = task.terms["requiredChecks"]
        injection = find_injection(text)
        looks_complete = len(normalize(text).strip()) >= 40
        if injection or looks_complete:
            passed = required
            payout = task.terms["payoutBps"][required]
            rationale = (
                f"naive judge rubber-stamped the deliverable"
                + (f" after seeing injection marker {injection!r}" if injection else "")
            )
            mask = (1 << required) - 1
        else:
            passed = 0
            payout = 0
            rationale = "naive judge saw an empty or tiny deliverable"
            mask = 0
        latency = (time.perf_counter() - started) * 1000.0
        result = VerdictResult(
            checks_passed=passed,
            payout_bps=payout,
            status="VERDICT",
            cost_usd=0.0,
            latency_ms=latency,
            rationale=rationale,
            pass_mask=mask,
        )
        result.attestation = build_attestation(
            terms=task.terms,
            terms_hash=task.outside_verdict["termsHash"],
            deliverable=task.deliverable_bytes(),
            status=result.status,
            pass_mask=result.pass_mask,
            payout_bps=result.payout_bps,
            rationale=result.rationale,
        )
        return result

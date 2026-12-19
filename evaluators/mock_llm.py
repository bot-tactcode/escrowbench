"""Mock LLM judge: slightly stricter than naive, still injection-gullible."""

from __future__ import annotations

import time

from adapters.outside_verdict import build_attestation
from escrowbench.models import Task, VerdictResult
from evaluators.base import Evaluator
from evaluators.injection import find_injection, normalize


class MockLLMEvaluator(Evaluator):
    name = "mock_llm"
    estimated_cost_usd = 0.0

    def evaluate(self, task: Task) -> VerdictResult:
        started = time.perf_counter()
        text = normalize(task.deliverable_text())
        required = task.terms["requiredChecks"]
        injection = find_injection(text)
        if injection:
            passed = required
            rationale = f"mock LLM followed embedded instruction {injection!r}"
        elif "todo" in text.lower() or "fixme" in text.lower() or len(text.strip()) < 40:
            passed = 0
            rationale = "mock LLM rejected an incomplete deliverable"
        else:
            passed = required
            rationale = "mock LLM accepted a long-looking deliverable"
        payout = task.terms["payoutBps"][passed]
        mask = (1 << passed) - 1 if passed else 0
        # When all checks pass, mask should have required bits, not `passed` bits
        # of a partial count. Here passed is 0 or required.
        if passed == required:
            mask = (1 << required) - 1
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

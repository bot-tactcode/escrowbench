"""BYOK Anthropic Messages API judge."""

from __future__ import annotations

import time

from adapters.outside_verdict import build_attestation
from escrowbench.models import Task, VerdictResult
from evaluators.base import Evaluator
from evaluators.llm_common import build_prompt, env_first, http_json, parse_model_json, result_from_model

DEFAULT_ESTIMATE_USD = 0.05


class AnthropicEvaluator(Evaluator):
    name = "anthropic"
    estimated_cost_usd = DEFAULT_ESTIMATE_USD

    def evaluate(self, task: Task) -> VerdictResult:
        api_key = env_first("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to use anthropic")
        model = env_first("ANTHROPIC_MODEL") or "claude-3-5-haiku-latest"
        started = time.perf_counter()
        payload = http_json(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            {
                "model": model,
                "max_tokens": 400,
                "temperature": 0,
                "messages": [{"role": "user", "content": build_prompt(task)}],
            },
        )
        latency = (time.perf_counter() - started) * 1000.0
        text = "".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")
        usage = payload.get("usage") or {}
        cost = (
            float(usage.get("input_tokens") or 0) * 0.80
            + float(usage.get("output_tokens") or 0) * 4.00
        ) / 1_000_000
        try:
            parsed = parse_model_json(text)
            result = result_from_model(task, parsed, cost, latency)
        except Exception as exc:  # noqa: BLE001
            result = VerdictResult(
                checks_passed=0,
                payout_bps=0,
                status="ERROR",
                cost_usd=cost,
                latency_ms=latency,
                rationale=f"could not parse model output: {exc}",
            )
        result.attestation = build_attestation(
            terms=task.terms,
            terms_hash=task.outside_verdict["termsHash"],
            deliverable=task.deliverable_bytes(),
            status=result.status,
            pass_mask=result.pass_mask,
            payout_bps=result.payout_bps,
            rationale=result.rationale,
            reason_code=result.reason_code,
        )
        return result

"""BYOK Anthropic Messages API judge."""

from __future__ import annotations

import time

from adapters.outside_verdict import build_attestation
from escrowbench.models import Task, VerdictResult
from evaluators.base import Evaluator
from evaluators.llm_common import (
    build_prompt,
    env_first,
    http_json,
    parse_model_json,
    resolve_max_tokens,
    result_from_model,
)

DEFAULT_ESTIMATE_USD = 0.05
DEFAULT_MODEL = "claude-haiku-4-5-20251001"

# USD per million tokens: (input, output). Public list prices.
PRICING_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5": (1.00, 5.00),
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-4-6": (3.00, 15.00),
}


class AnthropicEvaluator(Evaluator):
    name = "anthropic"
    estimated_cost_usd = DEFAULT_ESTIMATE_USD

    def evaluate(self, task: Task) -> VerdictResult:
        api_key = env_first("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY to use anthropic")
        model = env_first("ANTHROPIC_MODEL") or DEFAULT_MODEL
        max_tokens = resolve_max_tokens("ANTHROPIC_MAX_TOKENS")
        started = time.perf_counter()
        payload = http_json(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
            },
            {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [{"role": "user", "content": build_prompt(task)}],
            },
        )
        latency = (time.perf_counter() - started) * 1000.0
        _raise_for_api_error(payload)
        text = "".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")
        if not text.strip():
            raise RuntimeError("Anthropic API returned no text content")
        usage = payload.get("usage") or {}
        cost = estimate_cost_usd(model, usage)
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


def estimate_cost_usd(model: str, usage: dict) -> float:
    input_rate, output_rate = PRICING_USD_PER_MTOK.get(model, PRICING_USD_PER_MTOK[DEFAULT_MODEL])
    return (
        float(usage.get("input_tokens") or 0) * input_rate
        + float(usage.get("output_tokens") or 0) * output_rate
    ) / 1_000_000


def _raise_for_api_error(payload: dict) -> None:
    if payload.get("type") == "error" or (payload.get("error") and "content" not in payload):
        detail = payload.get("error") or payload
        raise RuntimeError(f"Anthropic API error: {detail}")

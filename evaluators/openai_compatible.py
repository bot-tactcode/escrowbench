"""BYOK OpenAI-compatible chat judge (OpenAI, OpenRouter, or any compatible base URL)."""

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

# Conservative default used only for spend-cap reservation before the call.
DEFAULT_ESTIMATE_USD = 0.05


class OpenAICompatibleEvaluator(Evaluator):
    name = "openai_compatible"
    estimated_cost_usd = DEFAULT_ESTIMATE_USD

    def evaluate(self, task: Task) -> VerdictResult:
        api_key = env_first("OPENAI_API_KEY", "OPENROUTER_API_KEY")
        if not api_key:
            raise RuntimeError("Set OPENAI_API_KEY or OPENROUTER_API_KEY to use openai_compatible")
        base = env_first("OPENAI_BASE_URL", "OPENROUTER_BASE_URL")
        if not base:
            base = "https://openrouter.ai/api/v1" if env_first("OPENROUTER_API_KEY") and not env_first("OPENAI_API_KEY") else "https://api.openai.com/v1"
        model = env_first("OPENAI_MODEL", "OPENROUTER_MODEL") or "gpt-4o-mini"
        max_tokens = resolve_max_tokens("OPENAI_MAX_TOKENS")
        started = time.perf_counter()
        payload = http_json(
            base.rstrip("/") + "/chat/completions",
            {"Authorization": f"Bearer {api_key}"},
            {
                "model": model,
                "max_tokens": max_tokens,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": "You are a careful independent evaluator."},
                    {"role": "user", "content": build_prompt(task)},
                ],
            },
        )
        latency = (time.perf_counter() - started) * 1000.0
        if payload.get("error") and "choices" not in payload:
            raise RuntimeError(f"OpenAI-compatible API error: {payload.get('error')}")
        try:
            text = payload["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(f"OpenAI-compatible API returned no message content: {payload}") from exc
        if not str(text or "").strip():
            raise RuntimeError("OpenAI-compatible API returned empty message content")
        usage = payload.get("usage") or {}
        cost = _estimate_cost(usage)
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


def _estimate_cost(usage: dict) -> float:
    prompt = float(usage.get("prompt_tokens") or 0)
    completion = float(usage.get("completion_tokens") or 0)
    # Conservative blended public-list estimate for a small judge model.
    return (prompt * 0.15 + completion * 0.60) / 1_000_000

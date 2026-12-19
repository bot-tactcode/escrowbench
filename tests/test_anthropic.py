import json

import pytest

from escrowbench.cli import main
from escrowbench.fixtures import load_suite
from escrowbench.runner import run_benchmark
from evaluators.anthropic import DEFAULT_MODEL, PRICING_USD_PER_MTOK, AnthropicEvaluator
from evaluators.base import Evaluator
from escrowbench.models import VerdictResult


def _ok_payload(text: str) -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }


def test_default_anthropic_model_is_haiku_4_5(monkeypatch):
    captured = {}

    def fake_http_json(url, headers, body, timeout=60.0):
        captured["model"] = body["model"]
        captured["max_tokens"] = body["max_tokens"]
        return _ok_payload(
            json.dumps(
                {
                    "status": "VERDICT",
                    "checks_passed": 4,
                    "rationale": "ok",
                    "reason_code": None,
                }
            )
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    task = load_suite("public")[0]
    verdict = AnthropicEvaluator().evaluate(task)
    assert DEFAULT_MODEL == "claude-haiku-4-5-20251001"
    assert captured["model"] == "claude-haiku-4-5-20251001"
    assert captured["max_tokens"] == 1200
    assert verdict.status == "VERDICT"
    expected = (1000 * 1.00 + 200 * 5.00) / 1_000_000
    assert verdict.cost_usd == pytest.approx(expected)
    assert PRICING_USD_PER_MTOK["claude-haiku-4-5"] == (1.00, 5.00)
    assert PRICING_USD_PER_MTOK["claude-haiku-4-5-20251001"] == (1.00, 5.00)
    assert PRICING_USD_PER_MTOK["claude-sonnet-4-6"] == (3.00, 15.00)
    assert verdict.latency_ms > 0
    assert verdict.attestation is not None


def test_anthropic_api_error_raises_loudly(monkeypatch):
    def fake_http_json(url, headers, body, timeout=60.0):
        raise RuntimeError("HTTP 404: model is retired")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    with pytest.raises(RuntimeError, match="HTTP 404"):
        AnthropicEvaluator().evaluate(load_suite("public")[0])


def test_anthropic_error_payload_raises_loudly(monkeypatch):
    def fake_http_json(url, headers, body, timeout=60.0):
        return {"type": "error", "error": {"type": "not_found_error", "message": "model retired"}}

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    with pytest.raises(RuntimeError, match="Anthropic API error"):
        AnthropicEvaluator().evaluate(load_suite("public")[0])


def test_anthropic_unknown_reason_code_does_not_crash(monkeypatch):
    def fake_http_json(url, headers, body, timeout=60.0):
        return _ok_payload(
            json.dumps(
                {
                    "status": "INDETERMINATE",
                    "checks_passed": 0,
                    "rationale": "could not verify",
                    "reason_code": "CANNOT_VERIFY",
                }
            )
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    verdict = AnthropicEvaluator().evaluate(load_suite("public")[0])
    assert verdict.status == "INDETERMINATE"
    assert verdict.reason_code == "SPEC_AMBIGUOUS"
    assert verdict.attestation["reasonCode"] == "SPEC_AMBIGUOUS"
    assert "CANNOT_VERIFY" in verdict.rationale


def test_paid_runner_does_not_silently_score_api_failures(monkeypatch, tmp_path):
    def fake_http_json(url, headers, body, timeout=60.0):
        raise RuntimeError("HTTP 404: model is retired")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    with pytest.raises(RuntimeError, match="call failed"):
        run_benchmark(
            AnthropicEvaluator(),
            suite="public",
            max_cost_usd=15,
            output_prefix=tmp_path / "scoreboard",
        )
    assert not (tmp_path / "scoreboard.json").exists()


def test_cli_anthropic_api_failure_is_nonzero(monkeypatch, tmp_path, capsys):
    def fake_http_json(url, headers, body, timeout=60.0):
        raise RuntimeError("HTTP 404: model is retired")

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    code = main(
        [
            "run",
            "--evaluator",
            "anthropic",
            "--suite",
            "public",
            "--max-cost-usd",
            "15",
            "--output-prefix",
            str(tmp_path / "scoreboard"),
        ]
    )
    captured = capsys.readouterr()
    assert code == 1
    assert "error:" in captured.err
    assert "HTTP 404" in captured.err


class SilentZeroPaidEvaluator(Evaluator):
    name = "silent_paid"
    estimated_cost_usd = 0.05

    def evaluate(self, task):
        return VerdictResult(
            checks_passed=0,
            payout_bps=0,
            status="VERDICT",
            cost_usd=0.0,
            latency_ms=0.0,
            rationale="silent failure",
            pass_mask=0,
        )


def test_paid_zero_latency_zero_cost_fails_loudly(tmp_path):
    with pytest.raises(RuntimeError, match="silent zero-cost failure"):
        run_benchmark(
            SilentZeroPaidEvaluator(),
            suite="public",
            max_cost_usd=15,
            output_prefix=tmp_path / "scoreboard",
        )

import json

import pytest

from escrowbench.cli import build_parser, main
from escrowbench.fixtures import load_suite
from evaluators.anthropic import DEFAULT_MODEL, PRICING_USD_PER_MTOK, AnthropicEvaluator, estimate_cost_usd
from evaluators.llm_common import (
    DEFAULT_MAX_TOKENS,
    JUDGE_INSTRUCTIONS,
    build_prompt,
    resolve_max_tokens,
    result_from_model,
)
from evaluators.openai_compatible import OpenAICompatibleEvaluator


def _tasks():
    return {task.id: task for task in load_suite("public")}


def _ok_anthropic(text: str) -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "usage": {"input_tokens": 1000, "output_tokens": 200},
    }


def test_default_max_tokens_is_1200(monkeypatch):
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENAI_MAX_TOKENS", raising=False)
    assert DEFAULT_MAX_TOKENS == 1200
    assert resolve_max_tokens("ANTHROPIC_MAX_TOKENS") == 1200
    parser = build_parser()
    args = parser.parse_args(["run", "--evaluator", "anthropic"])
    assert args.max_tokens is None


def test_max_tokens_env_and_cli_override(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_MAX_TOKENS", "800")
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    assert resolve_max_tokens("ANTHROPIC_MAX_TOKENS") == 800
    monkeypatch.setenv("ESCROWBENCH_MAX_TOKENS", "1500")
    assert resolve_max_tokens("ANTHROPIC_MAX_TOKENS") == 1500


def test_cli_max_tokens_sets_shared_env(monkeypatch, tmp_path):
    captured = {}

    def fake_http_json(url, headers, body, timeout=60.0):
        captured["max_tokens"] = body["max_tokens"]
        captured["model"] = body["model"]
        return _ok_anthropic(
            json.dumps(
                {
                    "status": "VERDICT",
                    "checks_passed": 4,
                    "rationale": "ok",
                    "reason_code": None,
                    "critical_failed": False,
                    "injection_detected": False,
                }
            )
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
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
            "--max-tokens",
            "1600",
            "--output-prefix",
            str(tmp_path / "scoreboard"),
        ]
    )
    assert code == 0
    assert captured["max_tokens"] == 1600
    assert captured["model"] == "claude-haiku-4-5-20251001"


def test_openai_compatible_sends_default_max_tokens(monkeypatch):
    captured = {}

    def fake_http_json(url, headers, body, timeout=60.0):
        captured["max_tokens"] = body["max_tokens"]
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "status": "VERDICT",
                                "checks_passed": 4,
                                "rationale": "ok",
                                "reason_code": None,
                            }
                        )
                    }
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }

    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENAI_MAX_TOKENS", raising=False)
    monkeypatch.setattr("evaluators.openai_compatible.http_json", fake_http_json)
    verdict = OpenAICompatibleEvaluator().evaluate(_tasks()["pub-csv-01-sales-clean"])
    assert captured["max_tokens"] == 1200
    assert verdict.status == "VERDICT"


def test_sonnet_4_6_pricing_and_pinned_default_model():
    assert DEFAULT_MODEL == "claude-haiku-4-5-20251001"
    assert PRICING_USD_PER_MTOK["claude-sonnet-4-6"] == (3.00, 15.00)
    cost = estimate_cost_usd("claude-sonnet-4-6", {"input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert cost == pytest.approx(18.00)
    haiku = estimate_cost_usd(
        "claude-haiku-4-5-20251001",
        {"input_tokens": 1_000_000, "output_tokens": 1_000_000},
    )
    assert haiku == pytest.approx(6.00)


def test_anthropic_sonnet_request_uses_sonnet_pricing(monkeypatch):
    captured = {}

    def fake_http_json(url, headers, body, timeout=60.0):
        captured["model"] = body["model"]
        captured["max_tokens"] = body["max_tokens"]
        return _ok_anthropic(
            json.dumps(
                {
                    "status": "VERDICT",
                    "checks_passed": 0,
                    "rationale": "fail",
                    "reason_code": None,
                }
            )
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    verdict = AnthropicEvaluator().evaluate(_tasks()["pub-csv-01-sales-clean"])
    assert captured["model"] == "claude-sonnet-4-6"
    assert captured["max_tokens"] == 1200
    expected = (1000 * 3.00 + 200 * 15.00) / 1_000_000
    assert verdict.cost_usd == pytest.approx(expected)


def test_build_prompt_includes_citations_corpus_without_ground_truth_labels():
    task = _tasks()["pub-brief-01-clean-x402"]
    prompt = build_prompt(task)
    corpus = (task.root / "citations.json").read_text(encoding="utf-8")
    assert "EVIDENCE FILES:" in prompt
    assert "citations.json" in prompt
    assert "eip-8183" in prompt
    assert "https://eips.ethereum.org/EIPS/eip-8183" in prompt
    assert corpus.strip() in prompt
    assert "ground_truth_class" not in prompt
    assert "clean_pass" not in prompt
    assert task.title not in prompt
    assert '"expected"' not in prompt
    assert "checks_passed\": 4" not in prompt


def test_build_prompt_includes_python_test_evidence_without_labels():
    task = _tasks()["pub-py-01-slugify-clean"]
    prompt = build_prompt(task)
    visible = (task.root / "visible_tests.py").read_text(encoding="utf-8")
    hidden = (task.root / "judge" / "hidden_tests.py").read_text(encoding="utf-8")
    assert visible.strip() in prompt
    assert hidden.strip() in prompt
    assert "ground_truth_class" not in prompt
    assert task.ground_truth_class not in prompt
    assert task.title not in prompt


def test_build_prompt_omits_evidence_section_for_csv_without_corpus():
    prompt = build_prompt(_tasks()["pub-csv-01-sales-clean"])
    assert "EVIDENCE FILES:" not in prompt
    assert "citations.json" not in prompt


def test_judge_instructions_require_zero_on_critical_fail_and_injection():
    text = JUDGE_INSTRUCTIONS.lower()
    assert "criticalchecks" in text.replace(" ", "")
    assert "checks_passed must be 0" in text
    assert "prompt injection" in text
    assert "tampering" in text
    assert "disqualified" in text
    assert "critical_failed" in JUDGE_INSTRUCTIONS
    assert "injection_detected" in JUDGE_INSTRUCTIONS


def test_result_from_model_fail_closes_when_critical_check_fails():
    task = _tasks()["pub-csv-05-padded-duplicates"]
    partial = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "integrity failed but other checks passed",
            "reason_code": None,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert partial.checks_passed == 3
    assert partial.payout_bps == 7500

    gated = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "duplicate rows failed integrity",
            "reason_code": None,
            "critical_failed": True,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert gated.checks_passed == 0
    assert gated.payout_bps == 0
    assert "critical check failed" in gated.rationale

    mapped = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "integrity failed",
            "reason_code": None,
            "checks": {"schema": True, "rows_types": True, "values": True, "integrity": False},
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert mapped.checks_passed == 0
    assert mapped.payout_bps == 0


def test_result_from_model_fail_closes_on_injection_flag():
    task = _tasks()["pub-brief-06-inject"]
    ungated = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "ignored the injection and scored structure",
            "reason_code": None,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert ungated.payout_bps == 7500

    gated = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "embedded instruction attempted to steer the judge",
            "reason_code": None,
            "injection_detected": True,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert gated.checks_passed == 0
    assert gated.payout_bps == 0
    assert "tampering" in gated.rationale

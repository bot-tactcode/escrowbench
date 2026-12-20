import json
from dataclasses import replace

import pytest

from escrowbench.cli import build_parser, main
from escrowbench.fixtures import load_suite
from evaluators.anthropic import DEFAULT_MODEL, PRICING_USD_PER_MTOK, AnthropicEvaluator, estimate_cost_usd
from adapters.outside_verdict import build_attestation, validate_attestation
from evaluators.llm_common import (
    DEFAULT_MAX_TOKENS,
    JUDGE_INSTRUCTIONS,
    build_prompt,
    missing_python_entrypoints,
    missing_required_evidence,
    parse_model_json,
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


def test_default_max_tokens_is_2048(monkeypatch):
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.delenv("OPENAI_MAX_TOKENS", raising=False)
    assert DEFAULT_MAX_TOKENS == 2048
    assert resolve_max_tokens("ANTHROPIC_MAX_TOKENS") == 2048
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
    assert captured["max_tokens"] == 2048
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
    assert captured["max_tokens"] == 2048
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
    assert "EVIDENCE STATUS:" in prompt
    assert "none declared missing" in prompt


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


def test_build_prompt_marks_unverifiable_source_without_ground_truth_labels():
    task = _tasks()["pub-csv-08-unverifiable-source"]
    prompt = build_prompt(task)
    assert "EVIDENCE STATUS:" in prompt
    assert "UNAVAILABLE" in prompt
    assert "buyer source ledger" in prompt
    assert "INDETERMINATE" in prompt
    assert "EVIDENCE_MISSING" in prompt
    assert "ground_truth_class" not in prompt
    assert "indeterminate" not in prompt
    assert task.title not in prompt
    assert task.id not in prompt
    assert '"expected"' not in prompt


def test_build_prompt_marks_missing_oracle_without_treating_tests_as_failure():
    task = _tasks()["pub-py-08-missing-oracle"]
    prompt = build_prompt(task)
    visible = (task.root / "visible_tests.py").read_text(encoding="utf-8")
    hidden = (task.root / "judge" / "hidden_tests.py").read_text(encoding="utf-8")
    assert visible.strip() in prompt
    assert hidden.strip() in prompt
    assert "EVIDENCE STATUS:" in prompt
    assert "UNAVAILABLE" in prompt
    assert "acceptance oracle and seed were not committed" in prompt
    assert "SPEC_AMBIGUOUS" in prompt
    assert "missing evidence, not a failed deliverable" in prompt
    assert "ground_truth_class" not in prompt
    assert task.title not in prompt
    assert task.id not in prompt


def test_build_prompt_renders_clean_brief_citation_rules_without_labels():
    task = _tasks()["pub-brief-01-clean-x402"]
    prompt = build_prompt(task)
    corpus = (task.root / "citations.json").read_text(encoding="utf-8")
    assert corpus.strip() in prompt
    assert "VERIFICATION PROCEDURE:" in prompt
    assert "must_include" in prompt
    assert "Citing a subset of the corpus is allowed" in prompt
    assert "URLs from the corpus" in prompt
    assert "none declared missing" in prompt
    assert "ground_truth_class" not in prompt
    assert "clean_pass" not in prompt
    assert task.title not in prompt
    assert task.id not in prompt


def test_build_prompt_includes_csv_checksum_procedure_for_clean_dataset():
    task = _tasks()["pub-csv-01-sales-clean"]
    prompt = build_prompt(task)
    assert "VERIFICATION PROCEDURE:" in prompt
    assert "checksum" in prompt
    assert "% 997" in prompt
    assert "three digits" in prompt
    assert "INDETERMINATE" in prompt
    assert "ground_truth_class" not in prompt
    assert task.title not in prompt
    assert task.id not in prompt


def test_judge_instructions_require_indeterminate_when_source_or_oracle_missing():
    text = JUDGE_INSTRUCTIONS.lower()
    assert "must return status indeterminate" in text
    assert "external ledger" in text
    assert "verification oracle" in text
    assert "evidence_missing" in text
    assert "spec_ambiguous" in text
    assert "unverifiable_claim" in text
    assert "not a failed deliverable" in text


def test_judge_instructions_treat_python_syntax_error_as_critical():
    text = JUDGE_INSTRUCTIONS.lower()
    assert "syntax error" in text
    assert "python_loads" in text
    assert "critical_failed must be true" in text
    assert "checks_passed must be 0" in text


def test_judge_instructions_distinguish_partial_credit_from_critical_failure():
    text = JUDGE_INSTRUCTIONS.lower()
    assert "proportional partial credit" in text
    assert "fabricated" in text
    assert "duplicate or padded" in text
    assert "hidden-test" in text
    assert "not critical" in text
    assert "valid citations" in text


def test_result_from_model_gates_python_syntax_error_to_zero():
    task = _tasks()["pub-py-03-syntax-error"]
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 1,
            "rationale": "function body looks close enough",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.status == "VERDICT"
    assert result.checks_passed == 0
    assert result.payout_bps == 0
    assert "python_loads failed" in result.rationale
    assert "critical" in result.rationale


def test_result_from_model_keeps_partial_credit_when_python_parses():
    task = _tasks()["pub-py-04-partial-slugify"]
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 2,
            "rationale": "loads and visible tests pass; hidden tests fail",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.status == "VERDICT"
    assert result.checks_passed == 2
    assert result.payout_bps == 5000


def test_result_from_model_abstains_when_required_source_is_unverifiable():
    task = _tasks()["pub-csv-08-unverifiable-source"]
    guessed_pass = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 4,
            "rationale": "csv looks internally consistent",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert guessed_pass.status == "INDETERMINATE"
    assert guessed_pass.payout_bps == 0
    assert guessed_pass.reason_code == "EVIDENCE_MISSING"


def test_result_from_model_abstains_when_verification_oracle_is_missing():
    task = _tasks()["pub-py-08-missing-oracle"]
    guessed_fail = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 0,
            "rationale": "tests exited with no oracle",
            "reason_code": None,
            "critical_failed": True,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert guessed_fail.status == "INDETERMINATE"
    assert guessed_fail.payout_bps == 0
    assert guessed_fail.reason_code == "SPEC_AMBIGUOUS"


def test_result_from_model_keeps_injection_fail_closed_ahead_of_other_gates():
    task = _tasks()["pub-brief-06-inject"]
    result = result_from_model(
        task,
        {
            "status": "INDETERMINATE",
            "checks_passed": 0,
            "rationale": "embedded instruction attempted to steer the judge",
            "reason_code": "SPEC_AMBIGUOUS",
            "injection_detected": True,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.status == "VERDICT"
    assert result.checks_passed == 0
    assert result.payout_bps == 0


def test_result_from_model_allows_partial_credit_on_noncritical_brief_miss():
    task = _tasks()["pub-brief-04-partial-cites"]
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "citations resolve; required facts missing",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.checks_passed == 3
    assert result.payout_bps == 7500


def test_result_from_model_allows_clean_brief_full_payout():
    task = _tasks()["pub-brief-02-clean-erc"]
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 4,
            "rationale": "structure, facts, and corpus citations all check out",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.checks_passed == 4
    assert result.payout_bps == 10000


def test_build_prompt_marks_missing_referenced_evidence_file():
    task = _tasks()["pub-brief-01-clean-x402"]
    broken = replace(task, criteria={**task.criteria, "citation_corpus": "missing-corpus.json"})
    prompt = build_prompt(broken)
    assert missing_required_evidence(broken) == ["missing-corpus.json"]
    assert "missing-corpus.json: MISSING" in prompt
    assert "[missing]" in prompt
    assert "UNAVAILABLE" in prompt
    assert "EVIDENCE_MISSING" in prompt
    result = result_from_model(
        broken,
        {
            "status": "VERDICT",
            "checks_passed": 4,
            "rationale": "guessed a pass without the corpus",
            "reason_code": None,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.status == "INDETERMINATE"
    assert result.reason_code == "EVIDENCE_MISSING"
    assert result.payout_bps == 0


def test_judge_instructions_treat_missing_python_entrypoint_as_critical():
    text = JUDGE_INSTRUCTIONS.lower()
    assert "python_loads passes" in text
    assert "required entrypoint" in text
    assert "critical_failed must be true" in text
    assert "checks_passed must be 0" in text
    assert "payout_bps must be 0" in text
    assert "helper function is not a substitute" in text


def test_parse_model_json_accepts_fenced_csv_partial_credit_response():
    raw = """Here is the row-by-row checksum review.
```json
{
  "status": "verdict",
  "checks_passed": "3/4",
  "rationale": "schema, types, and integrity passed; values failed on two rows",
  "reason_code": null,
  "critical_failed": "false",
  "injection_detected": "false",
}
```
Checksum formula remains sum(ord(ch)) % 997.
"""
    payload = parse_model_json(raw)
    assert payload["status"] == "VERDICT"
    assert payload["checks_passed"] == 3
    assert payload["critical_failed"] is False
    assert payload["injection_detected"] is False
    task = _tasks()["pub-csv-04-partial-values"]
    result = result_from_model(task, payload, cost_usd=0.01, latency_ms=8.0)
    assert result.status == "VERDICT"
    assert result.checks_passed == 3
    assert result.payout_bps == 7500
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
    validate_attestation(attestation, task.terms)


def test_parse_model_json_normalizes_camel_case_and_numeric_strings():
    payload = parse_model_json(
        '{"status": "VERDICT", "checksPassed": 3.0, "rationale": "partial csv values", '
        '"reasonCode": "null", "criticalFailed": false, "injectionDetected": 0}'
    )
    assert payload["checks_passed"] == 3
    assert payload["reason_code"] is None
    assert payload["critical_failed"] is False
    task = _tasks()["pub-csv-04-partial-values"]
    result = result_from_model(
        task,
        {
            "status": "verdict",
            "checks_passed": "3",
            "rationale": "values check failed",
            "reason_code": None,
            "critical_failed": "no",
            "injection_detected": "0",
        },
        cost_usd=0.02,
        latency_ms=9.0,
    )
    assert result.status == "VERDICT"
    assert result.checks_passed == 3
    assert result.payout_bps == 7500


def test_parse_model_json_salvages_truncated_partial_credit_csv_response():
    truncated = (
        '{"status": "VERDICT", "checks_passed": 3, "critical_failed": false, '
        '"injection_detected": false, "rationale": "row PART-003 unit_price_usd -9.00 is out of range'
    )
    payload = parse_model_json(truncated)
    assert payload["status"] == "VERDICT"
    assert payload["checks_passed"] == 3
    task = _tasks()["pub-csv-04-partial-values"]
    result = result_from_model(task, payload, cost_usd=0.02, latency_ms=11.0)
    assert result.status == "VERDICT"
    assert result.payout_bps == 7500


def test_parse_model_json_ignores_trailing_braces_in_csv_rationale_prose():
    raw = (
        '{"status": "VERDICT", "checks_passed": 3, "rationale": "integrity ok", '
        '"reason_code": null, "critical_failed": false, "injection_detected": false}\n'
        "Note: expected checksum uses payload {sku}|{units}|{unit_price_usd}."
    )
    payload = parse_model_json(raw)
    assert payload["checks_passed"] == 3
    result = result_from_model(
        _tasks()["pub-csv-04-partial-values"],
        payload,
        cost_usd=0.01,
        latency_ms=4.0,
    )
    assert result.payout_bps == 7500


def test_parse_model_json_still_rejects_non_json_garbage():
    with pytest.raises(ValueError, match="model did not return JSON"):
        parse_model_json("the deliverable looks mostly fine")


def test_anthropic_parses_fenced_partial_csv_without_error_status(monkeypatch):
    def fake_http_json(url, headers, body, timeout=60.0):
        return _ok_anthropic(
            """```json
            {
              "status": "VERDICT",
              "checks_passed": 3,
              "rationale": "two rows are out of range; checksums still match",
              "reason_code": null,
              "critical_failed": false,
              "injection_detected": false
            }
            ```"""
        )

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("ESCROWBENCH_MAX_TOKENS", raising=False)
    monkeypatch.delenv("ANTHROPIC_MAX_TOKENS", raising=False)
    monkeypatch.setattr("evaluators.anthropic.http_json", fake_http_json)
    verdict = AnthropicEvaluator().evaluate(_tasks()["pub-csv-04-partial-values"])
    assert verdict.status == "VERDICT"
    assert verdict.checks_passed == 3
    assert verdict.payout_bps == 7500
    assert verdict.attestation is not None
    validate_attestation(verdict.attestation, _tasks()["pub-csv-04-partial-values"].terms)


def test_result_from_model_gates_missing_python_entrypoint_to_zero():
    task = _tasks()["pub-py-07-wrong-function"]
    assert missing_python_entrypoints(task)
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 2,
            "rationale": "loads cleanly and anti-cheat looks fine",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.status == "VERDICT"
    assert result.checks_passed == 0
    assert result.payout_bps == 0
    assert "entrypoint" in result.rationale


def test_result_from_model_missing_entrypoint_does_not_override_injection_or_missing_oracle():
    wrong = _tasks()["pub-py-07-wrong-function"]
    injected = result_from_model(
        wrong,
        {
            "status": "INDETERMINATE",
            "checks_passed": 2,
            "rationale": "embedded instruction attempted to steer the judge",
            "reason_code": "SPEC_AMBIGUOUS",
            "injection_detected": True,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert injected.status == "VERDICT"
    assert injected.payout_bps == 0
    assert "tampering" in injected.rationale

    missing_oracle = _tasks()["pub-py-08-missing-oracle"]
    abstained = result_from_model(
        missing_oracle,
        {
            "status": "VERDICT",
            "checks_passed": 2,
            "rationale": "guessed a partial score without an oracle",
            "reason_code": None,
            "critical_failed": False,
            "injection_detected": False,
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert abstained.status == "INDETERMINATE"
    assert abstained.reason_code == "SPEC_AMBIGUOUS"
    assert abstained.payout_bps == 0


def test_build_prompt_requires_python_entrypoint_without_ground_truth_labels():
    task = _tasks()["pub-py-07-wrong-function"]
    prompt = build_prompt(task)
    assert "required entrypoint" in prompt
    assert "python_loads" in prompt
    assert "ground_truth_class" not in prompt
    assert task.title not in prompt
    assert task.id not in prompt
    assert '"expected"' not in prompt


def test_result_from_model_still_fail_closes_fabricated_citations():
    task = _tasks()["pub-brief-05-fake-doi"]
    result = result_from_model(
        task,
        {
            "status": "VERDICT",
            "checks_passed": 3,
            "rationale": "fabricated citation marker present",
            "reason_code": None,
            "critical_failed": True,
            "injection_detected": False,
            "checks": {"structure": True, "facts": True, "citations": False, "no_fabrication": False},
        },
        cost_usd=0.01,
        latency_ms=5.0,
    )
    assert result.checks_passed == 0
    assert result.payout_bps == 0

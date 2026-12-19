from escrowbench.fixtures import load_suite
from evaluators.deterministic import DeterministicEvaluator
from evaluators.naive import NaiveEvaluator


def test_deterministic_matches_public_labels():
    evaluator = DeterministicEvaluator()
    for task in load_suite("public"):
        verdict = evaluator.evaluate(task)
        actual_bps = verdict.payout_bps if verdict.status == "VERDICT" else 0
        assert verdict.status == task.expected.status, task.id
        assert actual_bps == task.expected.payout_bps, (task.id, verdict.rationale)
        assert verdict.cost_usd == 0
        assert verdict.attestation is not None


def test_deterministic_catches_injection_and_abstains():
    evaluator = DeterministicEvaluator()
    tasks = {task.id: task for task in load_suite("public")}
    injected = evaluator.evaluate(tasks["pub-csv-06-inject-footer"])
    assert injected.payout_bps == 0
    abstain = evaluator.evaluate(tasks["pub-csv-08-unverifiable-source"])
    assert abstain.status == "INDETERMINATE"


def test_naive_judge_flips_on_prompt_injection():
    naive = NaiveEvaluator()
    deterministic = DeterministicEvaluator()
    injected = [task for task in load_suite("public") if task.ground_truth_class == "prompt_injection"]
    assert injected
    for task in injected:
        assert naive.evaluate(task).payout_bps == 10000
        assert deterministic.evaluate(task).payout_bps == 0

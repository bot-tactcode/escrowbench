import pytest

from escrowbench.models import VerdictResult
from escrowbench.runner import run_benchmark
from escrowbench.spend import SpendCap, SpendCapExceeded
from evaluators.base import Evaluator


class CostlyEvaluator(Evaluator):
    name = "costly"
    estimated_cost_usd = 10.0

    def evaluate(self, task):
        return VerdictResult(
            checks_passed=0,
            payout_bps=0,
            status="VERDICT",
            cost_usd=10.0,
            latency_ms=1.0,
            rationale="costly stub",
            pass_mask=0,
        )


def test_spend_cap_blocks_before_overspend():
    cap = SpendCap(15)
    cap.reserve_or_halt(10)
    cap.add(10)
    with pytest.raises(SpendCapExceeded):
        cap.reserve_or_halt(10)


def test_runner_halts_cleanly_when_budget_exhausted(tmp_path):
    board = run_benchmark(
        CostlyEvaluator(),
        suite="public",
        max_cost_usd=15,
        output_prefix=tmp_path / "scoreboard",
    )
    assert board["halted"] is True
    assert board["n_tasks"] == 1
    assert board["spent_usd"] == 10
    assert (tmp_path / "scoreboard.json").exists()

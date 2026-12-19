"""Benchmark runner with a hard spend cap."""

from __future__ import annotations

import json
from pathlib import Path

from adapters.outside_verdict import validate_attestation
from escrowbench.fixtures import load_suite
from escrowbench.models import TaskScore, VerdictResult
from escrowbench.scoring import aggregate, render_markdown, score_task
from escrowbench.spend import SpendCap, SpendCapExceeded
from evaluators.base import Evaluator

ROOT = Path(__file__).resolve().parent.parent


def run_benchmark(
    evaluator: Evaluator,
    *,
    suite: str = "public",
    max_cost_usd: float = 15.0,
    output_prefix: str | Path = "results/scoreboard",
) -> dict:
    tasks = load_suite(suite)
    cap = SpendCap(max_cost_usd)
    scores: list[TaskScore] = []
    halted = False
    halt_reason = None

    for task in tasks:
        try:
            cap.reserve_or_halt(evaluator.estimated_cost_usd)
        except SpendCapExceeded as exc:
            halted = True
            halt_reason = str(exc)
            break
        paid = evaluator.estimated_cost_usd > 0
        try:
            verdict = evaluator.evaluate(task)
        except Exception as exc:  # noqa: BLE001
            if paid:
                raise RuntimeError(
                    f"{evaluator.name} call failed on task {task.id}: {exc}"
                ) from exc
            verdict = VerdictResult(
                checks_passed=0,
                payout_bps=0,
                status="ERROR",
                cost_usd=0.0,
                latency_ms=0.0,
                rationale=f"evaluator raised: {exc}",
            )
        if paid and _looks_like_silent_api_failure(verdict):
            raise RuntimeError(
                f"{evaluator.name} returned a silent zero-cost failure on task {task.id}: "
                f"status={verdict.status} latency_ms={verdict.latency_ms} cost_usd={verdict.cost_usd} "
                f"rationale={verdict.rationale}"
            )
        cap.add(verdict.cost_usd)
        if verdict.attestation is not None:
            validate_attestation(verdict.attestation, task.terms)
        scores.append(score_task(task, verdict))

    board = aggregate(
        scores,
        evaluator=evaluator.name,
        suite=suite,
        halted=halted,
        halt_reason=halt_reason,
    )
    board["spent_usd"] = round(cap.spent_usd, 8)
    board["max_cost_usd"] = max_cost_usd
    paid = evaluator.estimated_cost_usd > 0
    if paid and scores and board.get("error_count", 0) == len(scores):
        raise RuntimeError(
            f"{evaluator.name} produced ERROR on every scored task; refusing a $0 scorecard"
        )
    if paid and scores and all(item.cost_usd == 0.0 and item.latency_ms == 0.0 for item in scores):
        raise RuntimeError(
            f"{evaluator.name} returned zero latency and zero cost on every scored task; "
            "refusing a silent $0 scorecard"
        )
    write_scoreboard(board, output_prefix)
    return board


def _looks_like_silent_api_failure(verdict: VerdictResult) -> bool:
    return verdict.latency_ms == 0.0 and verdict.cost_usd == 0.0


def write_scoreboard(board: dict, output_prefix: str | Path) -> None:
    prefix = Path(output_prefix)
    if not prefix.is_absolute():
        prefix = ROOT / prefix
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json") if prefix.suffix != ".json" else prefix
    if prefix.suffix == ".json":
        md_path = prefix.with_suffix(".md")
        json_path = prefix
    else:
        md_path = Path(str(prefix) + ".md")
        json_path = Path(str(prefix) + ".json")
    json_path.write_text(json.dumps(board, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(board), encoding="utf-8")

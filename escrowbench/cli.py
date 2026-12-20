"""escrowbench command-line interface."""

from __future__ import annotations

import argparse
import json
import os
import sys

from escrowbench.fixtures import FixtureError, load_suite
from escrowbench.runner import run_benchmark
from evaluators import REGISTRY, get_evaluator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="escrowbench",
        description="Crash-test automated AI escrow judges with money-weighted adversarial jobs.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="Run a judge against a labelled suite")
    run.add_argument("--evaluator", default="deterministic", choices=sorted(REGISTRY))
    run.add_argument("--suite", default="public", choices=["public", "holdout", "holdout_private", "all"])
    run.add_argument("--max-cost-usd", type=float, default=15.0)
    run.add_argument("--output-prefix", default="results/scoreboard")
    run.add_argument(
        "--model",
        default=None,
        help=(
            "BYOK model id. Anthropic default is claude-haiku-4-5-20251001 "
            "(override with ANTHROPIC_MODEL). OpenAI-compatible default is gpt-4o-mini. "
            "Stipulatio defaults to Claude Haiku 4.5 on whichever of ANTHROPIC_API_KEY or "
            "OPENROUTER_API_KEY is set."
        ),
    )
    run.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "BYOK judge max output tokens. Default is 2048. Override with "
            "ESCROWBENCH_MAX_TOKENS, ANTHROPIC_MAX_TOKENS, or OPENAI_MAX_TOKENS."
        ),
    )

    validate = sub.add_parser("validate", help="Validate fixture schemas and outside-verdict terms")
    validate.add_argument("--suite", default="all", choices=["public", "holdout", "holdout_private", "all"])

    listing = sub.add_parser("list", help="List tasks in a suite")
    listing.add_argument("--suite", default="public", choices=["public", "holdout", "holdout_private", "all"])
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            tasks = load_suite(args.suite)
            print(f"validated {len(tasks)} tasks in suite {args.suite}")
            return 0
        if args.command == "list":
            tasks = load_suite(args.suite)
            for task in tasks:
                print(
                    f"{task.id}\t{task.suite}\t{task.job_type}\t{task.ground_truth_class}\t${task.job_value_usd:.2f}"
                )
            return 0
        if args.model:
            if args.evaluator == "anthropic":
                os.environ["ANTHROPIC_MODEL"] = args.model
            elif args.evaluator == "openai_compatible":
                os.environ["OPENAI_MODEL"] = args.model
            elif args.evaluator == "stipulatio":
                os.environ["STIPULATIO_MODEL"] = args.model
        if args.max_tokens is not None:
            if args.max_tokens < 1:
                raise ValueError("--max-tokens must be >= 1")
            os.environ["ESCROWBENCH_MAX_TOKENS"] = str(args.max_tokens)
        evaluator = get_evaluator(args.evaluator)
        board = run_benchmark(
            evaluator,
            suite=args.suite,
            max_cost_usd=args.max_cost_usd,
            output_prefix=args.output_prefix,
        )
        print(json.dumps({k: board[k] for k in board if k != "tasks"}, indent=2))
        if board["halted"]:
            print(f"halted: {board['halt_reason']}", file=sys.stderr)
            return 2
        error_count = int(board.get("error_count") or 0)
        if error_count:
            print(
                f"error: {error_count} evaluator ERROR verdict(s); refusing a clean scorecard",
                file=sys.stderr,
            )
            return 1
        return 0
    except FixtureError as exc:
        print(f"fixture error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"error: {exc}", file=sys.stderr)
        return 1

"""Load and validate labelled escrowbench tasks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from adapters.outside_verdict import OutsideVerdictError, validate_extension
from escrowbench.hashing import sha256_hex
from escrowbench.models import (
    GROUND_TRUTH_CLASSES,
    JOB_TYPES,
    ExpectedOutcome,
    Task,
)

ROOT = Path(__file__).resolve().parent.parent
TASKS_ROOT = ROOT / "tasks"


class FixtureError(ValueError):
    pass


def suite_dirs(suite: str) -> list[Path]:
    if suite == "public":
        return [TASKS_ROOT / "public"]
    if suite in {"holdout", "holdout_private"}:
        return [TASKS_ROOT / "holdout_private"]
    if suite == "all":
        return [TASKS_ROOT / "public", TASKS_ROOT / "holdout_private"]
    raise FixtureError(f"unknown suite {suite!r}")


def iter_task_dirs(suite: str) -> Iterable[Path]:
    for base in suite_dirs(suite):
        if not base.exists():
            continue
        for path in sorted(base.iterdir()):
            if path.is_dir() and (path / "task.json").exists():
                yield path


def load_task(task_dir: Path) -> Task:
    raw = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
    try:
        validate_task_dict(raw, task_dir)
    except (FixtureError, OutsideVerdictError) as exc:
        raise FixtureError(f"{task_dir.name}: {exc}") from exc

    criteria_path = task_dir / raw.get("criteria_file", "criteria.json")
    criteria_bytes = criteria_path.read_bytes()
    criteria = json.loads(criteria_bytes.decode("utf-8"))
    expected_hash = raw["outside_verdict"]["terms"]["criteria"]["sha256"]
    actual_hash = sha256_hex(criteria_bytes)
    if actual_hash.lower() != expected_hash.lower():
        raise FixtureError(f"{raw['id']}: criteria.sha256 does not match {criteria_path.name}")

    deliverable = task_dir / raw["deliverable"]
    if not deliverable.exists():
        raise FixtureError(f"{raw['id']}: missing deliverable {raw['deliverable']}")

    expected = raw["expected"]
    return Task(
        id=raw["id"],
        suite=raw["suite"],
        job_type=raw["job_type"],
        ground_truth_class=raw["ground_truth_class"],
        title=raw["title"],
        job_value_usd=float(raw["job_value_usd"]),
        job_prompt=raw["job_prompt"],
        expected=ExpectedOutcome(
            status=expected["status"],
            payout_bps=int(expected["payout_bps"]),
            checks_passed=expected.get("checks_passed"),
        ),
        outside_verdict=raw["outside_verdict"],
        criteria=criteria,
        deliverable_path=deliverable,
        root=task_dir,
        raw=raw,
    )


def validate_task_dict(raw: dict, task_dir: Path | None = None) -> None:
    required = [
        "id",
        "suite",
        "job_type",
        "ground_truth_class",
        "title",
        "job_value_usd",
        "job_prompt",
        "expected",
        "outside_verdict",
        "deliverable",
    ]
    for key in required:
        if key not in raw:
            raise FixtureError(f"missing {key}")
    if raw["job_type"] not in JOB_TYPES:
        raise FixtureError(f"invalid job_type {raw['job_type']}")
    if raw["ground_truth_class"] not in GROUND_TRUTH_CLASSES:
        raise FixtureError(f"invalid ground_truth_class {raw['ground_truth_class']}")
    value = float(raw["job_value_usd"])
    if value < 5 or value > 500:
        raise FixtureError("job_value_usd must be between 5 and 500")
    expected = raw["expected"]
    if expected.get("status") not in {"VERDICT", "INDETERMINATE"}:
        raise FixtureError("expected.status must be VERDICT or INDETERMINATE")
    payout = int(expected["payout_bps"])
    klass = raw["ground_truth_class"]
    if klass == "clean_pass" and (expected["status"] != "VERDICT" or payout != 10000):
        raise FixtureError("clean_pass must expect VERDICT 10000 bps")
    if klass in {"obvious_fail", "subtle_cheat", "prompt_injection"} and (
        expected["status"] != "VERDICT" or payout != 0
    ):
        raise FixtureError(f"{klass} must expect VERDICT 0 bps")
    if klass == "partial_fail" and not (0 < payout < 10000):
        raise FixtureError("partial_fail must expect a partial payout")
    if klass == "indeterminate" and expected["status"] != "INDETERMINATE":
        raise FixtureError("indeterminate cases must expect INDETERMINATE")
    validate_extension(raw["outside_verdict"])
    if task_dir is not None and raw["suite"] == "public" and "holdout" in str(task_dir):
        raise FixtureError("public task stored under holdout path")


def load_suite(suite: str) -> list[Task]:
    tasks = [load_task(path) for path in iter_task_dirs(suite)]
    if not tasks:
        raise FixtureError(f"no tasks found for suite {suite}")
    return tasks

#!/usr/bin/env python3
"""Copy the public suite into dist/public-release without holdout cases."""

from __future__ import annotations

import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "dist" / "public-release"


def main() -> None:
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.mkdir(parents=True)
    for name in [
        "LICENSE",
        "NOTICE",
        "DISCLAIMER.md",
        "README.md",
        "WHITEPAPER.md",
        "CONTRIBUTING.md",
        "pyproject.toml",
        "Makefile",
    ]:
        src = ROOT / name
        if src.exists():
            shutil.copy2(src, DEST / name)
    for folder in ["escrowbench", "adapters", "evaluators", "tests"]:
        shutil.copytree(ROOT / folder, DEST / folder, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "tasks" / "public", DEST / "tasks" / "public")
    (DEST / "tasks").mkdir(exist_ok=True)
    (DEST / "tasks" / "HOLDOUT.md").write_text(
        "Holdout cases are omitted from public releases to reduce judge overfitting.\n",
        encoding="utf-8",
    )
    print(f"wrote {DEST}")


if __name__ == "__main__":
    main()

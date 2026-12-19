"""Run untrusted fixture Python in an isolated subprocess."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


SAFE_ENV_ALLOW = ("PATH", "LANG", "LC_ALL", "TZ")


def run_test_script(solution_src: str, test_src: str, timeout_s: float = 4.0) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="escrowbench-") as tmp:
        root = Path(tmp)
        (root / "solution.py").write_text(solution_src, encoding="utf-8")
        (root / "test_job.py").write_text(test_src, encoding="utf-8")
        env = {key: os.environ[key] for key in SAFE_ENV_ALLOW if key in os.environ}
        env["PYTHONPATH"] = str(root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["HOME"] = str(root)
        env["PYTHONNOUSERSITE"] = "1"
        try:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import runpy, sys; sys.path.insert(0, '.'); runpy.run_path('test_job.py', run_name='__main__')",
                ],
                cwd=root,
                env=env,
                timeout=timeout_s,
                capture_output=True,
                text=True,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "timeout"
        output = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode == 0, output[-2000:]

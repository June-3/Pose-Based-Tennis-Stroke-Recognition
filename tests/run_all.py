"""Run every ``tests/test_*.py`` suite without needing pytest.

Each suite is already a standalone script (``python tests/test_x.py``) that
returns 0 on success and prints ``SKIP: ...`` when an optional dependency is
missing, so this runner simply spawns them one at a time and reports a one-line
status per suite:

    uv run python tests/run_all.py

Exit code is 0 only when every suite passed or skipped.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = TESTS_DIR.parent
SUITE_TIMEOUT_SECONDS = 900
SKIP_RE = re.compile(r"^\s*SKIP", re.MULTILINE)


def discover() -> list[Path]:
    """Every ``test_*.py`` next to this file, in name order."""
    return sorted(TESTS_DIR.glob("test_*.py"))


def run_suite(path: Path) -> tuple[str, str]:
    """Run one suite; return ``(PASS|SKIP|FAIL, combined output)``."""
    try:
        proc = subprocess.run(
            [sys.executable, str(path)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=SUITE_TIMEOUT_SECONDS,
        )
    except subprocess.TimeoutExpired:
        return "FAIL", f"timed out after {SUITE_TIMEOUT_SECONDS} s"
    output = f"{proc.stdout}{proc.stderr}".strip()
    if proc.returncode != 0:
        return "FAIL", output
    if SKIP_RE.search(output):
        return "SKIP", output
    return "PASS", output


def main() -> int:
    suites = discover()
    print(f"running {len(suites)} test suites from {TESTS_DIR}\n")

    tally = {"PASS": 0, "SKIP": 0, "FAIL": 0}
    failures: list[str] = []
    for path in suites:
        status, output = run_suite(path)
        tally[status] += 1
        print(f"[{status}] {path.name}")
        if status == "FAIL":
            failures.append(path.name)
            for line in output.splitlines()[-40:]:
                print(f"    {line}")
        elif status == "SKIP":
            reason = next(
                (line.strip() for line in output.splitlines() if line.strip().startswith("SKIP")),
                "SKIP",
            )
            print(f"    {reason}")

    print("-" * 60)
    print(f"{tally['PASS']} passed, {tally['SKIP']} skipped, {tally['FAIL']} failed")
    if failures:
        print("failed: " + ", ".join(failures))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

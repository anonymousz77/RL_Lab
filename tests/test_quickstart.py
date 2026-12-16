"""The README's quick start learns (``-m slow``, about 4 minutes on a laptop CPU).

The test runs the quick-start training command exactly as the README prints it and checks the
threshold the README states for it.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path

import pytest

from rl_lab.cli import main
from tests.conftest import REPO

THRESHOLD = 0.6  # "ends above 0.6" in the README's quick start


def quickstart_command() -> list[str]:
    """The ``rl-lab train`` line of the README's quick start, without ``uv run``."""
    section = (REPO / "README.md").read_text(encoding="utf-8").split("## Quick start", 1)[1]
    section = section.split("\n## ", 1)[0]
    lines = [ln for ln in section.splitlines() if ln.startswith("uv run rl-lab train ")]
    assert len(lines) >= 1, "the quick start has no rl-lab train command"
    return shlex.split(lines[0])[3:]  # drop "uv run rl-lab"


def test_readme_states_the_threshold_it_is_tested_against() -> None:
    section = (REPO / "README.md").read_text(encoding="utf-8").split("## Quick start", 1)[1]
    assert f"above {THRESHOLD}" in section.split("\n## ", 1)[0]


@pytest.mark.slow
@pytest.mark.timeout(1800)
def test_quickstart_reaches_its_stated_success(tmp_path: Path) -> None:
    args = quickstart_command()
    assert args[:3] == ["train", "--config", "configs/methods/teacher_oracle.yaml"]
    args[2] = str(REPO / args[2])
    assert main([*args, "--run-dir", str(tmp_path / "run")]) == 0
    final = json.loads((tmp_path / "run" / "eval_final.json").read_text(encoding="utf-8"))
    success = final["stochastic"]["success"]
    print(f"\nquick start: sampled success {success:.3f}, greedy {final['greedy']['success']:.3f}")
    assert final["teacher"] == "off" and final["episodes"] == 256
    assert success > THRESHOLD

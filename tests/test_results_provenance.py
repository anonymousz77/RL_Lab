"""The committed runs match the sweep files at this commit.

Every run under results/runs must be one a sweep file defines, with a stored configuration
that hashes to what that sweep produces now. A config change that would make the committed
results unreproducible from the sweep files fails here.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rl_lab.config import stored_config_hash
from rl_lab.runner.sweep import load_sweep

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "runs"
SWEEPS = ("main", "ablations", "baselines")


def committed_runs() -> set[str]:
    return {
        p.parent.relative_to(RESULTS).as_posix() for p in RESULTS.glob("*/*/*/s*/manifest.json")
    }


@pytest.mark.skipif(not RESULTS.is_dir(), reason="no committed results")
def test_committed_runs_are_exactly_the_sweeps() -> None:
    defined = {
        spec.run_id
        for name in SWEEPS
        for spec in load_sweep(ROOT / "configs" / "sweeps" / f"{name}.yaml")[1]
    }
    assert committed_runs() == defined


@pytest.mark.skipif(not RESULTS.is_dir(), reason="no committed results")
@pytest.mark.parametrize("sweep", SWEEPS)
def test_committed_configs_match_the_sweep_files(sweep: str) -> None:
    _, specs = load_sweep(ROOT / "configs" / "sweeps" / f"{sweep}.yaml")
    mismatched = [
        s.run_id for s in specs if stored_config_hash(RESULTS / s.run_id) != s.expected_hash
    ]
    assert not mismatched, f"{len(mismatched)} runs differ from {sweep}.yaml, e.g. {mismatched[:3]}"


@pytest.mark.skipif(not RESULTS.is_dir(), reason="no committed results")
def test_committed_runs_finished_cleanly() -> None:
    for run in sorted(committed_runs()):
        manifest = json.loads((RESULTS / run / "manifest.json").read_text(encoding="utf-8"))
        assert manifest["status"] == "completed", run
        assert manifest["git"]["dirty"] is False, run
        assert (RESULTS / run / "eval_final.json").exists(), run

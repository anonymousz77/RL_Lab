"""Sweep run states: stale (completed, config changed) vs changed (unfinished, config changed)."""

from __future__ import annotations

import json

import pytest

from rl_lab.config import ExperimentConfig, apply_overrides, dump_config
from rl_lab.runner.registry import runs_root
from rl_lab.runner.sweep import load_sweep, run_state
from tests.conftest import CONFIGS


@pytest.mark.parametrize(("status", "expected"), [("completed", "stale"), ("failed", "changed")])
def test_config_change_marks_completed_stale_and_unfinished_changed(
    status: str, expected: str
) -> None:
    _, specs = load_sweep(CONFIGS / "sweeps" / "smoke.yaml")
    spec = specs[0]
    run_dir = runs_root() / spec.run_id
    run_dir.mkdir(parents=True)
    assert run_state(spec) == "pending"
    old = ExperimentConfig.model_validate(apply_overrides(spec.config, {"ppo.lr": 0.123}))
    (run_dir / "config.yaml").write_text(dump_config(old), encoding="utf-8")
    (run_dir / "manifest.json").write_text(json.dumps({"status": status}), encoding="utf-8")
    assert run_state(spec) == expected
    same = ExperimentConfig.model_validate(spec.config)
    (run_dir / "config.yaml").write_text(dump_config(same), encoding="utf-8")
    assert run_state(spec) == status

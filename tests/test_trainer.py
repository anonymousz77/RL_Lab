"""End-to-end training loop: smoke run per bonus kind and bit-exact resume."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from rl_lab.config import ExperimentConfig, load_config
from rl_lab.train.trainer import Trainer
from tests.conftest import CONFIGS

TINY = {
    "env.num_envs": 4,
    "ppo.rollout": 16,
    "ppo.minibatches": 2,
    "run.total_steps": 256,  # 4 updates of 64 steps
    "run.eval_every": 2,
    "run.eval_episodes": 2,
    "run.final_eval_episodes": 2,
    "run.checkpoint_every": 2,
}
TIME_COLS = {"wall_s", "sps", "rss_mb", "teacher/seconds"}


def tiny(method: str, **extra: Any) -> ExperimentConfig:
    return load_config(CONFIGS / "methods" / f"{method}.yaml", {**TINY, **extra})


@pytest.mark.parametrize("method", ["ppo", "ppo_count", "ppo_rnd"])
def test_smoke_run_writes_all_artifacts(method: str, tmp_path: Path) -> None:
    run_dir = tmp_path / method
    final = Trainer(tiny(method), run_dir, f"test/{method}", log=lambda _: None).train()
    assert set(final) == {"episodes", "teacher", "stochastic", "greedy"}
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["status"] == "completed"
    assert manifest["method"] == method and manifest["env_steps"] == 256
    assert len(manifest["config_hash"]) == 64
    metrics = pd.read_parquet(run_dir / "metrics.parquet")
    assert list(metrics["update"]) == [1, 2, 3, 4]
    assert metrics["eval/success"].notna().sum() == 2
    assert (run_dir / "policy.pt").exists() and (run_dir / "config.yaml").exists()
    text = [p for p in run_dir.rglob("*") if p.suffix in {".json", ".jsonl", ".yaml", ".csv"}]
    assert text and [p.name for p in text if b"\r\n" in p.read_bytes()] == []


class _Interrupt(Exception):
    pass


def test_resume_is_bit_exact(tmp_path: Path) -> None:
    cfg = tiny("ppo_rnd")
    full_dir = tmp_path / "full"
    Trainer(cfg, full_dir, "full", log=lambda _: None).train()

    part_dir = tmp_path / "part"

    def stop_at_update_3(line: str) -> None:
        if "upd 3/" in line:
            raise _Interrupt

    with pytest.raises(_Interrupt):
        Trainer(cfg, part_dir, "part", log=stop_at_update_3).train()
    assert json.loads((part_dir / "manifest.json").read_text())["status"] == "failed"
    Trainer(cfg, part_dir, "part", log=lambda _: None).train(resume=True)

    a = pd.read_parquet(full_dir / "metrics.parquet").drop(columns=list(TIME_COLS), errors="ignore")
    b = pd.read_parquet(part_dir / "metrics.parquet").drop(columns=list(TIME_COLS), errors="ignore")
    pd.testing.assert_frame_equal(a, b)
    wa = torch.load(full_dir / "policy.pt", weights_only=True)["model"]
    wb = torch.load(part_dir / "policy.pt", weights_only=True)["model"]
    for k in wa:
        assert torch.equal(wa[k], wb[k]), k
    assert json.loads((full_dir / "eval_final.json").read_text()) == json.loads(
        (part_dir / "eval_final.json").read_text()
    )


def test_resume_refuses_a_checkpoint_from_another_config(tmp_path: Path) -> None:
    from rl_lab.train.trainer import ConfigMismatchError

    run_dir = tmp_path / "run"
    Trainer(tiny("ppo"), run_dir, "test/ppo", log=lambda _: None).train()
    other = tiny("ppo", **{"ppo.lr": 3e-4})
    with pytest.raises(ConfigMismatchError):
        Trainer(other, run_dir, "test/ppo", log=lambda _: None).train(resume=True)


def test_fresh_start_removes_previous_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    Trainer(tiny("ppo"), run_dir, "test/ppo", log=lambda _: None).train()
    events = run_dir / "events.jsonl"

    def stop(line: str) -> None:
        if "upd 1/" in line:
            raise _Interrupt

    with pytest.raises(_Interrupt):
        Trainer(tiny("ppo"), run_dir, "test/ppo", log=stop).train(resume=False)
    # The interrupted fresh run stopped before its first checkpoint: nothing of the
    # previous run may be left for a later resume to pick up.
    assert not (run_dir / "checkpoints" / "latest.pt").exists()
    assert not (run_dir / "policy.pt").exists()
    assert b"\x00" not in events.read_bytes()

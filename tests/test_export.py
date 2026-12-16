"""ONNX export parity and recorded rollouts for the site."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import pandas as pd
import pytest

from rl_lab.envs import make_env
from rl_lab.export.cli import MANIFEST_VERSION, SITE_METHODS, pick_runs, run_export
from rl_lab.export.episodes import layout, parity_fixtures, rollout, teacher_trace
from rl_lab.export.onnx import export_onnx, load_actor_critic
from rl_lab.train.trainer import Trainer
from tests.test_trainer import tiny


def test_onnx_policy_matches_torch_and_drops_the_value_head(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    Trainer(tiny("ppo"), run_dir, "test/ppo", log=lambda _: None).train()
    env = make_env("simple")
    obs, _ = env.reset(seed=3)
    rng = np.random.default_rng(0)
    batch = [obs["image"]]
    for _ in range(31):
        obs, _, term, trunc, _ = env.step(int(rng.integers(0, 7)))
        batch.append(obs["image"])
        if term or trunc:
            obs, _ = env.reset()
    out = tmp_path / "policy.onnx"
    report = export_onnx(run_dir / "policy.pt", out, np.stack(batch))
    assert report["max_abs_logit_diff"] < 1e-4 and report["argmax_agreement"] == 1.0
    graph = onnx.load(str(out)).graph
    assert [o.name for o in graph.output] == ["logits"]


def test_greedy_rollout_is_deterministic_and_layout_is_complete(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    Trainer(tiny("ppo"), run_dir, "test/ppo", log=lambda _: None).train()
    model, _ = load_actor_critic(run_dir / "policy.pt")
    a = rollout(model, "simple", 30_000, 0, greedy=True)
    b = rollout(model, "simple", 30_000, 99, greedy=True)
    assert a == b and a["outcome"] in {"success", "timeout", "lava"}
    env = make_env("simple")
    env.reset(seed=30_000)
    lay = layout(env)
    assert len(lay["grid"]) == lay["width"] and len(lay["grid"][0]) == lay["height"]


def test_parity_fixtures_cover_random_and_oracle_episodes() -> None:
    fx = parity_fixtures(["colored"], episodes=2, steps=60)
    eps = fx["colored"]["episodes"]
    assert [e["policy"] for e in eps] == ["random", "oracle"]
    assert eps[1]["steps"][-1]["r"] > 0  # the oracle opens the door
    assert all({"desc", "plan", "current"} <= set(s) for s in eps[1]["steps"])


def test_export_parts_update_one_manifest(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    run_id = "main/ppo/simple/s1"
    Trainer(tiny("ppo"), runs / run_id, run_id, log=lambda _: None).train()
    results = tmp_path / "results"
    results.mkdir()
    pd.DataFrame(
        [
            {
                "sweep": "main",
                "env": "simple",
                "method": "ppo",
                "seed": 1,
                "run_id": run_id,
                "final_success": 0.0,
            }
        ]
    ).to_parquet(results / "registry.parquet")
    out = tmp_path / "data"

    def export(what: str) -> None:
        args = argparse.Namespace(
            what=what,
            results=str(results),
            runs=str(runs),
            out=str(out),
            layouts=2,
            fixtures=str(tmp_path / "parity.json"),
        )
        assert run_export(args) == 0

    export("onnx")
    export("episodes")  # must keep the models written by "onnx"
    entry = json.loads((out / "episodes.json").read_text())["envs"]["simple"]
    assert entry["runs"] == {"ppo": run_id}
    assert (out / entry["models"]["ppo"]["file"]).exists()
    assert len(entry["layouts"]) == 2
    assert set(entry["layouts"][0]["episodes"]["ppo"]) == {"greedy", "sampled"}
    assert (tmp_path / "parity.json").exists()

    # Policy files the manifest no longer references are removed with an ONNX export.
    stray = out / "models" / "simple-teacher_oracle.onnx"
    stray.write_bytes(b"old")
    export("onnx")
    assert not stray.exists()
    assert (out / entry["models"]["ppo"]["file"]).exists()

    # Tasks the results no longer cover are dropped from a current manifest...
    current = json.loads((out / "episodes.json").read_text())
    current["envs"]["lava"] = entry
    (out / "episodes.json").write_text(json.dumps(current))
    export("onnx")
    manifest = json.loads((out / "episodes.json").read_text())
    assert manifest["version"] == MANIFEST_VERSION
    assert set(manifest["envs"]) == {"simple"}
    assert len(manifest["envs"]["simple"]["layouts"]) == 2

    # ...and a manifest from another exporter version is not reused at all.
    old = {"envs": {"simple": {**entry, "layouts": [{"episodes": {"ppo": {"actions": [0]}}}]}}}
    (out / "episodes.json").write_text(json.dumps(old))
    export("onnx")
    manifest = json.loads((out / "episodes.json").read_text())
    assert manifest["version"] == MANIFEST_VERSION
    assert manifest["envs"]["simple"]["layouts"] == []


def test_export_covers_only_the_students_the_site_shows() -> None:
    registry = pd.DataFrame(
        [
            {
                "sweep": "main",
                "env": "simple",
                "method": m,
                "seed": 1,
                "run_id": f"main/{m}/simple/s1",
                "final_success": 0.5,
            }
            for m in ("ppo", "teacher_llm", "teacher_llm_reflexion", "teacher_oracle", "ppo_rnd")
        ]
    )
    assert SITE_METHODS == ("ppo", "teacher_llm", "teacher_llm_reflexion")
    assert set(pick_runs(registry, "simple")) == set(SITE_METHODS)


def test_teacher_trace_requires_the_run_events(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        teacher_trace(tmp_path / "missing" / "events.jsonl")

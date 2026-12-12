"""ONNX export parity and recorded rollouts for the site."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx

from rl_lab.envs import make_env
from rl_lab.export.episodes import layout, parity_fixtures, rollout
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

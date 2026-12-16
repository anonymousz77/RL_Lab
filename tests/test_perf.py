"""Throughput budgets (``-m perf``; CI runs them in their own step).

On the training laptop, on one CPU thread and with up to three training runs sharing the
machine, the 16-env vector env stepped 10.0k-20.7k steps/s, a PPO rollout collected
7.6k-8.4k steps/s and an oracle-teacher rollout 4.9k steps/s. The floors sit 2.5-4 times
below the slowest of those, so they hold on a shared CI runner and fail on a regression that
would turn the 58-hour study into days. Each test prints the measured rate.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_lab.config import load_config
from rl_lab.envs.vector import DoorKeyVecEnv
from rl_lab.seeding import env_seeds
from rl_lab.train.trainer import Trainer
from tests.conftest import CONFIGS

pytestmark = pytest.mark.perf

ENV_STEPS_PER_S = {"simple": 4_000, "12-14": 4_000}
ROLLOUT_STEPS_PER_S = {"ppo": 2_000, "teacher_oracle": 1_200}


def _rate(steps: int, run: object) -> float:
    start = time.perf_counter()
    run()  # type: ignore[operator]
    return steps / (time.perf_counter() - start)


@pytest.mark.parametrize("env", sorted(ENV_STEPS_PER_S))
def test_vector_env_steps_per_second(env: str) -> None:
    envs = DoorKeyVecEnv(env, 16, env_seeds(0, 16))
    envs.reset()
    rng = np.random.default_rng(0)
    actions = [rng.integers(0, envs.action_count, 16) for _ in range(1_100)]
    for a in actions[:100]:  # warm-up: imports, first layouts
        envs.step(a)

    def run() -> None:
        for a in actions[100:]:
            envs.step(a)

    rate = _rate(16 * 1_000, run)
    print(f"\n{env}: {rate:,.0f} env steps/s (budget {ENV_STEPS_PER_S[env]:,})")
    assert rate >= ENV_STEPS_PER_S[env]


@pytest.mark.parametrize("method", sorted(ROLLOUT_STEPS_PER_S))
def test_rollout_steps_per_second(method: str, tmp_path: Path) -> None:
    torch.set_num_threads(1)
    cfg = load_config(
        CONFIGS / "methods" / f"{method}.yaml", {"env.name": "simple", "run.device": "cpu"}
    )
    trainer = Trainer(cfg, tmp_path / method, f"perf/{method}", log=lambda _: None)
    trainer.collect()  # warm-up rollout
    steps = 3 * cfg.ppo.rollout * cfg.env.num_envs

    def run() -> None:
        for _ in range(3):
            trainer.collect()

    rate = _rate(steps, run)
    print(f"\n{method}: {rate:,.0f} rollout steps/s (budget {ROLLOUT_STEPS_PER_S[method]:,})")
    assert rate >= ROLLOUT_STEPS_PER_S[method]

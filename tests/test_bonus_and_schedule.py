from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

from rl_lab.config import DistillConfig
from rl_lab.envs import make_env
from rl_lab.explore.count import CountBonus, pose_key
from rl_lab.explore.rnd import RNDBonus
from rl_lab.teacher.distill import DistillSchedule


def _obs(seed: int = 0) -> np.ndarray:
    env = make_env("simple")
    o, _ = env.reset(seed=seed)
    return np.asarray(o["image"])


def test_count_bonus_decays_with_visits() -> None:
    bonus = CountBonus(beta=0.1)
    o = _obs()[None]
    values = [float(bonus(o)[0]) for _ in range(4)]
    assert values == pytest.approx([0.1, 0.1 / np.sqrt(2), 0.1 / np.sqrt(3), 0.05])
    assert len(pose_key(o[0])) == 6


def test_rnd_bonus_drops_after_training_on_a_state() -> None:
    torch.manual_seed(0)
    rnd = RNDBonus(_obs().shape, beta=1.0, update_proportion=1.0, lr=1e-3)
    o = np.repeat(_obs()[None], 64, axis=0)
    before = rnd(o).mean()
    for _ in range(50):
        rnd.update(torch.as_tensor(o), minibatches=1)
    assert rnd(o).mean() < before


@pytest.mark.parametrize("schedule", ["linear", "exponential", "constant", "adaptive"])
def test_schedules_are_monotone_and_bounded(schedule: str) -> None:
    sched = DistillSchedule(DistillConfig(schedule=schedule, anneal_frac=0.5), total_updates=100)
    values = [sched.coef] + [sched.step(recent_success=0.5) for _ in range(100)]
    assert all(0.0 <= v <= 1.0 for v in values)
    assert all(b <= a + 1e-12 for a, b in itertools.pairwise(values))
    if schedule == "constant":
        assert values[-1] == 1.0
    else:
        assert values[-1] == 0.0
    if schedule == "linear":
        assert values[50] == 0.0 and values[25] == pytest.approx(0.5)

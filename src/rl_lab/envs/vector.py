"""Minimal synchronous vector env with same-step autoreset and episode outcomes.

Semantics match ``gymnasium.vector.SyncVectorEnv(autoreset_mode=SAME_STEP)``: when a
sub-environment's episode ends, it is reset inside the same ``step`` call, the returned
observation is the reset observation, and the true final observation is returned
separately for bootstrapping. Unlike the gymnasium class it holds no closures, so the
whole object pickles cleanly into a checkpoint (bit-exact resume).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, cast

import gymnasium as gym
import numpy as np
import numpy.typing as npt

from rl_lab.envs.registry import make_env

UInt8Array = npt.NDArray[np.uint8]


class Outcome(IntEnum):
    """How an episode ended."""

    SUCCESS = 0  # door opened (positive reward)
    TIMEOUT = 1  # hit max_steps
    LAVA = 2  # terminated without reward (stepped into lava)


@dataclass
class EpisodeEnd:
    """Statistics of one finished episode."""

    env_index: int
    episode_return: float
    length: int
    outcome: Outcome


@dataclass
class StepResult:
    """Batched result of one vector step."""

    obs: UInt8Array  # (N, W, H, 4) observations to act on next (reset obs where done)
    rewards: npt.NDArray[np.float32]
    terminated: npt.NDArray[np.bool_]
    truncated: npt.NDArray[np.bool_]
    final_obs: dict[int, UInt8Array] = field(default_factory=dict)  # env index -> final obs
    episodes: list[EpisodeEnd] = field(default_factory=list)


def classify(reward: float, terminated: bool, truncated: bool) -> Outcome:
    """Classify an episode end from its last transition."""
    if reward > 0.0:
        return Outcome.SUCCESS
    if terminated:
        return Outcome.LAVA
    assert truncated
    return Outcome.TIMEOUT


class DoorKeyVecEnv:
    """N independent DoorKey envs stepped in lockstep in one process."""

    def __init__(self, env_name: str, num_envs: int, seeds: list[int]) -> None:
        if len(seeds) != num_envs:
            raise ValueError("need one seed per sub-environment")
        self.env_name = env_name
        self.num_envs = num_envs
        self.envs: list[gym.Env[Any, Any]] = [make_env(env_name) for _ in range(num_envs)]
        self._seeds = list(seeds)
        self._returns = np.zeros(num_envs, dtype=np.float64)
        self._lengths = np.zeros(num_envs, dtype=np.int64)
        space = cast(gym.spaces.Dict, self.envs[0].observation_space)["image"]
        width, height, depth = cast(tuple[int, int, int], space.shape)
        self.obs_shape: tuple[int, int, int] = (width, height, depth)
        self.action_count: int = int(cast(gym.spaces.Discrete, self.envs[0].action_space).n)
        self.obs: UInt8Array = np.zeros((num_envs, *self.obs_shape), dtype=np.uint8)

    def reset(self) -> UInt8Array:
        for i, env in enumerate(self.envs):
            o, _ = env.reset(seed=self._seeds[i])
            self.obs[i] = o["image"]
        self._returns[:] = 0.0
        self._lengths[:] = 0
        return self.obs.copy()

    def step(self, actions: npt.NDArray[np.int64]) -> StepResult:
        n = self.num_envs
        rewards = np.zeros(n, dtype=np.float32)
        terms = np.zeros(n, dtype=bool)
        truncs = np.zeros(n, dtype=bool)
        result = StepResult(self.obs, rewards, terms, truncs)
        for i, env in enumerate(self.envs):
            o, r, term, trunc, _ = env.step(int(actions[i]))
            rewards[i] = r
            terms[i] = term
            truncs[i] = trunc
            self._returns[i] += r
            self._lengths[i] += 1
            if term or trunc:
                result.final_obs[i] = np.asarray(o["image"], dtype=np.uint8).copy()
                result.episodes.append(
                    EpisodeEnd(
                        i,
                        float(self._returns[i]),
                        int(self._lengths[i]),
                        classify(float(r), bool(term), bool(trunc)),
                    )
                )
                self._returns[i] = 0.0
                self._lengths[i] = 0
                o, _ = env.reset()
            self.obs[i] = o["image"]
        result.obs = self.obs.copy()
        return result

    def unwrapped(self, i: int) -> Any:
        return self.envs[i].unwrapped

    def close(self) -> None:
        for env in self.envs:
            env.close()

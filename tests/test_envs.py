"""Environment parity with the LLM4Teach-derived legacy classes, determinism, vector env."""

from __future__ import annotations

import importlib
import pickle
import sys

import gymnasium as gym
import numpy as np
import pytest

from rl_lab.envs import VARIANTS, make_env, register_all
from rl_lab.envs.symbolic import extract, walkable_map
from rl_lab.envs.vector import DoorKeyVecEnv, Outcome
from tests.conftest import REPO

LEGACY_CLASSES = {
    "simple": ("env.doorkey", "DoorKeyEnv"),
    "8x8": ("env.doorkey", "DoorKeyEnv"),
    "12-14": ("env.doorkey", "DoorKeyEnv"),
    "lava": ("env.lavadoorkey", "LavaDoorKeyEnv"),
    "colored": ("env.coloreddoorkey", "ColoredDoorKeyEnv"),
}


@pytest.fixture(scope="module")
def legacy_env_module():  # type: ignore[no-untyped-def]
    """Import legacy/env without letting its gym.register calls clobber ours."""
    register_all()
    saved = {v.gym_id: gym.registry[v.gym_id] for v in VARIANTS.values()}
    sys.path.insert(0, str(REPO / "legacy"))
    try:
        mods = {name: importlib.import_module(name) for name, _ in LEGACY_CLASSES.values()}
    finally:
        sys.path.remove(str(REPO / "legacy"))
        for gid, spec in saved.items():
            gym.registry[gid] = spec
    return mods


@pytest.mark.parametrize("name", list(VARIANTS))
def test_matches_legacy_env(name: str, legacy_env_module) -> None:  # type: ignore[no-untyped-def]
    module, cls = LEGACY_CLASSES[name]
    legacy = getattr(legacy_env_module[module], cls)(**VARIANTS[name].kwargs)
    ours = make_env(name).unwrapped
    rng = np.random.default_rng(0)
    for episode in range(3):
        a, _ = legacy.reset(seed=100 + episode)
        b, _ = ours.reset(seed=100 + episode)
        np.testing.assert_array_equal(a["image"], b["image"])
        for _ in range(200):
            act = int(rng.integers(7))
            ra = legacy.step(act)
            rb = ours.step(act)
            np.testing.assert_array_equal(ra[0]["image"], rb[0]["image"])
            assert ra[1:4] == rb[1:4]
            if ra[2] or ra[3]:
                break


@pytest.mark.parametrize("name", list(VARIANTS))
def test_same_seed_same_trajectory(name: str) -> None:
    def rollout() -> list[bytes]:
        env = make_env(name)
        obs, _ = env.reset(seed=7)
        rng = np.random.default_rng(3)
        frames = [obs["image"].tobytes()]
        for _ in range(300):
            obs, _, term, trunc, _ = env.step(int(rng.integers(7)))
            frames.append(obs["image"].tobytes())
            if term or trunc:
                obs, _ = env.reset()
                frames.append(obs["image"].tobytes())
        return frames

    assert rollout() == rollout()


def test_vector_env_autoreset_final_obs_and_pickle() -> None:
    vec = DoorKeyVecEnv("simple", 4, [1, 2, 3, 4])
    vec.reset()
    rng = np.random.default_rng(0)
    seen_end = False
    for _ in range(400):
        res = vec.step(rng.integers(0, 7, size=4))
        for ep in res.episodes:
            seen_end = True
            assert ep.outcome in (Outcome.TIMEOUT, Outcome.SUCCESS)
            assert ep.env_index in res.final_obs
            # The returned obs is the reset obs of a fresh episode, not the final obs.
            assert not np.array_equal(res.obs[ep.env_index], res.final_obs[ep.env_index])
    assert seen_end
    clone = pickle.loads(pickle.dumps(vec))
    acts = rng.integers(0, 7, size=4)
    np.testing.assert_array_equal(vec.step(acts).obs, clone.step(acts).obs)


def test_symbolic_extraction_reads_carry_and_objects() -> None:
    env = make_env("simple").unwrapped
    env.reset(seed=11)
    image = env.gen_obs()["image"]
    s = extract(image)
    assert s.agent_pos == tuple(int(v) for v in env.agent_pos)
    assert s.agent_dir == env.agent_dir
    assert s.carrying is None
    # Put the key in the agent's hands and check the observation reports it.
    key = next(o for o in env.grid.grid if o is not None and o.type == "key")
    env.grid.set(*key.cur_pos, None)
    env.carrying = key
    s2 = extract(env.gen_obs()["image"])
    assert s2.carrying is not None and s2.carrying.color == key.color
    walk = walkable_map(env.gen_obs()["image"])
    assert walk[s2.agent_pos]


def test_unknown_variant_raises() -> None:
    with pytest.raises(KeyError):
        make_env("does-not-exist")

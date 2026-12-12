"""Option policies, describe(), oracle teacher end-to-end, LLM planner and the teacher plug-in."""

from __future__ import annotations

import json

import numpy as np
import pytest

from rl_lab.config import LLMConfig, PlannerConfig
from rl_lab.envs import VARIANTS, make_env
from rl_lab.envs.symbolic import extract, walkable_map
from rl_lab.llm.backends.scripted import ScriptedBackend
from rl_lab.llm.gateway import Gateway
from rl_lab.teacher.describe import describe
from rl_lab.teacher.grammar import ObjectRef, Step, Verb
from rl_lab.teacher.options import (
    FORWARD,
    INF,
    LEFT,
    RIGHT,
    OptionRunner,
    best_action,
    distance_field,
    face_goals,
)
from rl_lab.teacher.planners import LLMPlanner, OraclePlanner


def test_distance_field_on_open_room() -> None:
    walk = np.zeros((5, 5), dtype=bool)
    walk[1:4, 1:4] = True
    dist = distance_field(walk, face_goals([(3, 2)]))  # face (3,2) -> stand at (2,2) facing east
    H = 5
    assert dist[(2 * H + 2) * 4 + 0] == 0
    # From (1,2) facing east: one forward step.
    assert best_action(dist, walk, (1, 2, 0)) == (FORWARD, 1)
    # From (2,2) facing south: turn left (dir 1 -> 0) is one action.
    action, remaining = best_action(dist, walk, (2, 2, 1))
    assert action == LEFT and remaining == 1
    action, _ = best_action(dist, walk, (2, 2, 3))
    assert action == RIGHT
    blocked = np.zeros((5, 5), dtype=bool)
    blocked[1, 1] = True
    assert best_action(distance_field(blocked, face_goals([(3, 3)])), blocked, (1, 1, 0)) == (
        None,
        INF,
    )


def run_oracle(name: str, episodes: int) -> float:
    env = make_env(name)
    planner = OraclePlanner(
        with_colors=name == "colored", door_color="blue" if name == "colored" else None
    )
    runner = OptionRunner()
    wins = 0
    for ep in range(episodes):
        obs, _ = env.reset(seed=50_000 + ep)
        image = obs["image"]
        for _ in range(VARIANTS[name].max_steps):
            state = extract(image)
            dist = planner.plan(state, describe(state, name == "colored"))
            action = runner.act(dist.top(), image, state)
            assert action is not None
            obs, reward, term, trunc, _ = env.step(action)
            image = obs["image"]
            if term or trunc:
                wins += reward > 0
                break
    return wins / episodes


@pytest.mark.parametrize("name", list(VARIANTS))
def test_oracle_teacher_solves_every_variant(name: str) -> None:
    assert run_oracle(name, 40) >= 0.95


def test_option_never_walks_into_lava() -> None:
    env = make_env("lava")
    runner = OptionRunner()
    planner = OraclePlanner(with_colors=False)
    for ep in range(30):
        obs, _ = env.reset(seed=900 + ep)
        image = obs["image"]
        for _ in range(150):
            state = extract(image)
            action = runner.act(planner.plan(state, "").top(), image, state)
            assert action is not None
            if action == FORWARD:
                fx, fy = state.front
                assert image[fx, fy, 0] != 9, "teacher stepped into lava"
            obs, _, term, trunc, _ = env.step(action)
            image = obs["image"]
            if term or trunc:
                break


def test_describe_matches_llm4teach_format() -> None:
    env = make_env("colored").unwrapped
    env.reset(seed=3)
    s = extract(env.gen_obs()["image"])
    text = describe(s, with_colors=True)
    assert text.startswith("Agent sees ") and text.endswith(".")
    assert "holds <nothing>" in text
    walk = walkable_map(env.gen_obs()["image"])
    assert walk.dtype == bool


def _scripted_planner(
    answer: dict, n: int = 3, with_colors: bool = False
) -> tuple[LLMPlanner, ScriptedBackend]:
    backend = ScriptedBackend(lambda req, i: json.dumps(answer))
    gw = Gateway(LLMConfig(backend="scripted", cache={"mode": "off"}), backend=backend)
    return LLMPlanner(gw, PlannerConfig(n_samples=n), with_colors), backend


def test_llm_planner_memoises_per_description() -> None:
    planner, backend = _scripted_planner(
        {"reasoning": "get key", "plan": ["go to <key>", "pick up <key>"]}
    )
    env = make_env("simple").unwrapped
    env.reset(seed=1)
    s = extract(env.gen_obs()["image"])
    d1 = planner.plan(s, "Agent sees <key>, holds <nothing>.")
    d2 = planner.plan(s, "Agent sees <key>, holds <nothing>.")
    assert d1 is d2 and backend.calls == 3
    assert d1.top() == (Step(Verb.GO_TO, ObjectRef("key")), Step(Verb.PICK_UP, ObjectRef("key")))
    assert d1.probs == (1.0,) and d1.source == "llm"
    assert "Situation: Agent sees <key>" in backend.requests[0].user


def test_llm_planner_falls_back_to_explore_on_invalid_output() -> None:
    planner, backend = _scripted_planner({"reasoning": "x", "plan": ["use <key>"]}, n=2)
    env = make_env("simple").unwrapped
    env.reset(seed=1)
    dist = planner.plan(extract(env.gen_obs()["image"]), "Agent sees <nothing>, holds <nothing>.")
    assert dist.top() == (Step(Verb.EXPLORE),) and dist.source == "fallback"
    acct = planner.gateway.acct
    assert acct.fallbacks == 2 and acct.validation_failures == 2 * 3  # 1 ask + 2 re-asks each
    assert backend.calls == 6


def test_llm_planner_retries_situations_that_hit_an_outage() -> None:
    from rl_lab.llm.backends.base import BackendError

    answer = json.dumps({"reasoning": "get key", "plan": ["go to <key>"]})
    # Calls 0-2 fail (the server is down for one ask and its 2 retries); later calls work.
    backend = ScriptedBackend(
        lambda req, i: answer, {i: BackendError("503", True) for i in range(3)}
    )
    gw = Gateway(
        LLMConfig(backend="scripted", cache={"mode": "off"}, max_retries=2),
        backend=backend,
        sleep=lambda _: None,
    )
    planner = LLMPlanner(gw, PlannerConfig(n_samples=1), False)
    env = make_env("simple").unwrapped
    env.reset(seed=1)
    s = extract(env.gen_obs()["image"])
    first = planner.plan(s, "Agent sees <key>, holds <nothing>.")
    assert first.source == "fallback" and planner.outage_fallbacks == 1
    second = planner.plan(s, "Agent sees <key>, holds <nothing>.")
    assert second.source == "llm" and second.top() == (Step(Verb.GO_TO, ObjectRef("key")),)
    assert planner.plan(s, "Agent sees <key>, holds <nothing>.") is second  # now memoised


def test_llm_planner_rejects_colours_in_uncoloured_task() -> None:
    planner, _ = _scripted_planner({"reasoning": "x", "plan": ["go to <red key>"]}, n=1)
    env = make_env("simple").unwrapped
    env.reset(seed=1)
    assert planner.plan(extract(env.gen_obs()["image"]), "d").source == "fallback"


def test_ties_are_split_evenly() -> None:
    walk = np.zeros((7, 7), dtype=bool)
    walk[1:6, 1:6] = True
    # Target directly behind the agent: turning left or right is equally short.
    dist = distance_field(walk, face_goals([(2, 3)]))
    from rl_lab.teacher.options import optimal_actions

    actions, remaining = optimal_actions(dist, walk, (3, 3, 0))
    assert set(actions) == {LEFT, RIGHT} and remaining == 2

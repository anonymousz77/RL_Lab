"""A live round trip through a local Ollama server (``-m ollama``; not run in CI).

Needs Ollama at ``$RL_LAB_OLLAMA_URL`` (default http://127.0.0.1:11434) with
``$RL_LAB_OLLAMA_MODEL`` (default the study's ``qwen2.5:7b-instruct``) pulled. Without them
the tests fail; they never skip.
"""

from __future__ import annotations

import os

import pytest

from rl_lab.config import LLMConfig, PlannerConfig, ReflexionConfig
from rl_lab.envs import make_env
from rl_lab.envs.symbolic import extract
from rl_lab.llm.backends.ollama import OllamaBackend
from rl_lab.llm.gateway import Gateway
from rl_lab.reflexion.memory import LessonMemory
from rl_lab.reflexion.reflector import Reflector
from rl_lab.teacher.describe import describe
from rl_lab.teacher.grammar import parse_plan
from rl_lab.teacher.planners import LLMPlanner

pytestmark = pytest.mark.ollama

URL = os.environ.get("RL_LAB_OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = os.environ.get("RL_LAB_OLLAMA_MODEL", "qwen2.5:7b-instruct")


def _gateway() -> Gateway:
    cfg = LLMConfig(backend="ollama", model=MODEL, base_url=URL, cache={"mode": "off"})
    return Gateway(cfg, backend=OllamaBackend(URL))


def test_server_is_up_and_has_the_model() -> None:
    import httpx

    version = httpx.get(f"{URL}/api/version", timeout=10).json()["version"]
    names = {m["name"] for m in httpx.get(f"{URL}/api/tags", timeout=10).json()["models"]}
    print(f"\nOllama {version} at {URL}; {MODEL} installed: {MODEL in names}")
    assert version and MODEL in names


def test_planner_round_trip_returns_grammatical_plans() -> None:
    gateway = _gateway()
    planner = LLMPlanner(gateway, PlannerConfig(), with_colors=False)
    env = make_env("simple")
    for seed in range(50_000, 50_200):  # the first layout whose first view shows the key
        obs, _ = env.reset(seed=seed)
        state = extract(obs["image"])
        situation = describe(state, False)
        if "<key>" in situation:
            break
    assert "<key>" in situation
    dist = planner.plan(state, situation)
    print(f"\n{MODEL}, {situation!r}: {dist.as_json()}")
    assert dist.source == "llm"  # every one of the four samples was a valid reply
    assert gateway.acct.backend_calls >= PlannerConfig().n_samples
    assert gateway.acct.fallbacks == 0 and abs(sum(dist.probs) - 1.0) < 1e-9
    for plan in dist.plans:
        assert parse_plan([str(step) for step in plan]) == plan


def test_reflector_round_trip_stores_a_lesson() -> None:
    memory = LessonMemory(capacity=4, similarity=0.6)
    reflector = Reflector(_gateway(), ReflexionConfig(enabled=True), memory, with_colors=False)
    summary = (
        "Outcome: time ran out before the door was opened (150 steps).\n"
        "Trace:\n1. Agent sees <door>, holds <nothing>. Teacher plan: go to <door>, open <door>.\n"
        "2. tried to open <door> while holding <nothing>"
    )
    lesson, outcome = reflector.reflect(summary)
    print(f"\n{MODEL}: {lesson!r} ({outcome})")
    assert lesson and outcome == "added" and memory.lessons() == [lesson]

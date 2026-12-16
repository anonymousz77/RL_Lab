"""Record layouts, action sequences and teacher traces for the research site and parity tests."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rl_lab.agent.model import ActorCritic
from rl_lab.envs import make_env, variant
from rl_lab.envs.symbolic import extract
from rl_lab.envs.vector import classify
from rl_lab.teacher.describe import describe


def layout(env: Any) -> dict[str, Any]:
    """Full (unmasked) grid encoding plus agent pose: enough to rebuild the episode in TS."""
    u = env.unwrapped
    grid = u.grid.encode()  # (W, H, 3); empty cells encode as (1, 0, 0)
    return {
        "width": int(u.width),
        "height": int(u.height),
        "grid": grid.astype(int).tolist(),
        "agent_pos": [int(u.agent_pos[0]), int(u.agent_pos[1])],
        "agent_dir": int(u.agent_dir),
        "max_steps": int(u.max_steps),
    }


def b64(obs: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(obs, dtype=np.uint8).tobytes()).decode("ascii")


def parity_fixtures(
    env_names: list[str], episodes: int, steps: int, seed: int = 0
) -> dict[str, Any]:
    """Episodes with every observation, reward and end flag, per variant.

    Even-numbered episodes take uniform random actions (broad coverage of turns, bumps,
    pickups of nothing, toggles of walls); odd-numbered ones follow the oracle teacher, so
    key pickups, door opening, lava deaths are avoided and the success reward is exercised.
    """
    from rl_lab.teacher.options import OptionRunner, step_done
    from rl_lab.teacher.planners import OraclePlanner

    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for name in env_names:
        env = make_env(name)
        colored = name == "colored"
        planner = OraclePlanner(colored, "blue" if colored else None)
        runner = OptionRunner()
        records = []
        for ep in range(episodes):
            policy = "oracle" if ep % 2 else "random"
            obs, _ = env.reset(seed=20_000 + ep)
            rec: dict[str, Any] = {
                "policy": policy,
                "layout": layout(env),
                "obs0": b64(obs["image"]),
                "steps": [],
            }
            for _ in range(steps):
                if policy == "oracle":
                    state = extract(obs["image"])
                    plan = planner.plan(state, describe(state, colored)).top()
                    chosen = runner.act(plan, obs["image"], state)
                    a = 0 if chosen is None else int(chosen)
                else:
                    a = int(rng.integers(0, 7))
                obs, r, term, trunc, _ = env.step(a)
                # What the site derives from each observation: the planner's text and, for
                # the oracle's plan in that situation, the first unfinished step.
                state = extract(obs["image"])
                desc = describe(state, colored)
                plan = planner.plan(state, desc).top()
                current = next(
                    (
                        i
                        for i, step in enumerate(plan)
                        if not step_done(step, plan[i + 1 :], state, obs["image"])
                    ),
                    -1,
                )
                rec["steps"].append(
                    {
                        "a": a,
                        "obs": b64(obs["image"]),
                        "r": float(r),
                        "term": bool(term),
                        "trunc": bool(trunc),
                        "desc": desc,
                        "plan": [str(step) for step in plan],
                        "current": current,
                    }
                )
                if term or trunc:
                    break
            records.append(rec)
        out[name] = {"gym_id": variant(name).gym_id, "episodes": records}
    return out


@torch.no_grad()
def rollout(
    model: ActorCritic, env_name: str, layout_seed: int, sample_seed: int, greedy: bool = False
) -> dict[str, Any]:
    """One student episode with the teacher off: the actions, the return and the outcome.

    ``greedy`` takes the arg-max action (the site replays these and checks that the
    browser's ONNX policy on the TypeScript environment reproduces them exactly).
    """
    env = make_env(env_name)
    obs, _ = env.reset(seed=layout_seed)
    gen = torch.Generator().manual_seed(sample_seed)
    actions: list[int] = []
    ret, outcome = 0.0, None
    for _ in range(variant(env_name).max_steps):
        logits, _ = model(torch.as_tensor(obs["image"][None]))
        if greedy:
            a = int(torch.argmax(logits, -1).item())
        else:
            a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).item())
        actions.append(a)
        obs, r, term, trunc, _ = env.step(a)
        ret += float(r)
        if term or trunc:
            outcome = classify(float(r), bool(term), bool(trunc)).name.lower()
            break
    return {"actions": actions, "return": round(ret, 4), "outcome": outcome}


def teacher_trace(events_path: Path) -> dict[str, Any]:
    """Plans the LLM teacher produced per situation, and every reflection, from events.jsonl.

    The run's event log is required: without it the site would show a teacher that never spoke.
    """
    plans: dict[str, list[dict[str, Any]]] = {}
    reflections: list[dict[str, Any]] = []
    if not events_path.exists():
        raise FileNotFoundError(f"no event log for the teacher trace: {events_path}")
    for line in events_path.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["kind"] == "plan":
            plans.setdefault(e["description"], []).append(
                {
                    "memory_version": e["memory_version"],
                    "plans": e["plans"],
                    "step": e["step"],
                    "source": e["source"],
                }
            )
        elif e["kind"] == "reflection":
            reflections.append(
                {
                    k: e[k]
                    for k in (
                        "update",
                        "step",
                        "summary",
                        "lesson",
                        "outcome",
                        "memory",
                        "memory_version",
                    )
                }
            )
    return {"plans": plans, "reflections": reflections}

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
    """Random-action episodes with every observation, reward and end flag, per variant."""
    rng = np.random.default_rng(seed)
    out: dict[str, Any] = {}
    for name in env_names:
        env = make_env(name)
        records = []
        for ep in range(episodes):
            obs, _ = env.reset(seed=20_000 + ep)
            rec: dict[str, Any] = {"layout": layout(env), "obs0": b64(obs["image"]), "steps": []}
            for _ in range(steps):
                a = int(rng.integers(0, 7))
                obs, r, term, trunc, _ = env.step(a)
                rec["steps"].append(
                    {
                        "a": a,
                        "obs": b64(obs["image"]),
                        "r": round(float(r), 6),
                        "term": bool(term),
                        "trunc": bool(trunc),
                    }
                )
                if term or trunc:
                    break
            records.append(rec)
        out[name] = {"shape": list(variant(name).kwargs.values())[:0] or None, "episodes": records}
    return out


@torch.no_grad()
def rollout(
    model: ActorCritic, env_name: str, layout_seed: int, sample_seed: int
) -> dict[str, Any]:
    """One student episode (teacher off), with the symbolic description at each step."""
    env = make_env(env_name)
    obs, _ = env.reset(seed=layout_seed)
    gen = torch.Generator().manual_seed(sample_seed)
    with_colors = env_name == "colored"
    actions, descriptions = [], []
    ret, outcome = 0.0, None
    for _ in range(variant(env_name).max_steps):
        descriptions.append(describe(extract(obs["image"]), with_colors))
        logits, _ = model(torch.as_tensor(obs["image"][None]))
        a = int(torch.multinomial(torch.softmax(logits, -1), 1, generator=gen).item())
        actions.append(a)
        obs, r, term, trunc, _ = env.step(a)
        ret += float(r)
        if term or trunc:
            outcome = classify(float(r), bool(term), bool(trunc)).name.lower()
            break
    return {
        "actions": actions,
        "descriptions": descriptions,
        "return": round(ret, 4),
        "outcome": outcome,
    }


def teacher_trace(events_path: Path) -> dict[str, Any]:
    """Plans the LLM teacher produced per situation, and every reflection, from events.jsonl."""
    plans: dict[str, list[dict[str, Any]]] = {}
    reflections: list[dict[str, Any]] = []
    if events_path.exists():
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

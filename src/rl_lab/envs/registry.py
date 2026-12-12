"""The five DoorKey variants used in every experiment, registered with Gymnasium."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym


@dataclass(frozen=True)
class Variant:
    """One DoorKey environment configuration."""

    name: str
    gym_id: str
    entry_point: str
    kwargs: dict[str, Any]

    @property
    def max_steps(self) -> int:
        return int(self.kwargs["max_steps"])

    @property
    def grid_size(self) -> int:
        return int(self.kwargs["maxRoomSize"])


_BASE = "rl_lab.envs.doorkey:"
VARIANTS: dict[str, Variant] = {
    v.name: v
    for v in (
        Variant(
            "simple",
            "MiniGrid-SimpleDoorKey-Min5-Max10-View3",
            _BASE + "DoorKeyEnv",
            {"minRoomSize": 5, "maxRoomSize": 10, "agent_view_size": 3, "max_steps": 150},
        ),
        Variant(
            "lava",
            "MiniGrid-LavaDoorKey-Min5-Max10-View3",
            _BASE + "LavaDoorKeyEnv",
            {"minRoomSize": 5, "maxRoomSize": 10, "agent_view_size": 3, "max_steps": 150},
        ),
        Variant(
            "colored",
            "MiniGrid-ColoredDoorKey-Min5-Max10-View3",
            _BASE + "ColoredDoorKeyEnv",
            {
                "minRoomSize": 5,
                "maxRoomSize": 10,
                "minNumKeys": 2,
                "maxNumKeys": 2,
                "agent_view_size": 3,
                "max_steps": 150,
            },
        ),
        Variant(
            "8x8",
            "MiniGrid-SimpleDoorKey-Min8-Max8-View3",
            _BASE + "DoorKeyEnv",
            {"minRoomSize": 8, "maxRoomSize": 8, "agent_view_size": 3, "max_steps": 150},
        ),
        Variant(
            "12-14",
            "MiniGrid-SimpleDoorKey-Min12-Max14-View3",
            _BASE + "DoorKeyEnv",
            {"minRoomSize": 12, "maxRoomSize": 14, "agent_view_size": 3, "max_steps": 196},
        ),
    )
}


def register_all() -> None:
    """Register every variant id (idempotent)."""
    for v in VARIANTS.values():
        if v.gym_id not in gym.registry:
            gym.register(id=v.gym_id, entry_point=v.entry_point, kwargs=dict(v.kwargs))


def variant(name_or_id: str) -> Variant:
    """Look up a variant by short name (``simple``) or gym id."""
    if name_or_id in VARIANTS:
        return VARIANTS[name_or_id]
    for v in VARIANTS.values():
        if v.gym_id == name_or_id:
            return v
    known = ", ".join(VARIANTS)
    raise KeyError(f"unknown DoorKey variant {name_or_id!r}; known: {known}")


def make_env(name_or_id: str, render_mode: str | None = None) -> gym.Env[Any, Any]:
    """Create a single (unwrapped-by-TimeLimit) DoorKey environment."""
    register_all()
    v = variant(name_or_id)
    # MiniGrid enforces max_steps itself; disable gymnasium's extra TimeLimit and
    # the env checker so pickling/resume and step semantics stay simple.
    return gym.make(v.gym_id, render_mode=render_mode, disable_env_checker=True)

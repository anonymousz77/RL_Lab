"""DoorKey family: one locked door on a random wall, keys (and optionally lava) inside.

Derived from LLM4Teach ``env/doorkey.py``, ``env/lavadoorkey.py`` and
``env/coloreddoorkey.py`` (Apache-2.0, https://github.com/ZJLAB-AMMI/LLM4Teach).
Changes: the three near-identical classes share one base class with type annotations.
Grid generation consumes the environment RNG in exactly the same order as the originals,
so the same seed produces the same layout (checked against ``legacy/env`` in tests).
"""

from __future__ import annotations

from typing import Any

from minigrid.core.constants import COLOR_NAMES
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Door, Key, Lava, Wall

from rl_lab.envs.historical import HistoricalObsEnv

MISSION = "open the door"


def _mission() -> str:
    return MISSION


class _DoorKeyBase(HistoricalObsEnv):
    """Shared room/door generation. Subclasses place keys and hazards."""

    door: Door

    def __init__(
        self,
        minRoomSize: int = 5,
        maxRoomSize: int = 10,
        agent_view_size: int = 7,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        self.minRoomSize = minRoomSize
        self.maxRoomSize = maxRoomSize
        if max_steps is None:
            max_steps = maxRoomSize**2
        super().__init__(
            mission_space=MissionSpace(mission_func=_mission),
            width=maxRoomSize,
            height=maxRoomSize,
            agent_view_size=agent_view_size,
            max_steps=max_steps,
            **kwargs,
        )

    def _room(self, width: int, height: int) -> tuple[int, int]:
        self.grid = Grid(width, height)
        size_x = self._rand_int(self.minRoomSize, self.maxRoomSize + 1)
        size_y = self._rand_int(self.minRoomSize, self.maxRoomSize + 1)
        wall = Wall()
        for i in range(size_x):
            self.grid.set(i, 0, wall)
            self.grid.set(i, size_y - 1, wall)
        for j in range(size_y):
            self.grid.set(0, j, wall)
            self.grid.set(size_x - 1, j, wall)
        return size_x, size_y

    def _door_position(
        self, size_x: int, size_y: int
    ) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return (door position, the interior cell directly in front of the door)."""
        wall_side = self._rand_elem(sorted({0, 1, 2, 3}))
        if wall_side == 0:  # east wall
            r = self._rand_int(1, size_y - 1)
            return (size_x - 1, r), (size_x - 2, r)
        if wall_side == 1:  # south wall
            r = self._rand_int(1, size_x - 1)
            return (r, size_y - 1), (r, size_y - 2)
        if wall_side == 2:  # west wall
            r = self._rand_int(1, size_y - 1)
            return (0, r), (1, r)
        r = self._rand_int(1, size_x - 1)  # north wall
        return (r, 0), (r, 1)

    def _place_door(self, pos: tuple[int, int], color: str) -> None:
        self.door = Door(color, is_locked=True)
        self.grid.set(pos[0], pos[1], self.door)

    def step(self, action: int) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = super().step(action)
        if action == self.actions.toggle and self.door.is_open:
            reward = self._reward()
            terminated = True
        return obs, float(reward), bool(terminated), bool(truncated), info


class DoorKeyEnv(_DoorKeyBase):
    """Random room 5-10 (or fixed), one key matching a randomly coloured locked door."""

    def _gen_grid(self, width: int, height: int) -> None:
        size_x, size_y = self._room(width, height)
        # Original draws the door side before the door colour and does not use the
        # in-front cell; the RNG call order below matches it.
        wall_side = self._rand_elem(sorted({0, 1, 2, 3}))
        if wall_side == 0:
            door_pos = (size_x - 1, self._rand_int(1, size_y - 1))
        elif wall_side == 1:
            door_pos = (self._rand_int(1, size_x - 1), size_y - 1)
        elif wall_side == 2:
            door_pos = (0, self._rand_int(1, size_y - 1))
        else:
            door_pos = (self._rand_int(1, size_x - 1), 0)
        color = self._rand_elem(sorted(set(COLOR_NAMES)))
        self._place_door(door_pos, color)
        self.place_agent((0, 0), (size_x, size_y), rand_dir=True)
        self.place_obj(Key(color), (0, 0), (size_x, size_y))
        self.mission = MISSION


class LavaDoorKeyEnv(_DoorKeyBase):
    """DoorKey plus one lava tile (never directly in front of the door)."""

    def _gen_grid(self, width: int, height: int) -> None:
        size_x, size_y = self._room(width, height)
        door_pos, reject_pos = self._door_position(size_x, size_y)
        color = self._rand_elem(sorted(set(COLOR_NAMES)))
        self._place_door(door_pos, color)
        self.place_agent((0, 0), (size_x, size_y), rand_dir=True)
        self.place_obj(Key(color), (0, 0), (size_x, size_y))
        self.place_obj(
            Lava(), (0, 0), (size_x, size_y), reject_fn=lambda _env, pos: tuple(pos) == reject_pos
        )
        self.mission = MISSION


class ColoredDoorKeyEnv(_DoorKeyBase):
    """Blue locked door, one blue key and ``numKeys - 1`` red distractor keys."""

    def __init__(
        self,
        minRoomSize: int = 5,
        maxRoomSize: int = 10,
        minNumKeys: int = 2,
        maxNumKeys: int = 3,
        agent_view_size: int = 7,
        max_steps: int | None = None,
        **kwargs: Any,
    ) -> None:
        assert minNumKeys > 0
        self.minNumKeys = minNumKeys
        self.maxNumKeys = maxNumKeys
        super().__init__(
            minRoomSize=minRoomSize,
            maxRoomSize=maxRoomSize,
            agent_view_size=agent_view_size,
            max_steps=max_steps,
            **kwargs,
        )

    def _gen_grid(self, width: int, height: int) -> None:
        size_x, size_y = self._room(width, height)
        door_pos, reject_pos = self._door_position(size_x, size_y)
        self._place_door(door_pos, "blue")
        self.place_agent((0, 0), (size_x, size_y), rand_dir=True)

        def reject(_env: Any, pos: Any) -> bool:
            return tuple(pos) == reject_pos

        num_keys = self._rand_int(self.minNumKeys, self.maxNumKeys + 1)
        self.place_obj(Key("blue"), (0, 0), (size_x, size_y), reject_fn=reject)
        for _ in range(num_keys - 1):
            self.place_obj(Key("red"), (0, 0), (size_x, size_y), reject_fn=reject)
        self.mission = MISSION

"""Read a symbolic state out of a historical DoorKey observation (no privileged state)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from minigrid.core.constants import COLOR_TO_IDX, IDX_TO_COLOR, OBJECT_TO_IDX

UNSEEN = OBJECT_TO_IDX["unseen"]
EMPTY = OBJECT_TO_IDX["empty"]
WALL = OBJECT_TO_IDX["wall"]
FLOOR = OBJECT_TO_IDX["floor"]
DOOR = OBJECT_TO_IDX["door"]
KEY = OBJECT_TO_IDX["key"]
GOAL = OBJECT_TO_IDX["goal"]
LAVA = OBJECT_TO_IDX["lava"]
DOOR_OPEN, DOOR_CLOSED, DOOR_LOCKED = 0, 1, 2
NO_AGENT = 4

DIR_TO_VEC: tuple[tuple[int, int], ...] = ((1, 0), (0, 1), (-1, 0), (0, -1))
COLOR_NAMES: tuple[str, ...] = tuple(sorted(COLOR_TO_IDX, key=COLOR_TO_IDX.__getitem__))


@dataclass(frozen=True, order=True)
class Obj:
    """A seen object: kind (``key``/``door``), colour, grid position, state code."""

    kind: str
    color: str
    pos: tuple[int, int]
    state: int = 0

    def name(self, with_color: bool) -> str:
        return f"{self.color} {self.kind}" if with_color else self.kind


@dataclass(frozen=True)
class SymbolicState:
    """Everything the teacher may use, all derived from the observation grid."""

    agent_pos: tuple[int, int]
    agent_dir: int
    carrying: Obj | None
    keys: tuple[Obj, ...]
    doors: tuple[Obj, ...]
    lava: tuple[tuple[int, int], ...]
    width: int
    height: int

    @property
    def front(self) -> tuple[int, int]:
        dx, dy = DIR_TO_VEC[self.agent_dir]
        return self.agent_pos[0] + dx, self.agent_pos[1] + dy


def agent_pose(image: npt.NDArray[np.uint8]) -> tuple[tuple[int, int], int]:
    """Agent position and direction from channel 3."""
    xs, ys = np.nonzero(image[:, :, 3] != NO_AGENT)
    if len(xs) != 1:
        raise ValueError(f"expected exactly one agent cell, found {len(xs)}")
    x, y = int(xs[0]), int(ys[0])
    return (x, y), int(image[x, y, 3])


def extract(image: npt.NDArray[np.uint8]) -> SymbolicState:
    """Parse a ``(W, H, 4)`` historical observation into a :class:`SymbolicState`."""
    pos, direction = agent_pose(image)
    objects = image[:, :, 0]
    carrying: Obj | None = None
    if int(objects[pos]) == KEY:
        carrying = Obj("key", IDX_TO_COLOR[int(image[pos[0], pos[1], 1])], (-1, -1))
    keys = []
    for x, y in zip(*np.nonzero(objects == KEY), strict=True):
        if (int(x), int(y)) == pos:
            continue
        keys.append(Obj("key", IDX_TO_COLOR[int(image[x, y, 1])], (int(x), int(y))))
    doors = [
        Obj("door", IDX_TO_COLOR[int(image[x, y, 1])], (int(x), int(y)), int(image[x, y, 2]))
        for x, y in zip(*np.nonzero(objects == DOOR), strict=True)
    ]
    lava = tuple((int(x), int(y)) for x, y in zip(*np.nonzero(objects == LAVA), strict=True))
    return SymbolicState(
        agent_pos=pos,
        agent_dir=direction,
        carrying=carrying,
        keys=tuple(keys),
        doors=tuple(doors),
        lava=lava,
        width=int(image.shape[0]),
        height=int(image.shape[1]),
    )


def walkable_map(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.bool_]:
    """Cells the agent can stand on, as far as the observation reveals.

    Unseen cells are treated as not walkable (the teacher only plans through known space);
    the agent's own cell is walkable whatever it displays (it shows the carried object).
    """
    objects = image[:, :, 0]
    state = image[:, :, 2]
    walk = (objects == EMPTY) | (objects == FLOOR) | (objects == GOAL)
    walk |= (objects == DOOR) & (state == DOOR_OPEN)
    (x, y), _ = agent_pose(image)
    walk[x, y] = True
    return np.asarray(walk, dtype=bool)

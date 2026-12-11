"""Historical (memory-accumulating) partial observation for MiniGrid.

Derived from LLM4Teach ``env/historicalobs.py`` (Apache-2.0,
https://github.com/ZJLAB-AMMI/LLM4Teach). Changes: type annotations, module layout,
and the shallow grid copy from this repository's ``legacy/env/historicalobs.py``.
The visibility propagation and the observation encoding are unchanged.

Observation ``image`` has shape ``(width, height, 4)``: MiniGrid's
``(object, colour, state)`` encoding of every tile seen so far in this episode (unseen
tiles are ``0``), plus a fourth channel holding the agent direction at the agent's
cell and ``4`` everywhere else.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
from gymnasium import spaces
from minigrid.core.grid import Grid
from minigrid.core.mission import MissionSpace
from minigrid.core.world_object import Wall, WorldObj
from minigrid.minigrid_env import MiniGridEnv

NO_AGENT = 4


def shallow_grid_copy(original: Grid) -> Grid:
    """Copy the cell list without deep-copying world objects (objects are not mutated)."""
    new = Grid.__new__(Grid)
    new.width = original.width
    new.height = original.height
    new.grid = list(original.grid)
    return new


class FlexibleGrid(Grid):  # type: ignore[misc]
    """A grid slice in world orientation with LLM4Teach's line-of-sight propagation."""

    def __init__(self, width: int, height: int) -> None:
        assert width >= 1
        assert height >= 1
        self.width: int = width
        self.height: int = height
        self.grid: list[WorldObj | None] = [None] * (width * height)
        self.mask: npt.NDArray[np.bool_] = np.zeros((width, height), dtype=bool)

    def _blocks(self, i: int, j: int) -> bool:
        cell = self.get(i, j)
        return bool(cell is not None and not cell.see_behind())

    def looking_vertical(self, i: int, direction: int, out_of_bound: bool) -> None:
        for j in range(0, self.height - 1):  # north to south
            if not self.mask[i, j] or self._blocks(i, j):
                continue
            self.mask[i, j + 1] = True
            if not out_of_bound:
                self.mask[i + direction, j] = True
                self.mask[i + direction, j + 1] = True
        for j in reversed(range(1, self.height)):  # south to north
            if not self.mask[i, j] or self._blocks(i, j):
                continue
            self.mask[i, j - 1] = True
            if not out_of_bound:
                self.mask[i + direction, j] = True
                self.mask[i + direction, j - 1] = True

    def looking_horizontal(self, j: int, direction: int, out_of_bound: bool) -> None:
        for i in range(0, self.width - 1):  # west to east
            if not self.mask[i, j] or self._blocks(i, j):
                continue
            self.mask[i + 1, j] = True
            if not out_of_bound:
                self.mask[i, j + direction] = True
                self.mask[i + 1, j + direction] = True
        for i in reversed(range(1, self.width)):  # east to west
            if not self.mask[i, j] or self._blocks(i, j):
                continue
            self.mask[i - 1, j] = True
            if not out_of_bound:
                self.mask[i, j + direction] = True
                self.mask[i - 1, j + direction] = True

    def process_vis(self, agent_pos: tuple[int, int], agent_dir: int) -> npt.NDArray[np.bool_]:
        self.mask[agent_pos[0], agent_pos[1]] = True
        if agent_dir == 0:  # east
            for i in range(0, self.width):
                self.looking_vertical(i, 1, i == self.width - 1)
        elif agent_dir == 2:  # west
            for i in reversed(range(0, self.width)):
                self.looking_vertical(i, -1, i == 0)
        elif agent_dir == 1:  # south
            for j in range(0, self.height):
                self.looking_horizontal(j, 1, j == self.height - 1)
        elif agent_dir == 3:  # north
            for j in reversed(range(0, self.height)):
                self.looking_horizontal(j, -1, j == 0)
        return self.mask


class HistoricalObsEnv(MiniGridEnv):  # type: ignore[misc]
    """MiniGrid env whose observation accumulates every tile seen in the episode."""

    def __init__(
        self,
        mission_space: MissionSpace,
        width: int | None = None,
        height: int | None = None,
        max_steps: int = 100,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            mission_space=mission_space,
            width=width,
            height=height,
            max_steps=max_steps,
            **kwargs,
        )
        image_space = spaces.Box(low=0, high=255, shape=(self.width, self.height, 4), dtype="uint8")
        self.observation_space = spaces.Dict(
            {"image": image_space, "mission": self.observation_space["mission"]}
        )
        self.mask: npt.NDArray[np.bool_] = np.zeros((self.width, self.height), dtype=bool)

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed, options=options)
        self.mask = np.zeros((self.width, self.height), dtype=bool)
        self._accumulate_view()
        return self.gen_obs(), {}

    def slice_grid(self, top_x: int, top_y: int, width: int, height: int) -> FlexibleGrid:
        vis_grid = FlexibleGrid(width, height)
        for j in range(height):
            for i in range(width):
                x, y = top_x + i, top_y + j
                if 0 <= x < self.grid.width and 0 <= y < self.grid.height:
                    v = self.grid.get(x, y)
                else:
                    v = Wall()
                vis_grid.set(i, j, v)
        return vis_grid

    def get_view_exts(
        self, agent_view_size: int | None = None, clip: bool = False
    ) -> tuple[int, int, int, int]:
        top_x, top_y, bot_x, bot_y = super().get_view_exts(agent_view_size)
        if clip:
            top_x, top_y = max(0, top_x), max(0, top_y)
            bot_x, bot_y = min(bot_x, self.width), min(bot_y, self.height)
        return int(top_x), int(top_y), int(bot_x), int(bot_y)

    def _accumulate_view(self) -> None:
        top_x, top_y, bot_x, bot_y = self.get_view_exts(None, clip=True)
        vis_grid = self.slice_grid(top_x, top_y, bot_x - top_x, bot_y - top_y)
        if not self.see_through_walls:
            vis_mask = vis_grid.process_vis(
                (int(self.agent_pos[0]) - top_x, int(self.agent_pos[1]) - top_y),
                int(self.agent_dir),
            )
        else:
            vis_mask = np.ones((bot_x - top_x, bot_y - top_y), dtype=bool)
        self.mask[top_x:bot_x, top_y:bot_y] |= vis_mask

    def gen_hist_obs_grid(self) -> Grid:
        grid = shallow_grid_copy(self.grid)
        self._accumulate_view()
        # The agent sees what it is carrying in its own cell.
        grid.set(int(self.agent_pos[0]), int(self.agent_pos[1]), self.carrying)
        return grid

    def gen_obs(self) -> dict[str, Any]:
        grid = self.gen_hist_obs_grid()
        image = grid.encode(self.mask)
        agent_layer = np.full((self.width, self.height), NO_AGENT, dtype=np.uint8)
        agent_layer[int(self.agent_pos[0]), int(self.agent_pos[1])] = int(self.agent_dir)
        obs_image = np.concatenate((image, agent_layer[:, :, None]), axis=2)
        return {"image": obs_image, "mission": self.mission}

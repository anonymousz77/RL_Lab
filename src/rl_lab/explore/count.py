"""Count-based exploration bonus: beta / sqrt(N(k)) over a compact pose key."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from rl_lab.envs.symbolic import DOOR, DOOR_OPEN, KEY, NO_AGENT

PoseKey = tuple[int, int, int, int, int, int]


def pose_key(image: npt.NDArray[np.uint8]) -> PoseKey:
    """(x, y, dir, carried object code, carried colour code, any door open)."""
    xs, ys = np.nonzero(image[:, :, 3] != NO_AGENT)
    x, y = int(xs[0]), int(ys[0])
    direction = int(image[x, y, 3])
    obj = int(image[x, y, 0])
    carried, color = (obj, int(image[x, y, 1])) if obj == KEY else (0, 0)
    door_open = int(bool(((image[:, :, 0] == DOOR) & (image[:, :, 2] == DOOR_OPEN)).any()))
    return (x, y, direction, carried, color, door_open)


class CountBonus:
    """Global visit counts over training; the bonus decays as states are revisited."""

    def __init__(self, beta: float) -> None:
        self.beta = beta
        self.counts: dict[PoseKey, int] = {}

    def __call__(self, next_images: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        out = np.zeros(len(next_images), dtype=np.float32)
        for i, image in enumerate(next_images):
            k = pose_key(image)
            n = self.counts.get(k, 0) + 1
            self.counts[k] = n
            out[i] = self.beta / np.sqrt(n)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {"beta": self.beta, "counts": dict(self.counts)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.beta = float(state["beta"])
        self.counts = dict(state["counts"])

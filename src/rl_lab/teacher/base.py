"""Interface between the training loop and teacher plug-ins."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from rl_lab.envs.vector import StepResult


class Teacher(Protocol):
    """A teacher maps observations to action distributions and may learn from episodes."""

    def probs(self, obs: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        """Teacher distribution ``(N, A)`` for a batch of observations."""
        ...

    def observe(
        self, obs: npt.NDArray[np.uint8], actions: npt.NDArray[np.int64], result: StepResult
    ) -> None:
        """Record one vector step (used by Reflexion to summarise failed episodes)."""
        ...

    def end_update(self, update: int) -> None:
        """Called after every PPO update (Reflexion cadence)."""
        ...

    def stats(self) -> dict[str, float]:
        """Cumulative counters for the metrics table (LLM accounting, memory size, ...)."""
        ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def close(self) -> None: ...

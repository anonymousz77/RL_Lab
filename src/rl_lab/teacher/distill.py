"""Distillation-coefficient schedules lambda(t) for the KL(pi_T || pi_theta) term."""

from __future__ import annotations

from dataclasses import dataclass

from rl_lab.config import DistillConfig


@dataclass
class DistillSchedule:
    """Stateful schedule; ``step`` is called once per PPO update."""

    cfg: DistillConfig
    total_updates: int
    coef: float = -1.0
    update: int = 0

    def __post_init__(self) -> None:
        if self.coef < 0:
            self.coef = self.cfg.coef0

    @property
    def anneal_updates(self) -> int:
        return max(1, round(self.cfg.anneal_frac * self.total_updates))

    def step(self, recent_success: float) -> float:
        """Advance one update and return the coefficient for the *next* update."""
        self.update += 1
        c = self.cfg
        if c.schedule == "constant":
            self.coef = c.coef0
        elif c.schedule == "linear":
            self.coef = max(0.0, c.coef0 * (1.0 - self.update / self.anneal_updates))
        elif c.schedule == "exponential":
            # Geometric decay from coef0 to `floor` over the anneal horizon, then off.
            if self.update >= self.anneal_updates or c.coef0 == 0.0:
                self.coef = 0.0
            else:
                ratio = c.floor / c.coef0
                self.coef = c.coef0 * ratio ** (self.update / self.anneal_updates)
        else:  # adaptive (LLM4Teach-style competence-triggered decay)
            base = c.coef0 / self.anneal_updates
            multiplier = 3.0 if recent_success >= 0.3 else 2.0 if recent_success >= 0.1 else 1.0
            self.coef = max(0.0, self.coef - base * multiplier)
        return self.coef

    def state_dict(self) -> dict[str, float | int]:
        return {"coef": self.coef, "update": self.update}

    def load_state_dict(self, state: dict[str, float | int]) -> None:
        self.coef = float(state["coef"])
        self.update = int(state["update"])

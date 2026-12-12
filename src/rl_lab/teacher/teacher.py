"""The DoorKey teacher: observation -> plan distribution -> option actions -> pi_T(a|s)."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from rl_lab.config import ReflexionConfig
from rl_lab.envs.symbolic import SymbolicState, extract
from rl_lab.envs.vector import StepResult
from rl_lab.reflexion.memory import LessonMemory
from rl_lab.reflexion.reflector import EpisodeTracker, Reflector
from rl_lab.teacher.describe import describe
from rl_lab.teacher.options import OptionRunner
from rl_lab.teacher.planners import LLMPlanner, Planner
from rl_lab.train.trainer import EventLog


class DoorKeyTeacher:
    def __init__(
        self,
        planner: Planner,
        with_colors: bool,
        eps: float,
        num_envs: int,
        events: EventLog,
        n_actions: int = 7,
        reflector: Reflector | None = None,
        memory: LessonMemory | None = None,
        reflexion_cfg: ReflexionConfig | None = None,
    ) -> None:
        self.planner = planner
        self.with_colors = with_colors
        self.eps = eps
        self.n_actions = n_actions
        self.events = events
        self.options = OptionRunner()
        self.reflector = reflector
        self.memory = memory
        self.reflexion_cfg = reflexion_cfg
        self.tracker = EpisodeTracker(num_envs, with_colors) if reflector else None
        self.steps = 0
        self.exhausted = 0  # plans with no unfinished step (uniform contribution)
        self._last_states: list[SymbolicState] | None = None

    def probs(self, obs: npt.NDArray[np.uint8]) -> npt.NDArray[np.float32]:
        n, a_count = obs.shape[0], self.n_actions
        out = np.empty((n, a_count), dtype=np.float32)
        states: list[SymbolicState] = []
        for i in range(n):
            state = extract(obs[i])
            desc = describe(state, self.with_colors)
            dist = self.planner.plan(state, desc)
            p = np.zeros(a_count, dtype=np.float64)
            for plan, weight in zip(dist.plans, dist.probs, strict=True):
                actions = self.options.act_set(plan, obs[i], state)
                if actions is None:
                    p += weight / a_count
                    self.exhausted += 1
                else:
                    p[list(actions)] += weight / len(actions)
            out[i] = (1.0 - self.eps) * p + self.eps / a_count
            if self.tracker is not None:
                self.tracker.situation(i, desc, ", ".join(str(s) for s in dist.top()))
            states.append(state)
        self._last_states = states
        self.steps += n
        if isinstance(self.planner, LLMPlanner):
            for event in self.planner.drain_events():
                self.events.write("plan", step=self.steps, **event)
        return out

    def observe(
        self, obs: npt.NDArray[np.uint8], actions: npt.NDArray[np.int64], result: StepResult
    ) -> None:
        states, self._last_states = self._last_states, None
        if self.tracker is None or states is None:
            return
        for i, before in enumerate(states):
            after = extract(result.final_obs.get(i, result.obs[i]))
            self.tracker.transition(i, before, int(actions[i]), after)
        for ep in result.episodes:
            self.tracker.end(ep.env_index, ep.outcome, ep.length)

    def end_update(self, update: int) -> None:
        cfg, tracker, reflector = self.reflexion_cfg, self.tracker, self.reflector
        if cfg is None or tracker is None or reflector is None or self.memory is None:
            return
        if update % cfg.reflect_every or reflector.reflections >= cfg.max_reflections:
            return
        if tracker.pending is None:
            return
        summary, tracker.pending = tracker.pending, None
        lesson, outcome = reflector.reflect(summary)
        self.events.write(
            "reflection",
            update=update,
            step=self.steps,
            summary=summary,
            lesson=lesson,
            outcome=outcome,
            memory=self.memory.lessons(),
            memory_version=self.memory.version,
        )

    def stats(self) -> dict[str, float]:
        out = {
            "teacher/steps": float(self.steps),
            "teacher/exhausted_plans": float(self.exhausted),
            "teacher/bfs_runs": float(self.options.bfs_runs),
            "teacher/bfs_hits": float(self.options.bfs_hits),
            **self.planner.stats(),
        }
        if self.reflector is not None:
            out.update(self.reflector.stats())
        if self.tracker is not None:
            out["reflexion/failed_episodes"] = float(self.tracker.failed_episodes)
        return out

    def state_dict(self) -> dict[str, Any]:
        return {
            "planner": self.planner.state_dict(),
            "steps": self.steps,
            "exhausted": self.exhausted,
            "bfs": (self.options.bfs_runs, self.options.bfs_hits),
            "memory": self.memory.state_dict() if self.memory else None,
            "reflector": self.reflector.state_dict() if self.reflector else None,
            "tracker": self.tracker,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.planner.load_state_dict(state["planner"])
        self.steps = int(state["steps"])
        self.exhausted = int(state["exhausted"])
        self.options.bfs_runs, self.options.bfs_hits = state["bfs"]
        if self.memory is not None and state["memory"] is not None:
            self.memory.load_state_dict(state["memory"])
        if self.reflector is not None and state["reflector"] is not None:
            self.reflector.load_state_dict(state["reflector"])
        if state["tracker"] is not None:
            self.tracker = state["tracker"]

    def close(self) -> None:
        self.planner.close()

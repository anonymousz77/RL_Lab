"""Episode summaries for failed episodes and the LLM reflector that turns them into lessons."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from rl_lab.config import ReflexionConfig
from rl_lab.envs.symbolic import SymbolicState
from rl_lab.envs.vector import Outcome
from rl_lab.llm.gateway import Gateway
from rl_lab.reflexion.memory import LessonMemory
from rl_lab.teacher.options import PICKUP, TOGGLE
from rl_lab.teacher.planners import TASK_RULES

MAX_TRACE_LINES = 12
OUTCOME_TEXT = {
    Outcome.TIMEOUT: "time ran out before the door was opened",
    Outcome.LAVA: "the agent stepped into lava and the episode ended",
}


@dataclass
class EpisodeTrace:
    lines: list[str] = field(default_factory=list)
    last_description: str | None = None

    def add(self, line: str) -> None:
        if not self.lines or self.lines[-1] != line:
            self.lines.append(line)


def _name(obj: Any, with_colors: bool) -> str:
    return f"<{obj.name(with_colors)}>"


class EpisodeTracker:
    """Keeps a compact symbolic trace per environment while the teacher is active."""

    def __init__(self, num_envs: int, with_colors: bool) -> None:
        self.with_colors = with_colors
        self.traces = [EpisodeTrace() for _ in range(num_envs)]
        self.pending: str | None = None  # most recent failed-episode summary
        self.failed_episodes = 0

    def situation(self, i: int, description: str, plan_text: str) -> None:
        tr = self.traces[i]
        if description != tr.last_description:
            tr.add(f"{description} Teacher plan: {plan_text}.")
            tr.last_description = description

    def transition(
        self, i: int, before: SymbolicState, action: int, after: SymbolicState | None
    ) -> None:
        if after is None:
            return
        tr = self.traces[i]
        if action == PICKUP and before.carrying is None and after.carrying is not None:
            tr.add(f"picked up {_name(after.carrying, self.with_colors)}")
        if before.carrying is not None and after.carrying is None:
            tr.add(f"dropped {_name(before.carrying, self.with_colors)}")
        if action == TOGGLE:
            door = next((d for d in before.doors if d.pos == before.front), None)
            if door is not None and door.state == 2:
                held = _name(before.carrying, self.with_colors) if before.carrying else "<nothing>"
                tr.add(f"tried to open {_name(door, self.with_colors)} while holding {held}")

    def end(self, i: int, outcome: Outcome, length: int) -> None:
        tr = self.traces[i]
        if outcome != Outcome.SUCCESS and tr.lines:
            self.failed_episodes += 1
            trace = tr.lines[-MAX_TRACE_LINES:]
            body = "\n".join(f"{n + 1}. {line}" for n, line in enumerate(trace))
            self.pending = f"Outcome: {OUTCOME_TEXT[outcome]} ({length} steps).\nTrace:\n{body}"
        self.traces[i] = EpisodeTrace()


_LESSON_OK = re.compile(r"^[A-Za-z0-9<>,.;:'()\- ]+$")


class Reflector:
    """Asks the LLM for one short lesson about a failed episode."""

    def __init__(
        self, gateway: Gateway, cfg: ReflexionConfig, memory: LessonMemory, with_colors: bool
    ) -> None:
        self.gateway = gateway
        self.cfg = cfg
        self.memory = memory
        self.with_colors = with_colors
        self.reflections = 0
        self.outcomes: dict[str, int] = {"added": 0, "duplicate": 0, "evicted": 0, "rejected": 0}
        self.schema: dict[str, Any] = {
            "type": "object",
            "properties": {"lesson": {"type": "string", "maxLength": 240}},
            "required": ["lesson"],
            "additionalProperties": False,
        }

    def _validate(self, data: Any) -> str:
        if not isinstance(data, dict) or not isinstance(data.get("lesson"), str):
            raise ValueError("missing lesson")
        lesson = " ".join(data["lesson"].split())
        words = lesson.split()
        if not 3 <= len(words) <= self.cfg.max_lesson_words:
            raise ValueError(f"lesson must have 3..{self.cfg.max_lesson_words} words")
        if not _LESSON_OK.match(lesson):
            raise ValueError("lesson contains unexpected characters")
        return lesson

    def system_prompt(self) -> str:
        objects = "<colour key>, <colour door>" if self.with_colors else "<key>, <door>"
        return "\n".join(
            [
                TASK_RULES,
                "A teacher planner suggests plans to a learning agent. You review one failed "
                "episode (the situations the agent saw, the teacher's plan in each, and what "
                f"happened) and write one lesson of at most {self.cfg.max_lesson_words} words "
                "that would help the planner choose better plans next time.",
                f"Refer to objects as {objects}. Do not repeat an existing lesson.",
                'Reply with JSON {"lesson": "<lesson>"}.',
            ]
        )

    def reflect(self, summary: str) -> tuple[str | None, str]:
        existing = self.memory.lessons()
        listed = "\n".join(f"- {lesson}" for lesson in existing) if existing else "(none)"
        result = self.gateway.request(
            purpose="reflector",
            system=self.system_prompt(),
            user=f"Existing lessons:\n{listed}\n\nFailed episode:\n{summary}",
            schema=self.schema,
            validate=self._validate,
            fallback="",
            sample_idx=0,
            temperature=self.cfg.temperature,
            max_tokens=160,
        )
        self.reflections += 1
        if not result.value:
            self.outcomes["rejected"] += 1
            return None, "rejected"
        outcome = self.memory.add(result.value)
        self.outcomes[outcome] += 1
        return result.value, outcome

    def stats(self) -> dict[str, float]:
        return {
            "reflexion/reflections": float(self.reflections),
            "reflexion/memory_size": float(len(self.memory.items)),
            "reflexion/memory_version": float(self.memory.version),
            **{f"reflexion/{k}": float(v) for k, v in self.outcomes.items()},
        }

    def state_dict(self) -> dict[str, Any]:
        return {"reflections": self.reflections, "outcomes": dict(self.outcomes)}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.reflections = int(state["reflections"])
        self.outcomes = dict(state["outcomes"])

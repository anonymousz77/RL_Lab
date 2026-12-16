"""Planners map a symbolic situation to a distribution over plans.

``OraclePlanner`` is the hand-written upper bound (no LLM). ``LLMPlanner`` follows
LLM4Teach: it samples ``n_samples`` plans from the LLM through the gateway and uses their
empirical frequencies as a soft teacher. Plans are memoised per run by
``(description, memory version)``, so the LLM is asked only for new situations.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Protocol

from rl_lab.config import PlannerConfig
from rl_lab.envs.symbolic import Obj, SymbolicState
from rl_lab.llm.gateway import Gateway
from rl_lab.teacher.grammar import (
    GrammarError,
    ObjectRef,
    Plan,
    Step,
    Verb,
    parse_plan,
    step_vocabulary,
)

EXPLORE_PLAN: Plan = (Step(Verb.EXPLORE),)


@dataclass(frozen=True)
class PlanDistribution:
    plans: tuple[Plan, ...]
    probs: tuple[float, ...]
    source: str  # "oracle" | "llm" | "fallback" | "mixed"

    def top(self) -> Plan:
        return self.plans[max(range(len(self.probs)), key=self.probs.__getitem__)]

    def as_json(self) -> list[dict[str, Any]]:
        return [
            {"plan": [str(s) for s in p], "p": round(q, 4)}
            for p, q in zip(self.plans, self.probs, strict=True)
        ]


class Planner(Protocol):
    def plan(self, state: SymbolicState, description: str) -> PlanDistribution: ...

    def stats(self) -> dict[str, float]: ...

    def state_dict(self) -> dict[str, Any]: ...

    def load_state_dict(self, state: dict[str, Any]) -> None: ...

    def close(self) -> None: ...


def _ref(obj: Obj, with_colors: bool) -> ObjectRef:
    return ObjectRef(obj.kind, obj.color if with_colors else None)


class OraclePlanner:
    """Correct plan from the symbolic state, with the variant's rules hard-coded."""

    def __init__(self, with_colors: bool, door_color: str | None = None) -> None:
        self.with_colors = with_colors
        self.door_color = door_color  # known rule (e.g. ColoredDoorKey: the door is blue)
        self.queries = 0

    def plan(self, state: SymbolicState, description: str) -> PlanDistribution:
        self.queries += 1
        door = state.doors[0] if state.doors else None
        target = door.color if door else self.door_color
        door_ref = ObjectRef("door", target if self.with_colors else None)

        def correct(key: Obj) -> bool:
            return target is None or key.color == target

        steps: list[Step] = []
        carrying = state.carrying
        if carrying is not None and not correct(carrying):
            steps.append(Step(Verb.DROP, _ref(carrying, self.with_colors)))
            carrying = None
        if carrying is not None:
            if door is None:
                steps.append(Step(Verb.EXPLORE))
            steps += [Step(Verb.GO_TO, door_ref), Step(Verb.OPEN, door_ref)]
        else:
            key = next((k for k in state.keys if correct(k)), None)
            if key is None:
                steps.append(Step(Verb.EXPLORE))
            else:
                ref = _ref(key, self.with_colors)
                steps += [Step(Verb.GO_TO, ref), Step(Verb.PICK_UP, ref)]
        return PlanDistribution((tuple(steps),), (1.0,), "oracle")

    def stats(self) -> dict[str, float]:
        return {"planner/queries": float(self.queries)}

    def state_dict(self) -> dict[str, Any]:
        return {"queries": self.queries}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.queries = int(state["queries"])

    def close(self) -> None:
        return None


TASK_RULES = (
    "You plan for an agent in a 2D grid room. The agent's task is to open the locked door. "
    "The door can only be opened while the agent holds a key of the same colour as the door. "
    "The agent can hold one object at a time; it must drop what it holds before picking up "
    "something else. The agent sees only nearby tiles and remembers everything it has seen."
)


class LessonSource(Protocol):
    @property
    def version(self) -> int: ...

    def lessons(self) -> list[str]: ...


class LLMPlanner:
    """LLM4Teach planner: n sampled plans -> empirical plan distribution."""

    def __init__(
        self,
        gateway: Gateway,
        cfg: PlannerConfig,
        with_colors: bool,
        door_rule: str | None = None,
        memory: LessonSource | None = None,
    ) -> None:
        self.gateway = gateway
        self.cfg = cfg
        self.with_colors = with_colors
        self.door_rule = door_rule
        self.memory = memory
        self.table: dict[tuple[str, int], PlanDistribution] = {}
        self.queries = 0
        self.outage_fallbacks = 0
        self.vocab = step_vocabulary(with_colors)
        self.schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string", "maxLength": 300},
                "plan": {
                    "type": "array",
                    "items": {"type": "string", "enum": self.vocab},
                    "minItems": 1,
                    "maxItems": 5,
                },
            },
            "required": ["reasoning", "plan"],
            "additionalProperties": False,
        }
        self.events: list[dict[str, Any]] = []

    def system_prompt(self) -> str:
        objects = "<key>, <door>"
        if self.with_colors:
            objects = "<colour key>, <colour door> (for example <blue key>, <red key>, <blue door>)"
        parts = [
            TASK_RULES,
            *([self.door_rule] if self.door_rule else []),
            "Plan steps you may use, in order: explore; go to <object>; pick up <object>; "
            f"open <object>; drop <object>. Objects: {objects}.",
            'Reply with JSON {"reasoning": "<one short sentence>", "plan": [steps]} giving '
            "the next steps in order (at most 5).",
            "Example. Situation: Agent sees <key>, holds <nothing>. Reply: "
            '{"reasoning": "Get the key before going to the door.", '
            '"plan": ["go to <key>", "pick up <key>"]}',
        ]
        lessons = self.memory.lessons() if self.memory else []
        if lessons:
            parts.append(
                "Lessons from earlier attempts:\n" + "\n".join(f"- {lesson}" for lesson in lessons)
            )
        return "\n".join(parts)

    def _validate(self, data: Any) -> Plan:
        if not isinstance(data, dict) or not isinstance(data.get("plan"), list):
            raise ValueError("missing plan list")
        if not isinstance(data.get("reasoning", ""), str) or len(data.get("reasoning", "")) > 600:
            raise ValueError("bad reasoning field")
        try:
            plan = parse_plan([str(s) for s in data["plan"]])
        except GrammarError as exc:
            raise ValueError(str(exc)) from exc
        if not self.with_colors and any(s.obj is not None and s.obj.color for s in plan):
            raise ValueError("colours are not used in this task")
        return plan

    def plan(self, state: SymbolicState, description: str) -> PlanDistribution:
        return self.plan_for(description)

    def plan_for(self, description: str) -> PlanDistribution:
        """The plan distribution for a situation; the LLM sees only its description."""
        version = self.memory.version if self.memory else 0
        key = (description, version)
        cached = self.table.get(key)
        if cached is not None:
            return cached
        self.queries += 1
        system = self.system_prompt()
        user = f"Situation: {description}"
        results = [
            self.gateway.request(
                purpose="planner",
                system=system,
                user=user,
                schema=self.schema,
                validate=self._validate,
                fallback=EXPLORE_PLAN,
                sample_idx=k,
                temperature=self.cfg.temperature,
                max_tokens=self.cfg.max_tokens,
            )
            for k in range(self.cfg.n_samples)
        ]
        counts = Counter(r.value for r in results)
        sources = {r.source for r in results}
        source = (
            "fallback"
            if sources == {"fallback"}
            else "llm"
            if "fallback" not in sources
            else "mixed"
        )
        plans = tuple(sorted(counts, key=lambda p: (-counts[p], [str(s) for s in p])))
        total = sum(counts.values())
        dist = PlanDistribution(plans, tuple(counts[p] / total for p in plans), source)
        # Invalid replies are deterministic for a fixed prompt and seed, so they are memoised
        # like any answer. A fallback caused by the backend being unreachable is not: the same
        # situation is asked again the next time it occurs (each ask already retried with backoff).
        transient = any(r.source == "fallback" and r.reason == "unavailable" for r in results)
        if transient:
            self.outage_fallbacks += 1
        else:
            self.table[key] = dist
        self.events.append(
            {
                "description": description,
                "memory_version": version,
                "plans": dist.as_json(),
                "source": source,
                "sources": sorted(r.source for r in results),
                "latency_s": round(sum(r.latency_s for r in results), 3),
            }
        )
        return dist

    def drain_events(self) -> list[dict[str, Any]]:
        out, self.events = self.events, []
        return out

    def stats(self) -> dict[str, float]:
        return {
            "planner/queries": float(self.queries),
            "planner/table_size": float(len(self.table)),
            "planner/outage_fallbacks": float(self.outage_fallbacks),
            **self.gateway.acct.summary(),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "table": dict(self.table),
            "queries": self.queries,
            "outage_fallbacks": self.outage_fallbacks,
            "acct": self.gateway.acct.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.table = dict(state["table"])
        self.queries = int(state["queries"])
        self.outage_fallbacks = int(state.get("outage_fallbacks", 0))
        self.gateway.acct.load_state_dict(state["acct"])

    def close(self) -> None:
        self.gateway.close()

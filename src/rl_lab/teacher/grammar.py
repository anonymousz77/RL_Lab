"""Plan grammar for the teacher's option vocabulary.

Re-implemented (typed, no I/O side effects) from this repository's
``legacy/utils/symbolic_parser.py``, which extends the plan vocabulary of LLM4Teach
``planner.py``/``mediator.py`` (Apache-2.0)::

    PLAN   := STEP ("," STEP)*
    STEP   := "explore" | VERB " " OBJECT
    VERB   := "go to" | "pick up" | "open" | "drop"
    OBJECT := "<" [COLOR " "] KIND ">"
    KIND   := "key" | "door"
    COLOR  := "red" | "green" | "blue" | "purple" | "yellow" | "grey"

Verbs only take objects they can act on: ``pick up``/``drop`` take keys, ``open`` takes
doors, ``go to`` takes either.

LLM output is parsed as data and checked against this grammar; nothing is evaluated.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

COLORS: tuple[str, ...] = ("red", "green", "blue", "purple", "yellow", "grey")
KINDS: tuple[str, ...] = ("key", "door")
MAX_STEPS = 8


class Verb(StrEnum):
    EXPLORE = "explore"
    GO_TO = "go to"
    PICK_UP = "pick up"
    OPEN = "open"
    DROP = "drop"


@dataclass(frozen=True, order=True)
class ObjectRef:
    kind: str
    color: str | None = None

    def __str__(self) -> str:
        return f"<{self.color} {self.kind}>" if self.color else f"<{self.kind}>"

    def matches(self, kind: str, color: str) -> bool:
        return self.kind == kind and (self.color is None or self.color == color)


@dataclass(frozen=True, order=True)
class Step:
    verb: Verb
    obj: ObjectRef | None = None

    def __str__(self) -> str:
        return self.verb.value if self.obj is None else f"{self.verb.value} {self.obj}"


Plan = tuple[Step, ...]
ALLOWED_KINDS: dict[Verb, tuple[str, ...]] = {
    Verb.GO_TO: ("key", "door"),
    Verb.PICK_UP: ("key",),
    Verb.DROP: ("key",),
    Verb.OPEN: ("door",),
}


class GrammarError(ValueError):
    """A plan or step that does not follow the grammar."""


_STEP_RE = re.compile(r"^(go to|pick up|open|drop)\s*<\s*([a-z ]+?)\s*>$")


def _normalise(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\s+", " ", text)
    return re.sub(r"[.!?;]+$", "", text).strip()


def parse_object(text: str) -> ObjectRef:
    words = text.split()
    if len(words) == 1 and words[0] in KINDS:
        return ObjectRef(words[0])
    if len(words) == 2 and words[0] in COLORS and words[1] in KINDS:
        return ObjectRef(words[1], words[0])
    raise GrammarError(f"unknown object <{text}>")


def parse_step(text: str) -> Step:
    s = _normalise(text)
    if not s:
        raise GrammarError("empty step")
    if s == "explore":
        return Step(Verb.EXPLORE)
    m = _STEP_RE.match(s)
    if m is None:
        raise GrammarError(f"not a valid step: {text!r}")
    verb, obj = Verb(m.group(1)), parse_object(m.group(2))
    if obj.kind not in ALLOWED_KINDS[verb]:
        raise GrammarError(f"cannot {verb.value} a {obj.kind}")
    return Step(verb, obj)


def parse_plan(steps: str | list[str] | tuple[str, ...]) -> Plan:
    """Parse a plan given as a comma-separated string or a list of step strings.

    Consecutive duplicate steps are collapsed. Raises :class:`GrammarError` on any
    invalid step (no partial acceptance: the gateway re-asks instead).
    """
    items = steps.split(",") if isinstance(steps, str) else list(steps)
    items = [i for i in items if _normalise(i)]
    if not items:
        raise GrammarError("empty plan")
    if len(items) > MAX_STEPS:
        raise GrammarError(f"plan longer than {MAX_STEPS} steps")
    plan: list[Step] = []
    for item in items:
        step = parse_step(item)
        if not plan or plan[-1] != step:
            plan.append(step)
    return tuple(plan)


def format_plan(plan: Plan) -> list[str]:
    return [str(s) for s in plan]


def step_vocabulary(with_colors: bool) -> list[str]:
    """Every valid step string (used as the JSON-schema enum for constrained decoding)."""
    objects = [ObjectRef(k) for k in KINDS]
    if with_colors:
        objects += [ObjectRef(k, c) for k in KINDS for c in COLORS]
    vocab = [Verb.EXPLORE.value]
    for verb in (Verb.GO_TO, Verb.PICK_UP, Verb.OPEN, Verb.DROP):
        vocab += [str(Step(verb, o)) for o in objects if o.kind in ALLOWED_KINDS[verb]]
    return vocab

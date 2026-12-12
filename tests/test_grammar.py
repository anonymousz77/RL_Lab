"""Plan grammar: property tests (valid plans always parse; arbitrary text never crashes)."""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rl_lab.teacher.grammar import (
    COLORS,
    GrammarError,
    ObjectRef,
    Step,
    Verb,
    format_plan,
    parse_plan,
    parse_step,
    step_vocabulary,
)

objects = st.builds(
    ObjectRef, st.sampled_from(["key", "door"]), st.one_of(st.none(), st.sampled_from(COLORS))
)
keys = st.builds(ObjectRef, st.just("key"), st.one_of(st.none(), st.sampled_from(COLORS)))
doors = st.builds(ObjectRef, st.just("door"), st.one_of(st.none(), st.sampled_from(COLORS)))
steps = st.one_of(
    st.just(Step(Verb.EXPLORE)),
    st.builds(Step, st.just(Verb.GO_TO), objects),
    st.builds(Step, st.sampled_from([Verb.PICK_UP, Verb.DROP]), keys),
    st.builds(Step, st.just(Verb.OPEN), doors),
)


@given(st.lists(steps, min_size=1, max_size=8))
def test_valid_plans_round_trip(plan: list[Step]) -> None:
    collapsed = [s for i, s in enumerate(plan) if i == 0 or plan[i - 1] != s]
    assert list(parse_plan(format_plan(tuple(plan)))) == collapsed
    assert list(parse_plan(", ".join(format_plan(tuple(plan))))) == collapsed


@given(st.text(max_size=80))
def test_arbitrary_text_never_raises_unexpected(text: str) -> None:
    try:
        plan = parse_plan(text)
    except GrammarError:
        return
    assert 1 <= len(plan) <= 8


@pytest.mark.parametrize(
    "bad",
    [
        "go to <handle>",
        "pick up (3, 4)",
        "open <door> with <key>",
        "use <key>",
        "go to <pink key>",
        "",
        "drop <door>",
        "pick up <door>",
        "open <key>",
    ],
)
def test_rejects_off_grammar_steps(bad: str) -> None:
    with pytest.raises(GrammarError):
        parse_step(bad)


def test_normalisation_and_vocabulary() -> None:
    assert parse_step("  Go To <Blue  Key>. ") == Step(Verb.GO_TO, ObjectRef("key", "blue"))
    vocab = step_vocabulary(with_colors=True)
    per_kind = 1 + len(COLORS)
    assert len(vocab) == 1 + 2 * per_kind + 3 * per_kind
    assert len(step_vocabulary(with_colors=False)) == 6
    assert all(parse_step(v) for v in vocab)
    assert "go to <key>" in step_vocabulary(with_colors=False)


def test_plan_length_limit() -> None:
    with pytest.raises(GrammarError):
        parse_plan(["explore", "go to <key>"] * 5)

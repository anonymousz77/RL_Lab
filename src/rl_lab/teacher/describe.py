"""Symbolic state -> the short text the planner reads.

Format follows LLM4Teach ``mediator.py`` (``RL2LLM``, Apache-2.0):
``Agent sees <key>, <door>, holds <nothing>.``
"""

from __future__ import annotations

from rl_lab.envs.symbolic import SymbolicState


def describe(state: SymbolicState, with_colors: bool) -> str:
    seen: list[str] = []
    for obj in (*state.keys, *state.doors):
        name = f"<{obj.name(with_colors)}>"
        if name not in seen:
            seen.append(name)
    sees = ", ".join(seen) if seen else "<nothing>"
    holds = f"<{state.carrying.name(with_colors)}>" if state.carrying else "<nothing>"
    return f"Agent sees {sees}, holds {holds}."

"""Reflexion memory semantics, episode summaries, and the full LLM-teacher training loop."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from rl_lab.config import load_config
from rl_lab.llm.backends.scripted import ScriptedBackend
from rl_lab.reflexion.memory import LessonMemory, jaccard, tokens
from rl_lab.teacher.build import build_teacher
from rl_lab.train.trainer import Trainer
from tests.conftest import CONFIGS
from tests.test_trainer import TINY


def test_memory_is_bounded_deduplicated_and_versioned() -> None:
    m = LessonMemory(capacity=2, similarity=0.6)
    assert m.add("Pick up the <key> before going to the <door>.") == "added"
    assert m.add("Pick up <key> before you go to the <door>") == "duplicate"
    assert m.version == 1
    assert m.add("Avoid stepping into <lava>.") == "added"
    # Full: the least-recently confirmed lesson is evicted (the lava lesson was confirmed
    # after the key lesson's duplicate refresh? No - refresh happened at tick 2, lava at 3).
    assert m.add("Drop the <red key> first when the <door> is blue.") == "evicted"
    assert len(m.lessons()) == 2 and m.version == 3
    assert "Avoid stepping into <lava>." in m.lessons()


def test_tokens_and_jaccard() -> None:
    assert "<key>" in tokens("Go to the <key> now")
    assert jaccard(frozenset(), frozenset()) == 1.0


def _responder(req, i):  # type: ignore[no-untyped-def]
    if "lesson" in json.dumps(req.schema):
        return json.dumps({"lesson": "Pick up the key before trying to open the door."})
    if "holds <key>" in req.user:
        return json.dumps({"reasoning": "open it", "plan": ["go to <door>", "open <door>"]})
    if "<key>" in req.user:
        return json.dumps({"reasoning": "get key", "plan": ["go to <key>", "pick up <key>"]})
    return json.dumps({"reasoning": "look", "plan": ["explore"]})


def test_llm_teacher_with_reflexion_trains_and_logs(tmp_path: Path) -> None:
    cfg = load_config(
        CONFIGS / "methods" / "teacher_llm_reflexion.yaml",
        {**TINY, "reflexion.reflect_every": 1, "llm.cache.path": str(tmp_path / "c.sqlite")},
    )
    backend = ScriptedBackend(_responder)
    run_dir = tmp_path / "run"
    trainer = Trainer(
        cfg,
        run_dir,
        "t/refl",
        log=lambda _: None,
        teacher_factory=lambda c, ev: build_teacher(c, ev, backend=backend),
    )
    trainer.train()
    metrics = pd.read_parquet(run_dir / "metrics.parquet")
    assert metrics["llm/calls"].iloc[-1] > 0
    assert metrics["teacher/active"].iloc[0] == 1.0
    assert (metrics["distill/coef"].diff().dropna() <= 0).all()
    events = [json.loads(line) for line in (run_dir / "events.jsonl").read_text().splitlines()]
    kinds = {e["kind"] for e in events}
    assert "plan" in kinds
    acct = json.loads((run_dir / "llm_accounting.json").read_text())
    assert acct["llm/planner/calls"] >= 3
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["method"] == "teacher_llm_reflexion" and manifest["status"] == "completed"

"""Re-drive a finished run's LLM teacher from its event log, without the policy or a model.

A run's ``events.jsonl`` records every situation the planner was asked about (``plan``
events, in order, each with the memory version it was asked under) and every failed-episode
summary the reflector was shown (``reflection`` events). Feeding them in order to a planner
and reflector rebuilt from the run's ``config.yaml`` repeats exactly the requests the run
made, so a store of answers that reproduces every plan and lesson the run used is exactly the
store the run was served from. That is how the replay table is exported from the response
cache, and how it is checked against the committed runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from rl_lab.config import ExperimentConfig
from rl_lab.llm.gateway import AnswerStore, Gateway
from rl_lab.llm.replay import (
    OfflineBackend,
    RecordingStore,
    ReplayError,
    ReplayMissError,
    ReplayTable,
    TableInfo,
    write_table,
)
from rl_lab.reflexion.memory import LessonMemory
from rl_lab.reflexion.reflector import Reflector
from rl_lab.teacher.build import uses_colors
from rl_lab.teacher.planners import LLMPlanner


@dataclass
class RunCheck:
    """How many of a run's recorded plans and lessons a store of answers reproduces."""

    run_id: str
    cache_mode: str
    plans: int = 0
    plans_matched: int = 0
    reflections: int = 0
    reflections_matched: int = 0
    stopped: str | None = None
    """Why the walk ended early: a request the store has no answer for."""

    @property
    def exact(self) -> bool:
        return (
            self.stopped is None
            and self.plans_matched == self.plans
            and self.reflections_matched == self.reflections
        )

    def as_dict(self) -> dict[str, Any]:
        return {**self.__dict__, "exact": self.exact}


def llm_runs(root: Path) -> list[Path]:
    """Run directories under ``root`` whose manifest names an LLM backend, in sorted order."""
    out = []
    for manifest in sorted(root.glob("**/manifest.json")):
        if json.loads(manifest.read_text(encoding="utf-8")).get("llm_backend"):
            out.append(manifest.parent)
    return out


def check_run(run_dir: Path, store: AnswerStore) -> RunCheck:
    """Replay one run's teacher requests against ``store`` and compare with its event log."""
    cfg = ExperimentConfig.model_validate(
        yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
    )
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    replay_cfg = cfg.llm.model_copy(
        update={"cache": cfg.llm.cache.model_copy(update={"mode": "replay"})}
    )
    gateway = Gateway(replay_cfg, backend=OfflineBackend(cfg.llm.backend), cache=store)
    with_colors = uses_colors(cfg)
    memory = (
        LessonMemory(cfg.reflexion.capacity, cfg.reflexion.similarity)
        if cfg.reflexion.enabled
        else None
    )
    planner = LLMPlanner(gateway, cfg.teacher.planner, with_colors, memory=memory)
    reflector = Reflector(gateway, cfg.reflexion, memory, with_colors) if memory else None
    check = RunCheck(str(manifest["run_id"]), cfg.llm.cache.mode)
    try:
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines():
            event = json.loads(line)
            if event["kind"] == "plan":
                check.plans += 1
                version = memory.version if memory else 0
                dist = planner.plan_for(event["description"])
                check.plans_matched += (
                    version == event["memory_version"] and dist.as_json() == event["plans"]
                )
            elif event["kind"] == "reflection":
                if reflector is None or memory is None:
                    raise ReplayError(f"{run_dir}: reflection event in a run without Reflexion")
                check.reflections += 1
                lesson, outcome = reflector.reflect(event["summary"])
                check.reflections_matched += (
                    lesson == event["lesson"]
                    and outcome == event["outcome"]
                    and memory.lessons() == event["memory"]
                    and memory.version == event["memory_version"]
                )
    except ReplayMissError as miss:
        check.stopped = str(miss)
    return check


@dataclass
class ExportReport:
    table: TableInfo
    checks: list[RunCheck]


def export_replay_table(runs_root: Path, cache_path: Path, out: Path) -> ExportReport:
    """Write the answers the runs under ``runs_root`` used, taken from the response cache.

    Every run that read the cache must be reproduced exactly by it, or nothing is written.
    Runs with the cache off asked the live model and stored nothing; they are checked and
    reported, and their requests' cached answers are included like any other.
    """
    store = RecordingStore(cache_path)
    try:
        checks = []
        for run_dir in llm_runs(runs_root):
            check = check_run(run_dir, store)
            if check.cache_mode != "off" and not check.exact:
                raise ReplayError(f"the cache does not reproduce {check.run_id}: {check.as_dict()}")
            checks.append(check)
        info = write_table(out, store.rows(store.served))
    finally:
        store.close()
    return ExportReport(info, checks)


def verify_replay_table(runs_root: Path, table: Path) -> list[RunCheck]:
    """Check a replay table against every LLM run under ``runs_root``."""
    answers = ReplayTable.load(table)
    return [check_run(run_dir, answers) for run_dir in llm_runs(runs_root)]


def summarise(checks: list[RunCheck]) -> dict[str, Any]:
    """Totals for runs that read the cache and for runs that had it off."""
    out: dict[str, Any] = {}
    for label, group in (
        ("cache_on", [c for c in checks if c.cache_mode != "off"]),
        ("cache_off", [c for c in checks if c.cache_mode == "off"]),
    ):
        out[label] = {
            "runs": len(group),
            "runs_exact": sum(c.exact for c in group),
            "plans": sum(c.plans for c in group),
            "plans_matched": sum(c.plans_matched for c in group),
            "reflections": sum(c.reflections for c in group),
            "reflections_matched": sum(c.reflections_matched for c in group),
            "stopped": [c.run_id for c in group if c.stopped],
        }
    return out

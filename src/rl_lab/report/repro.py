"""Reruns of committed runs, compared with the runs they repeat (``results/repro/``).

Each rerun is a run directory under ``results/repro/`` holding the rerun's manifest, event
log, metrics and (if it finished) final evaluation, plus the command's output in
``train.log``. ``results/repro/reruns.json`` lists them, each with the committed run it
repeats and the command that made it. :func:`compare_rerun` says how far a rerun reproduced
its run: the same situations and plans, the same lessons, identical metrics and an identical
final evaluation, or where it stopped.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

TIME_COLUMNS = frozenset({"wall_s", "sps", "rss_mb", "teacher/seconds"})


def _events(run: Path, kind: str) -> list[dict[str, Any]]:
    path = run / "events.jsonl"
    if not path.exists():
        return []
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["kind"] == kind]


def _final(run: Path) -> dict[str, Any] | None:
    path = run / "eval_final.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _plans(run: Path) -> dict[tuple[str, int], list[Any]]:
    return {(e["description"], e["memory_version"]): e["plans"] for e in _events(run, "plan")}


def _lessons(run: Path) -> list[tuple[Any, ...]]:
    return [
        (e["update"], e["summary"], e["lesson"], e["outcome"], tuple(e["memory"]))
        for e in _events(run, "reflection")
    ]


def _metrics_identical(a: Path, b: Path) -> bool:
    """Every recorded metric but timings and LLM accounting is equal, update by update."""
    pa, pb = a / "metrics.parquet", b / "metrics.parquet"
    if not (pa.exists() and pb.exists()):
        return False
    ma, mb = pd.read_parquet(pa), pd.read_parquet(pb)
    keep = [c for c in ma.columns if c not in TIME_COLUMNS and not c.startswith("llm/")]
    if len(ma) != len(mb) or any(c not in mb.columns for c in keep):
        return False
    return all(ma[c].equals(mb[c]) for c in keep)


def _stopped_in(run: Path) -> int:
    """The update a stopped run was in: one past the last update its log reports."""
    log = run / "train.log"
    logged = re.findall(r"\bupd (\d+)/", log.read_text(encoding="utf-8")) if log.exists() else []
    return int(logged[-1]) + 1 if logged else 0


def compare_rerun(rerun: Path, results: Path, repro_of: str) -> dict[str, Any]:
    """How far a rerun reproduced the committed run ``repro_of``."""
    manifest = json.loads((rerun / "manifest.json").read_text(encoding="utf-8"))
    committed = results / "runs" / repro_of
    provenance = manifest.get("llm_provenance") or [{}]
    answers = "replay" if provenance[-1].get("mode") == "replay" else "live model"
    ours, theirs = _plans(rerun), _plans(committed)
    shared = sorted(set(ours) & set(theirs))
    final, committed_final = _final(rerun), _final(committed)
    mine_lessons, their_lessons = _lessons(rerun), _lessons(committed)
    stopped = None if final is not None else str(manifest.get("error") or "did not finish")
    return {
        "rerun": rerun.relative_to(results).as_posix(),
        "repro_of": repro_of,
        "answers": answers,
        "device": manifest["device"],
        "torch": manifest["hardware"]["torch"],
        "git_sha": manifest["git"]["sha"],
        "git_dirty": manifest["git"]["dirty"],
        "finished": final is not None,
        "updates": int(manifest.get("updates") or 0) if final else _stopped_in(rerun),
        "final_success": final["stochastic"]["success"] if final else None,
        "committed_final_success": committed_final["stochastic"]["success"]
        if committed_final
        else None,
        "situations": len(ours),
        "committed_situations": len(theirs),
        "situations_shared": len(shared),
        "situations_same_plans": sum(ours[k] == theirs[k] for k in shared),
        "plan_events_identical": [
            (e["step"], e["description"], e["memory_version"], e["plans"])
            for e in _events(rerun, "plan")
        ]
        == [
            (e["step"], e["description"], e["memory_version"], e["plans"])
            for e in _events(committed, "plan")
        ],
        "reflections": len(mine_lessons),
        "reflections_same": sum(a == b for a, b in zip(mine_lessons, their_lessons, strict=False)),
        "metrics_identical": _metrics_identical(rerun, committed),
        "final_identical": final is not None and final == committed_final,
        "stopped": stopped,
    }


def compare_reruns(results: Path) -> list[dict[str, Any]]:
    """Every rerun listed in ``results/repro/reruns.json`` (none if there is no index)."""
    index = results / "repro" / "reruns.json"
    if not index.exists():
        return []
    entries = json.loads(index.read_text(encoding="utf-8"))
    return [
        {**compare_rerun(results / "repro" / e["dir"], results, e["repro_of"]), "by": e["by"]}
        for e in entries
    ]

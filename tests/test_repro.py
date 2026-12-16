"""The committed reruns in results/repro/: what each one reproduced, and that it ran the
configuration its command gives."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest

from rl_lab.cli import replay_overrides
from rl_lab.config import config_hash, load_config
from rl_lab.report.repro import compare_rerun, compare_reruns
from tests.conftest import REPO

RESULTS = REPO / "results"
INDEX = json.loads((RESULTS / "repro" / "reruns.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def reruns() -> dict[str, dict[str, Any]]:
    return {r["rerun"].removeprefix("repro/"): r for r in compare_reruns(RESULTS)}


def test_every_rerun_directory_is_indexed() -> None:
    dirs = {
        p.parent.relative_to(RESULTS / "repro").as_posix()
        for p in (RESULTS / "repro").glob("*/*/manifest.json")
    }
    assert dirs == {e["dir"] for e in INDEX}


@pytest.mark.parametrize("entry", INDEX, ids=[e["dir"] for e in INDEX])
def test_rerun_ran_the_configuration_its_command_gives(entry: dict[str, str]) -> None:
    args = shlex.split(entry["command"])
    assert args[:4] == ["uv", "run", "--no-sync", "rl-lab"] or args[:3] == ["uv", "run", "rl-lab"]
    args = args[args.index("rl-lab") + 1 :]
    assert args[0] == "train"
    opts = dict(zip(args[1::2], args[2::2], strict=False))
    overrides: dict[str, Any] = {"env.name": opts["--env"], "run.seed": int(opts.get("--seed", 1))}
    if "--replay" in args:
        overrides |= replay_overrides("")
    cfg = load_config(REPO / opts["--config"], overrides)
    manifest = json.loads(
        (RESULTS / "repro" / entry["dir"] / "manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["config_hash"] == config_hash(cfg)
    method, env, seed = entry["repro_of"].split("/")[1:]
    assert (manifest["method"], manifest["env"], manifest["seed"]) == (method, env, int(seed[1:]))
    assert not manifest["git"]["dirty"]


def test_from_scratch_rerun_got_different_answers_and_a_lower_result(
    reruns: dict[str, dict[str, Any]],
) -> None:
    r = reruns["from-scratch/teacher_llm-colored-s1"]
    assert (r["answers"], r["device"], r["torch"]) == ("live model", "cpu", "2.15.0+cpu")
    assert r["finished"] and r["by"] == "independent reviewer"
    assert (r["situations"], r["situations_shared"], r["situations_same_plans"]) == (18, 18, 9)
    assert round(r["final_success"], 2) == 0.02
    committed = [
        json.loads(p.read_text(encoding="utf-8"))["stochastic"]["success"]
        for p in sorted((RESULTS / "runs/main/teacher_llm/colored").glob("s*/eval_final.json"))
    ]
    assert len(committed) == 5 and r["final_success"] < min(committed)
    assert (round(min(committed), 2), round(max(committed), 2)) == (0.04, 0.18)


@pytest.mark.parametrize(
    "rerun", ["replay-cuda/teacher_llm-colored-s1", "replay-cuda/teacher_llm_reflexion-colored-s1"]
)
def test_replay_on_the_training_environment_is_bit_identical(
    reruns: dict[str, dict[str, Any]], rerun: str
) -> None:
    r = reruns[rerun]
    assert (r["answers"], r["device"], r["torch"]) == ("replay", "cuda", "2.14.1+cu126")
    assert r["finished"] and r["updates"] == 489
    assert r["plan_events_identical"] and r["metrics_identical"] and r["final_identical"]
    assert r["situations"] == r["committed_situations"] == r["situations_same_plans"]
    assert r["reflections_same"] == r["reflections"]
    assert r["final_success"] == r["committed_final_success"]


def test_replay_on_the_lock_files_cpu_build_keeps_the_plans_but_not_the_numbers(
    reruns: dict[str, dict[str, Any]],
) -> None:
    r = reruns["replay-cpu/teacher_llm-colored-s1"]
    assert (r["answers"], r["device"], r["torch"]) == ("replay", "cpu", "2.15.0+cpu")
    assert r["finished"] and r["situations_same_plans"] == r["committed_situations"] == 18
    assert not (r["plan_events_identical"] or r["metrics_identical"] or r["final_identical"])
    assert (round(r["final_success"], 2), round(r["committed_final_success"], 2)) == (0.08, 0.11)


def test_cpu_reflexion_replay_stops_at_a_lesson_no_committed_run_asked_for(
    reruns: dict[str, dict[str, Any]],
) -> None:
    r = reruns["replay-cpu/teacher_llm_reflexion-colored-s1"]
    assert not r["finished"] and r["final_success"] is None
    assert r["updates"] == 10 and r["reflections"] == 1
    assert r["stopped"].startswith("ReplayMissError: replay table has no answer")
    assert "reflector request" in r["stopped"]


def test_summary_json_is_what_the_report_writes(reruns: dict[str, dict[str, Any]]) -> None:
    written = json.loads((RESULTS / "repro" / "summary.json").read_text(encoding="utf-8"))
    assert written == list(reruns.values())


def test_compare_rerun_of_a_run_with_itself_is_identical() -> None:
    run = RESULTS / "runs/main/teacher_llm_reflexion/colored/s1"
    r = compare_rerun(run, RESULTS, "main/teacher_llm_reflexion/colored/s1")
    assert r["plan_events_identical"] and r["metrics_identical"] and r["final_identical"]
    assert r["reflections_same"] == r["reflections"] == 49


def test_compare_reruns_without_an_index_is_empty(tmp_path: Path) -> None:
    assert compare_reruns(tmp_path) == []

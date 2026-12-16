"""Report pipeline on synthetic run directories: registry, tables, figures, site data."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from rl_lab.report.build import build_report
from rl_lab.report.collect import build_registry
from rl_lab.report.paper import tex
from rl_lab.report.site import site_summary
from rl_lab.report.stats import probability_of_improvement


def fake_run(
    results: Path,
    run_id: str,
    method: str,
    env: str,
    seed: int,
    success: float,
    acct: dict[str, float] | None = None,
) -> None:
    run_dir = results / "runs" / run_id
    run_dir.mkdir(parents=True)
    steps = [20_480 * (i + 1) for i in range(5)]
    curve = [min(1.0, success * (i + 1) / 4) for i in range(5)]
    pd.DataFrame({"update": range(1, 6), "env_steps": steps, "eval/success": curve}).to_parquet(
        run_dir / "metrics.parquet"
    )
    final = {"success": success, "mean_return": success * 0.9}
    (run_dir / "eval_final.json").write_text(json.dumps({"stochastic": final, "greedy": final}))
    manifest = {
        "run_id": run_id,
        "method": method,
        "env": env,
        "seed": seed,
        "status": "completed",
        "env_steps": steps[-1],
        "total_steps": steps[-1],
        "wall_clock_s": 60.0,
        "config_hash": "0" * 64,
        "git": {"sha": "abc1234", "dirty": False},
        "hardware": {"torch": "2.x"},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    if acct is not None:
        (run_dir / "llm_accounting.json").write_text(json.dumps(acct))


LLM_ACCT = {
    "llm/calls": 40.0,
    "llm/backend_calls": 10.0,
    "llm/cache_hits": 30.0,
    "llm/cache_hit_rate": 0.75,
    "llm/total_tokens": 5000.0,
    "llm/cached_tokens": 15000.0,
    "llm/fallbacks": 0.0,
    "llm/validation_failures": 1.0,
    "llm/latency_p50_s": 1.2,
    "llm/latency_p95_s": 2.5,
    "llm/cost_usd": 0.0,
}

# Every request answered by the shared cache: the gateway reports zero latency.
CACHED_ACCT = {
    **LLM_ACCT,
    "llm/backend_calls": 0.0,
    "llm/cache_hits": 40.0,
    "llm/cache_hit_rate": 1.0,
    "llm/total_tokens": 0.0,
    "llm/latency_p50_s": 0.0,
    "llm/latency_p95_s": 0.0,
}


def test_registry_accepts_oracle_accounting_without_llm_keys(tmp_path: Path) -> None:
    fake_run(
        tmp_path,
        "main/teacher_oracle/simple/s1",
        "teacher_oracle",
        "simple",
        1,
        0.9,
        acct={"teacher/steps": 100.0, "planner/queries": 3.0},
    )
    fake_run(tmp_path, "main/teacher_llm/simple/s1", "teacher_llm", "simple", 1, 0.8, LLM_ACCT)
    reg = build_registry(tmp_path).set_index("run_id")
    assert pd.isna(reg.loc["main/teacher_oracle/simple/s1", "llm_calls_per_1k_steps"])
    assert reg.loc["main/teacher_llm/simple/s1", "llm_calls_per_1k_steps"] == pytest.approx(
        1000 * 40 / 102_400
    )


def test_report_without_main_sweep_skips_main_figures(tmp_path: Path) -> None:
    fake_run(tmp_path, "baselines/ppo/simple/s1", "ppo", "simple", 1, 0.1)
    build_report(tmp_path)  # must not raise
    assert not (tmp_path / "figures" / "learning_curves.png").exists()
    assert (tmp_path / "site" / "summary.json").exists()


def test_site_summary_numbers_and_ablation_reference(tmp_path: Path) -> None:
    for seed, s in enumerate([0.2, 0.4, 0.6, 0.8], start=1):
        fake_run(tmp_path, f"main/ppo/colored/s{seed}", "ppo", "colored", seed, s)
        fake_run(
            tmp_path,
            f"main/teacher_llm/colored/s{seed}",
            "teacher_llm",
            "colored",
            seed,
            1.0,
            CACHED_ACCT if seed == 4 else LLM_ACCT,
        )
        fake_run(
            tmp_path,
            f"ablations/teacher_llm-qwen-3b/colored/s{seed}",
            "teacher_llm",
            "colored",
            seed,
            0.5,
            LLM_ACCT,
        )
    summary = site_summary(build_registry(tmp_path))
    final = {(r["method"], r["env"]): r for r in summary["final"]}
    ppo = final[("ppo", "colored")]
    assert ppo["n"] == 4 and ppo["iqm"] == pytest.approx(0.5)  # mean of the middle two
    assert ppo["lo"] <= ppo["iqm"] <= ppo["hi"]
    assert final[("teacher_llm", "all")]["iqm"] == pytest.approx(1.0)
    labels = {(a["label"], a["tag"]) for a in summary["ablations"]}
    assert ("teacher_llm", "reference") in labels and ("teacher_llm-qwen-3b", "qwen-3b") in labels
    eff = [e for e in summary["efficiency"] if e["method"] == "ppo" and e["threshold"] == 0.8]
    assert eff[0]["reached"] == 1 and eff[0]["n"] == 4  # only the 0.8 seed ends above 0.8
    cost = {(c["method"], c["env"]): c for c in summary["cost"]}
    # The cache-only seed has no latency sample, so it must not drag the mean towards zero.
    assert cost[("teacher_llm", "colored")]["latency_p50_s"] == pytest.approx(1.2)
    envs = {e["id"]: e for e in summary["envs"]}
    assert envs["colored"]["total_steps"] > 0
    build_report(tmp_path)
    assert (tmp_path / "figures" / "learning_curves.png").exists()
    assert (tmp_path / "tables" / "final_success.md").exists()
    assert (tmp_path / "tables" / "ablations.json").exists()
    # The paper's numbers and tables come from the same summary.
    numbers = (tmp_path / "paper" / "numbers.tex").read_text(encoding="utf-8")
    assert "\\csname rl@final@ppo@colored\\endcsname{0.50 [" in numbers
    assert "\\csname rl@abl@teacher_llm-qwen-3b@colored\\endcsname{0.50 [" in numbers
    assert "\\csname rl@poi@teacher_llm@ppo\\endcsname{1.00 [1.00, 1.00]}" in numbers
    final_tab = (tmp_path / "paper" / "tab_final.tex").read_text(encoding="utf-8")
    assert final_tab.startswith("\\begin{tabular}") and "\\cell{0.50}" in final_tab
    assert (tmp_path / "paper" / "tab_hparams.tex").exists()
    # A caption with "95%" must not comment out the rest of the LaTeX line.
    caption = (tmp_path / "tables" / "final_success.tex").read_text(encoding="utf-8")
    assert "95\\%" in caption and "95%" not in caption.replace("95\\%", "")
    # Every text file the report writes uses LF, on Windows too, so a re-run reproduces the
    # committed bytes rather than files that differ only in line endings.
    text = {".csv", ".json", ".md", ".svg", ".tex", ".txt"}
    written = [p for p in tmp_path.rglob("*") if p.suffix in text and "runs" not in p.parts]
    assert any(p.suffix == ".svg" for p in written) and (tmp_path / "registry.csv") in written
    assert [str(p.relative_to(tmp_path)) for p in written if b"\r\n" in p.read_bytes()] == []


def test_probability_of_improvement_matches_pairwise_counts() -> None:
    same = {"a": [0.1, 0.5, 0.9]}
    assert probability_of_improvement(same, same)[0] == pytest.approx(0.5)
    p, lo, hi = probability_of_improvement({"a": [0.9, 1.0]}, {"a": [0.1, 0.2]})
    assert (p, lo, hi) == (1.0, 1.0, 1.0)
    # Task a: x beats y in 3 of 4 pairs; task b: tie only (0.5). Mean over tasks = 0.625.
    p, lo, hi = probability_of_improvement(
        {"a": [0.4, 0.8], "b": [0.3]}, {"a": [0.2, 0.6], "b": [0.3], "c": [0.9]}
    )
    assert p == pytest.approx((0.75 + 0.5) / 2)
    assert 0.0 <= lo <= p <= hi <= 1.0


def test_tex_escapes_specials() -> None:
    assert tex("95% of a_b & {c}") == "95\\% of a\\_b \\& \\{c\\}"


def test_colour_errors_reads_the_decisive_situations(tmp_path: Path) -> None:
    from rl_lab.report.paper import colour_errors, wrong_key

    assert wrong_key(["drop <blue key>", "pick up <red key>"])
    assert not wrong_key(["go to <blue key>", "pick up <red key>"])
    assert not wrong_key(["explore"])
    events = tmp_path / "events.jsonl"
    rows = [
        # Decisive: the blue door and the red key are both known. First call 75% wrong.
        {
            "kind": "plan",
            "description": "Agent sees <red key>, <blue door>, holds <nothing>.",
            "plans": [
                {"plan": ["go to <red key>", "pick up <red key>"], "p": 0.75},
                {"plan": ["explore"], "p": 0.25},
            ],
        },
        # Not decisive: the door has not been seen.
        {
            "kind": "plan",
            "description": "Agent sees <red key>, holds <nothing>.",
            "plans": [{"plan": ["pick up <red key>"], "p": 1.0}],
        },
        {"kind": "reflection", "lesson": "x"},
        # A later call for the same situation, after a memory change: all correct.
        {
            "kind": "plan",
            "description": "Agent sees <red key>, <blue door>, holds <nothing>.",
            "plans": [{"plan": ["explore", "go to <blue key>"], "p": 1.0}],
        },
    ]
    events.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert colour_errors(events) == [0.75]
    assert colour_errors(events, last=True) == [0.0]


def test_reflexion_numbers_count_outcomes_and_colour_lessons(tmp_path: Path) -> None:
    from rl_lab.report.paper import Numbers, reflexion_numbers

    run = tmp_path / "main/teacher_llm_reflexion/colored/s1"
    run.mkdir(parents=True)
    rows = [
        {"kind": "reflection", "outcome": "added", "lesson": "Use the blue key on the blue door."},
        {"kind": "reflection", "outcome": "evicted", "lesson": "Avoid redundant key pickups."},
        {"kind": "reflection", "outcome": "duplicate", "lesson": "Use the matching key."},
        {"kind": "reflection", "outcome": "rejected", "lesson": None},
        {"kind": "plan", "description": "x", "plans": []},
    ]
    (run / "events.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    registry = pd.DataFrame(
        [
            {
                "run_id": "main/teacher_llm_reflexion/colored/s1",
                "sweep": "main",
                "method": "teacher_llm_reflexion",
                "env": "colored",
            }
        ]
    )
    nums = Numbers()
    reflexion_numbers(nums, registry, tmp_path)
    tex_out = nums.tex()
    assert "rl@refl@all@n\\endcsname{4}" in tex_out
    assert "rl@refl@changed@share\\endcsname{50\\%}" in tex_out
    # "redundant" must not count as naming the colour red; the duplicate is not stored.
    assert "rl@refl@colored@stored\\endcsname{2}" in tex_out
    assert "rl@refl@colored@colour\\endcsname{1}" in tex_out
    assert "rl@refl@colored@match\\endcsname{0}" in tex_out


def test_tables_write_missing_cells_as_a_dash_and_strict_json(tmp_path: Path) -> None:
    from rl_lab.report.tables import MISSING, _write

    df = pd.DataFrame([{"Method": "LLM teacher", "Latency p50 (s)": float("nan"), "Runs": 5}])
    _write(df, tmp_path, "t", "Latency per run (95% CI).")
    assert MISSING in (tmp_path / "t.md").read_text(encoding="utf-8")
    assert "nan" not in (tmp_path / "t.tex").read_text(encoding="utf-8").lower()

    def reject(token: str) -> None:
        raise ValueError(token)

    records = json.loads((tmp_path / "t.json").read_text(encoding="utf-8"), parse_constant=reject)
    assert records == [{"Method": "LLM teacher", "Latency p50 (s)": None, "Runs": 5}]


def test_wall_clock_marks_a_task_without_runs_as_missing(tmp_path: Path) -> None:
    from rl_lab.report.tables import MISSING, wall_clock

    registry = pd.DataFrame(
        [
            {"sweep": "main", "method": "ppo", "env": "simple", "wall_clock_s": 600.0},
            {"sweep": "main", "method": "ppo", "env": "lava", "wall_clock_s": 300.0},
            {"sweep": "main", "method": "teacher_llm", "env": "simple", "wall_clock_s": 1200.0},
        ]
    )
    df = wall_clock(registry, tmp_path)
    llm = df[df["Method"] == "LLM teacher"].iloc[0]
    assert llm["SimpleDoorKey 5-10"] == "20.0"
    assert llm["LavaDoorKey 5-10"] == MISSING
    assert "nan" not in (tmp_path / "wall_clock.md").read_text(encoding="utf-8")

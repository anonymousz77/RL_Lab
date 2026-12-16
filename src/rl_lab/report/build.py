"""``rl-lab report``: one command from raw run results to every figure and table."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rl_lab.report import figures, paper, tables
from rl_lab.report.collect import build_registry, collect_runs
from rl_lab.report.repro import compare_reruns
from rl_lab.report.site import site_summary
from rl_lab.report.stats import bootstrap_ci_matrix
from rl_lab.runner.registry import runs_root


def build_report(results: Path, runs: Path | None = None, collect: bool = False) -> None:
    results.mkdir(parents=True, exist_ok=True)
    if collect:
        n = collect_runs(runs or runs_root(), results)
        print(f"[report] collected {n} completed runs into {results / 'runs'}")
    registry = build_registry(results)
    if registry.empty:
        print("[report] no runs found under results/runs")
        return
    fig_dir, tab_dir = results / "figures", results / "tables"
    curves = figures.eval_curves(results / "runs", registry)
    if curves:
        for theme in (figures.LIGHT, figures.DARK):
            figures.plot_learning_curves(curves, fig_dir, theme)
            figures.plot_final(registry, fig_dir, theme)
        # Page-width grid for the paper (light only).
        figures.plot_learning_curves(
            curves, fig_dir, figures.LIGHT, ncols=3, stem="learning_curves_paper"
        )
        tables.final_success(registry, tab_dir)
        tables.final_success_greedy(registry, tab_dir)
        tables.sample_efficiency(registry, tab_dir)
        tables.llm_cost(registry, tab_dir)
        tables.wall_clock(registry, tab_dir)
    else:
        print("[report] no runs from the main sweep yet; main figures and tables skipped")
    legacy = tables.legacy_table(Path.cwd(), tab_dir)
    tables.sensitivity(registry, tab_dir)
    _, ablation_points = tables.ablations(registry, tab_dir)
    if ablation_points:
        for theme in (figures.LIGHT, figures.DARK):
            figures.plot_points(
                ablation_points,
                fig_dir,
                "ablations",
                "final success, teacher off, sampled (IQM, 95% CI)",
                theme,
            )
    write_site_data(curves, registry, results / "site")
    if curves:
        paper.write_paper(
            site_summary(registry),
            registry,
            results / "paper",
            configs=Path.cwd() / "configs" if (Path.cwd() / "configs").is_dir() else None,
            legacy=legacy,
            curves=curves,
            runs=results / "runs",
        )
    reruns = compare_reruns(results)
    if reruns:
        (results / "repro" / "summary.json").write_text(
            json.dumps(reruns, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
    print(f"[report] {len(registry)} runs -> {fig_dir} and {tab_dir}")


def write_site_data(
    curves: dict[tuple[str, str], pd.DataFrame], registry: pd.DataFrame, out: Path
) -> None:
    """Learning curves (IQM + CI per eval point) as JSON for the interactive site."""
    out.mkdir(parents=True, exist_ok=True)
    payload = []
    for (method, env), frame in curves.items():
        mat = frame.ffill().to_numpy(dtype=float).T
        point, lo, hi = bootstrap_ci_matrix(mat, reps=1000)
        payload.append(
            {
                "method": method,
                "env": env,
                "steps": frame.index.to_numpy(dtype=float).tolist(),
                "iqm": np.round(point, 4).tolist(),
                "lo": np.round(lo, 4).tolist(),
                "hi": np.round(hi, 4).tolist(),
                "seeds": int(mat.shape[0]),
            }
        )
    (out / "curves.json").write_text(json.dumps(payload), encoding="utf-8", newline="\n")
    cols = [
        "run_id",
        "label",
        "method",
        "tag",
        "env",
        "seed",
        "final_success",
        "steps_to_50",
        "steps_to_80",
        "wall_clock_s",
        "llm_calls_per_1k_steps",
        "llm_tokens_per_1k_steps",
        "llm_cache_hit_rate",
    ]
    present = [c for c in cols if c in registry.columns]
    (out / "runs.json").write_text(
        registry[present].to_json(orient="records"), encoding="utf-8", newline="\n"
    )
    (out / "summary.json").write_text(
        json.dumps(site_summary(registry), indent=1), encoding="utf-8", newline="\n"
    )

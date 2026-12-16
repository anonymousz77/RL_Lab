"""Structured numbers for the research site (the same statistics as the tables, unformatted)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from rl_lab.report.collect import ABLATION_SWEEP, MAIN_SWEEP
from rl_lab.report.figures import ENV_LABEL, ENVS, METHOD_LABEL, METHODS
from rl_lab.report.stats import stratified_bootstrap_ci

# The unablated runs every ablation is compared with (ColoredDoorKey, main sweep).
ABLATION_ENV = "colored"


def _num(x: Any) -> float | None:
    if x is None:
        return None
    v = float(x)
    return None if math.isnan(v) else round(v, 4)


def _ci(groups: dict[str, list[float]]) -> dict[str, Any]:
    p, lo, hi = stratified_bootstrap_ci(groups)
    return {"iqm": _num(p), "lo": _num(lo), "hi": _num(hi), "n": sum(map(len, groups.values()))}


def _mean(sub: pd.DataFrame, col: str) -> float | None:
    if col not in sub.columns:
        return None
    vals = sub[col].dropna()
    return None if vals.empty else _num(vals.mean())


def site_summary(registry: pd.DataFrame) -> dict[str, Any]:
    main = registry[registry["sweep"] == MAIN_SWEEP]
    envs = [e for e, _ in ENVS if e in set(main["env"])]
    methods = [m for m, _ in METHODS if m in set(main["method"])]
    final: list[dict[str, Any]] = []
    efficiency: list[dict[str, Any]] = []
    cost: list[dict[str, Any]] = []
    for method in methods:
        sub = main[main["method"] == method]
        for env in envs:
            cell = sub[sub["env"] == env]
            if cell.empty:
                continue
            final.append(
                {
                    "method": method,
                    "env": env,
                    **_ci({env: cell["final_success"].tolist()}),
                    "greedy": _ci({env: cell["final_success_greedy"].tolist()}),
                }
            )
            for thr in (50, 80):
                reached = cell[f"steps_to_{thr}"].dropna()
                efficiency.append(
                    {
                        "method": method,
                        "env": env,
                        "threshold": thr / 100,
                        "median_steps": _num(np.median(reached)) if len(reached) else None,
                        "reached": len(reached),
                        "n": len(cell),
                    }
                )
            cost.append(
                {
                    "method": method,
                    "env": env,
                    "wall_min": _num(cell["wall_clock_s"].mean() / 60),
                    "llm_calls_per_1k": _mean(cell, "llm_calls_per_1k_steps"),
                    "backend_calls_per_1k": _mean(cell, "llm_backend_calls_per_1k_steps"),
                    "tokens_per_1k": _mean(cell, "llm_tokens_per_1k_steps"),
                    "all_tokens_per_1k": _mean(cell, "llm_all_tokens_per_1k_steps"),
                    "cache_hit_rate": _mean(cell, "llm_cache_hit_rate"),
                    "latency_p50_s": _mean(cell, "llm_latency_p50_s"),
                    "latency_p95_s": _mean(cell, "llm_latency_p95_s"),
                    "fallbacks": _mean(cell, "llm_fallbacks"),
                }
            )
        groups = {str(e): g["final_success"].tolist() for e, g in sub.groupby("env")}
        greedy = {str(e): g["final_success_greedy"].tolist() for e, g in sub.groupby("env")}
        final.append({"method": method, "env": "all", **_ci(groups), "greedy": _ci(greedy)})

    ablations: list[dict[str, Any]] = []
    abl = registry[registry["sweep"] == ABLATION_SWEEP]
    for method in ("teacher_llm", "teacher_llm_reflexion"):
        ref = main[(main["method"] == method) & (main["env"] == ABLATION_ENV)]
        if not ref.empty:
            ablations.append(
                {
                    "label": method,
                    "method": method,
                    "tag": "reference",
                    **_ci({ABLATION_ENV: ref["final_success"].tolist()}),
                    "llm_calls_per_1k": _mean(ref, "llm_calls_per_1k_steps"),
                    "backend_calls_per_1k": _mean(ref, "llm_backend_calls_per_1k_steps"),
                    "wall_min": _num(ref["wall_clock_s"].mean() / 60),
                }
            )
    for label, sub in abl.groupby("label"):
        groups = {str(e): g["final_success"].tolist() for e, g in sub.groupby("env")}
        ablations.append(
            {
                "label": str(label),
                "method": str(sub["method"].iloc[0]),
                "tag": str(sub["tag"].iloc[0]),
                **_ci(groups),
                "llm_calls_per_1k": _mean(sub, "llm_calls_per_1k_steps"),
                "backend_calls_per_1k": _mean(sub, "llm_backend_calls_per_1k_steps"),
                "wall_min": _num(sub["wall_clock_s"].mean() / 60),
            }
        )

    shas = sorted(set(main["git_sha"].dropna())) if "git_sha" in main.columns else []
    return {
        "methods": [{"id": m, "label": METHOD_LABEL[m]} for m in methods],
        "envs": [
            {
                "id": e,
                "label": ENV_LABEL[e],
                # The configured training budget; distillation ends at half of it.
                "total_steps": int(main.loc[main["env"] == e, "total_steps"].max()),
            }
            for e in envs
        ],
        "final": final,
        "efficiency": efficiency,
        "cost": cost,
        "ablations": ablations,
        "meta": {
            "main_runs": len(main),
            "ablation_runs": len(abl),
            "git_shas": shas,
            "seeds": sorted(int(s) for s in set(main["seed"])),
        },
    }

"""Result tables, written as CSV, Markdown, LaTeX and JSON from the run registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_lab.report.figures import ENV_LABEL, ENVS, METHOD_LABEL, METHODS
from rl_lab.report.paper import tex
from rl_lab.report.stats import format_ci, iqm, stratified_bootstrap_ci

MISSING = "–"  # a cell with no value, e.g. latency for runs the cache answered entirely


def _write(df: pd.DataFrame, out: Path, stem: str, caption: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{stem}.csv", index=False, lineterminator="\n")
    # Only columns with a gap become text, so numeric columns keep their alignment.
    shown = df.copy()
    for col in df.columns[df.isna().any()]:
        shown[col] = df[col].astype(object).where(df[col].notna(), MISSING)
    (out / f"{stem}.md").write_text(
        shown.to_markdown(index=False) + "\n", encoding="utf-8", newline="\n"
    )
    # Cells are escaped by pandas; the caption is not, and "95%" would comment out the rest.
    latex = shown.to_latex(index=False, escape=True, caption=tex(caption), label=f"tab:{stem}")
    (out / f"{stem}.tex").write_text(latex, encoding="utf-8", newline="\n")
    # Strict JSON: missing values are null, never a bare NaN token.
    records = df.astype(object).where(df.notna(), None).to_dict(orient="records")
    (out / f"{stem}.json").write_text(
        json.dumps(records, indent=1, default=float, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def _ordered(values: set[str], order: tuple[tuple[str, str], ...]) -> list[str]:
    return [k for k, _ in order if k in values]


def final_success(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    main = registry[registry["sweep"] == "main"]
    envs = _ordered(set(main["env"]), ENVS)
    rows: list[dict[str, Any]] = []
    for method in _ordered(set(main["method"]), METHODS):
        sub = main[main["method"] == method]
        row: dict[str, Any] = {"Method": METHOD_LABEL[method]}
        for env in envs:
            vals = sub[sub["env"] == env]["final_success"].tolist()
            p, lo, hi = stratified_bootstrap_ci({env: vals})
            row[ENV_LABEL[env]] = f"{format_ci(p, lo, hi)} (n={len(vals)})"
        groups = {str(e): g["final_success"].tolist() for e, g in sub.groupby("env")}
        p, lo, hi = stratified_bootstrap_ci(groups)
        row["All envs"] = format_ci(p, lo, hi)
        greedy = {str(e): g["final_success_greedy"].tolist() for e, g in sub.groupby("env")}
        p, lo, hi = stratified_bootstrap_ci(greedy)
        row["All envs, greedy"] = format_ci(p, lo, hi)
        rows.append(row)
    df = pd.DataFrame(rows)
    _write(
        df,
        out,
        "final_success",
        "Final success with the teacher off, actions sampled from the policy: IQM over seeds "
        "[95% stratified bootstrap CI]. The last column takes the most likely action instead "
        "(greedy); per task in final_success_greedy.",
    )
    return df


def final_success_greedy(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    """The same 256 final episodes per run played with the most likely action (greedy)."""
    main = registry[registry["sweep"] == "main"]
    envs = _ordered(set(main["env"]), ENVS)
    rows: list[dict[str, Any]] = []
    for method in _ordered(set(main["method"]), METHODS):
        sub = main[main["method"] == method]
        row: dict[str, Any] = {"Method": METHOD_LABEL[method]}
        for env in envs:
            vals = sub[sub["env"] == env]["final_success_greedy"].tolist()
            p, lo, hi = stratified_bootstrap_ci({env: vals})
            row[ENV_LABEL[env]] = f"{format_ci(p, lo, hi)} (n={len(vals)})"
        groups = {str(e): g["final_success_greedy"].tolist() for e, g in sub.groupby("env")}
        p, lo, hi = stratified_bootstrap_ci(groups)
        row["All envs"] = format_ci(p, lo, hi)
        rows.append(row)
    df = pd.DataFrame(rows)
    _write(
        df,
        out,
        "final_success_greedy",
        "Final success with the teacher off, taking the most likely action (greedy) instead of "
        "sampling: IQM over seeds [95% stratified bootstrap CI].",
    )
    return df


def sample_efficiency(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    main = registry[registry["sweep"] == "main"]
    envs = _ordered(set(main["env"]), ENVS)
    rows = []
    for method in _ordered(set(main["method"]), METHODS):
        for thr in (50, 80):
            row: dict[str, Any] = {"Method": METHOD_LABEL[method], "Threshold": f"{thr}%"}
            for env in envs:
                sub = main[(main["method"] == method) & (main["env"] == env)]
                reached = sub[f"steps_to_{thr}"].dropna()
                if reached.empty:
                    row[ENV_LABEL[env]] = f"not reached (0/{len(sub)})"
                else:
                    row[ENV_LABEL[env]] = (
                        f"{np.median(reached) / 1e6:.2f}M ({len(reached)}/{len(sub)})"
                    )
            rows.append(row)
    df = pd.DataFrame(rows)
    _write(
        df,
        out,
        "sample_efficiency",
        "Environment steps until teacher-off eval success (actions sampled) first reaches the "
        "threshold: median over seeds that reached it (seeds reached / seeds run).",
    )
    return df


def llm_cost(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    llm = registry[registry["llm_calls"].notna() & (registry["sweep"] == "main")]
    rows = []
    for (method, env), sub in llm.groupby(["method", "env"]):
        rows.append(
            {
                "Method": METHOD_LABEL.get(str(method), str(method)),
                "Env": ENV_LABEL[str(env)],
                "Runs": len(sub),
                "LLM requests / 1k steps": round(float(sub["llm_calls_per_1k_steps"].mean()), 3),
                "Backend calls / 1k steps": round(
                    float(sub["llm_backend_calls_per_1k_steps"].mean()), 3
                ),
                "Billed tokens / 1k steps": round(float(sub["llm_tokens_per_1k_steps"].mean()), 1),
                "All tokens / 1k steps": round(float(sub["llm_all_tokens_per_1k_steps"].mean()), 1),
                "Cache hit rate": round(float(sub["llm_cache_hit_rate"].mean()), 3),
                "Latency p50 (s)": round(float(sub["llm_latency_p50_s"].mean()), 2),
                "Latency p95 (s)": round(float(sub["llm_latency_p95_s"].mean()), 2),
                "Fallbacks / run": round(float(sub["llm_fallbacks"].mean()), 2),
                "Wall-clock / run (min)": round(float(sub["wall_clock_s"].mean()) / 60, 1),
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        _write(
            df,
            out,
            "llm_cost",
            "LLM usage per run (mean over seeds). Billed tokens exclude responses served from the "
            f"cache; latency is {MISSING} where every request was answered by the cache.",
        )
    return df


def wall_clock(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    main = registry[registry["sweep"] == "main"]
    envs = _ordered(set(main["env"]), ENVS)
    rows = []
    for method in _ordered(set(main["method"]), METHODS):
        row: dict[str, Any] = {"Method": METHOD_LABEL[method]}
        for env in envs:
            minutes = (
                main[(main["method"] == method) & (main["env"] == env)]["wall_clock_s"].mean() / 60
            )
            row[ENV_LABEL[env]] = MISSING if pd.isna(minutes) else f"{minutes:.1f}"
        rows.append(row)
    df = pd.DataFrame(rows)
    _write(
        df,
        out,
        "wall_clock",
        "Mean wall-clock minutes per run. Runs shared one laptop RTX 4060 with other runs (up to five at once in the main sweep) and the language model, so wall-clock is indicative, not a controlled timing.",
    )
    return df


def ablations(
    registry: pd.DataFrame, out: Path
) -> tuple[pd.DataFrame, list[tuple[str, float, float, float]]]:
    abl = registry[registry["sweep"] == "ablations"]
    rows, points = [], []
    for label, sub in abl.groupby("label"):
        groups = {str(e): g["final_success"].tolist() for e, g in sub.groupby("env")}
        p, lo, hi = stratified_bootstrap_ci(groups)
        rows.append(
            {
                "Variant": label,
                "Envs": ", ".join(sorted(groups)),
                "Seeds": len(sub),
                "Final success, sampled (IQM [95% CI])": format_ci(p, lo, hi),
                "LLM requests / 1k steps": round(float(sub["llm_calls_per_1k_steps"].mean()), 3)
                if sub["llm_calls"].notna().any()
                else None,
                "Backend calls / 1k steps": round(
                    float(sub["llm_backend_calls_per_1k_steps"].mean()), 3
                )
                if sub["llm_calls"].notna().any()
                else None,
                "Wall-clock / run (min)": round(float(sub["wall_clock_s"].mean()) / 60, 1),
            }
        )
        points.append((str(label), p, lo, hi))
    df = pd.DataFrame(rows)
    if not df.empty:
        _write(
            df,
            out,
            "ablations",
            "Ablations (IQM [95% CI] of final teacher-off success, actions sampled).",
        )
    return df, points


def sensitivity(registry: pd.DataFrame, out: Path) -> pd.DataFrame:
    """The first baseline sweep, run with the legacy PPO lr 2.5e-4 (kept, see ADR-0011)."""
    sens = registry[registry["sweep"] == "baselines"]
    rows = []
    for method in _ordered(set(sens["method"]), METHODS):
        row: dict[str, Any] = {"Method": METHOD_LABEL[method] + " (lr 2.5e-4)"}
        for env in _ordered(set(sens["env"]), ENVS):
            vals = sens[(sens["method"] == method) & (sens["env"] == env)]["final_success"].tolist()
            p, lo, hi = stratified_bootstrap_ci({env: vals})
            row[ENV_LABEL[env]] = format_ci(p, lo, hi)
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        _write(
            df,
            out,
            "sensitivity_lr",
            "Baselines with the legacy learning rate 2.5e-4: final teacher-off success, actions "
            "sampled (IQM [95% CI], 5 seeds).",
        )
    return df


def legacy_table(repo: Path, out: Path) -> pd.DataFrame:
    rows = []
    names = {
        "ppo_simpledoorkey": "SimpleDoorKey 5-10",
        "ppo_lavadoorkey": "LavaDoorKey 5-10",
        "ppo_coloreddoorkey": "ColoredDoorKey 5-10",
        "ppo_doorkey8x8": "DoorKey 8x8",
        "ppo_doorkey12_14": "DoorKey 12-14",
    }
    for folder, label in names.items():
        csv = repo / "legacy" / "results" / folder / "metrics.csv"
        if not csv.exists():
            continue
        m = pd.read_csv(csv)
        ev = m["eval_success_rate"].dropna()
        rows.append(
            {
                "Env": label,
                "Env steps": int(m["total_steps"].iloc[-1]),
                "Final train success": round(float(m["success_rate"].iloc[-1]), 3),
                "Final eval success": round(float(ev.iloc[-1]), 3),
                "Seeds": 1,
            }
        )
    df = pd.DataFrame(rows)
    if not df.empty:
        _write(df, out, "legacy_baseline", "Original PPO-only baseline (legacy/, single seed 42).")
    return df


def aggregate_iqm(values: list[float]) -> float:
    return iqm(values)

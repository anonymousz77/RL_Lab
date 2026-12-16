"""Copy finished runs into results/ and build the run registry (Parquet + CSV)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd

from rl_lab.report.stats import steps_to_threshold

COPY = (
    "manifest.json",
    "config.yaml",
    "metrics.parquet",
    "eval_final.json",
    "llm_accounting.json",
    "events.jsonl",
)
EXCLUDED_SWEEPS = ("adhoc", "pilot", "smoke", "scratch")


def collect_runs(runs_root: Path, results: Path) -> int:
    """Copy every completed run (outside scratch sweeps) into ``results/runs``."""
    copied = 0
    for manifest_path in runs_root.rglob("manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        run_id = str(manifest.get("run_id", ""))
        if (
            manifest.get("status") != "completed"
            or run_id.split("/", maxsplit=1)[0] in EXCLUDED_SWEEPS
        ):
            continue
        dest = results / "runs" / run_id
        dest.mkdir(parents=True, exist_ok=True)
        for name in COPY:
            src = manifest_path.parent / name
            if src.exists():
                shutil.copy2(src, dest / name)
        copied += 1
    return copied


def _label(run_id: str) -> tuple[str, str, str]:
    sweep, label, *_ = run_id.split("/")
    _base, _, tag = label.partition("-")
    return sweep, label, tag


MAIN_SWEEP = "main"
ABLATION_SWEEP = "ablations"
SENSITIVITY_SWEEP = "baselines"  # first baseline sweep with the legacy lr 2.5e-4 (ADR-0011)


def main_runs(registry: pd.DataFrame) -> pd.DataFrame:
    return registry[registry["sweep"] == MAIN_SWEEP]


def build_registry(results: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for manifest_path in sorted((results / "runs").rglob("manifest.json")):
        run_dir = manifest_path.parent
        m = json.loads(manifest_path.read_text(encoding="utf-8"))
        sweep, label, tag = _label(m["run_id"])
        metrics = pd.read_parquet(run_dir / "metrics.parquet")
        final = json.loads((run_dir / "eval_final.json").read_text(encoding="utf-8"))
        acct_path = run_dir / "llm_accounting.json"
        acct = json.loads(acct_path.read_text(encoding="utf-8")) if acct_path.exists() else {}
        steps = float(m["env_steps"])
        row: dict[str, Any] = {
            "run_id": m["run_id"],
            "sweep": sweep,
            "label": label,
            "method": m["method"],
            "tag": tag,
            "env": m["env"],
            "seed": int(m["seed"]),
            "final_success": final["stochastic"]["success"],
            "final_success_greedy": final["greedy"]["success"],
            "final_return": final["stochastic"]["mean_return"],
            "env_steps": steps,
            "total_steps": int(m["total_steps"]),
            "wall_clock_s": float(m["wall_clock_s"]),
            "steps_to_50": steps_to_threshold(metrics, 0.5),
            "steps_to_80": steps_to_threshold(metrics, 0.8),
            "config_hash": m["config_hash"],
            "git_sha": m["git"]["sha"],
            "git_dirty": m["git"]["dirty"],
            "device": m.get("device"),
            "torch": m["hardware"]["torch"],
            "llm_model": m.get("llm_model"),
        }
        for key in (
            "calls",
            "backend_calls",
            "cache_hits",
            "cache_hit_rate",
            "total_tokens",
            "cached_tokens",
            "fallbacks",
            "validation_failures",
            "latency_p50_s",
            "latency_p95_s",
            "cost_usd",
        ):
            row[f"llm_{key}"] = acct.get(f"llm/{key}")
        # Latency is measured per backend call. A run whose every request was answered by the
        # shared cache has no latency sample; the gateway reports 0, which is not a measurement.
        if not acct.get("llm/backend_calls"):
            row["llm_latency_p50_s"] = row["llm_latency_p95_s"] = None
        # Oracle teachers also write llm_accounting.json (planner stats only, no llm/* keys).
        if "llm/calls" in acct:
            row["llm_calls_per_1k_steps"] = 1000 * acct["llm/calls"] / steps
            row["llm_backend_calls_per_1k_steps"] = 1000 * acct["llm/backend_calls"] / steps
            row["llm_tokens_per_1k_steps"] = 1000 * acct["llm/total_tokens"] / steps
            row["llm_all_tokens_per_1k_steps"] = (
                1000 * (acct["llm/total_tokens"] + acct["llm/cached_tokens"]) / steps
            )
        row["reflections"] = acct.get("reflexion/reflections")
        row["memory_size"] = acct.get("reflexion/memory_size")
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df.to_parquet(results / "registry.parquet", index=False)
        df.to_csv(results / "registry.csv", index=False, lineterminator="\n")
    return df

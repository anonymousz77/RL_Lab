"""``rl-lab export``: ONNX policies, recorded episodes and parity fixtures for the site."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rl_lab.envs import make_env
from rl_lab.envs.registry import VARIANTS
from rl_lab.export.episodes import layout, parity_fixtures, rollout, teacher_trace
from rl_lab.export.onnx import export_onnx, load_actor_critic
from rl_lab.runner.registry import runs_root

# The students the site's demo shows and runs live (site/src/methods.ts DEMO_METHODS).
SITE_METHODS = ("ppo", "teacher_llm", "teacher_llm_reflexion")
# Bumped whenever the shape of episodes.json changes; a manifest of another version is not reused.
# 2: per-method {"greedy", "sampled"} episodes and teacher traces.
MANIFEST_VERSION = 2


def _check_obs(env_name: str, n: int = 64) -> np.ndarray:
    env = make_env(env_name)
    rng = np.random.default_rng(0)
    obs, _ = env.reset(seed=123)
    out = [obs["image"]]
    while len(out) < n:
        obs, _, term, trunc, _ = env.step(int(rng.integers(0, 7)))
        out.append(obs["image"])
        if term or trunc:
            obs, _ = env.reset()
    return np.stack(out)


def pick_runs(registry: pd.DataFrame, env: str) -> dict[str, str]:
    """For each site method, the main-sweep run with the median final success (seed tie-break)."""
    chosen = {}
    main = registry[(registry["sweep"] == "main") & (registry["env"] == env)]
    for method in SITE_METHODS:
        sub = main[main["method"] == method].sort_values(["final_success", "seed"])
        if not sub.empty:
            chosen[method] = str(sub.iloc[len(sub) // 2]["run_id"])
    return chosen


def run_export(args: argparse.Namespace) -> int:
    results = Path(args.results)
    runs = Path(args.runs) if args.runs else runs_root()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    registry = pd.read_parquet(results / "registry.parquet")
    # "onnx" and "episodes" update their own parts of one manifest, so either can be rerun alone.
    manifest_path = out / "episodes.json"
    manifest: dict[str, Any] = {"version": MANIFEST_VERSION, "envs": {}}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        if previous.get("version") == MANIFEST_VERSION:
            manifest = previous
    exported: set[str] = set()
    for env in sorted(set(registry["env"])):
        chosen = pick_runs(registry, env)
        if not chosen:
            continue
        exported.add(env)
        env_entry: dict[str, Any] = manifest["envs"].get(env, {})
        if env_entry.get("runs") != chosen:
            env_entry = {}  # a different run was picked: nothing recorded for the old one applies
        env_entry.setdefault("models", {})
        env_entry.setdefault("layouts", [])
        env_entry["runs"] = chosen
        if args.what in ("onnx", "all"):
            env_entry["models"] = {}
            for method, run_id in chosen.items():
                path = out / "models" / f"{env}-{method}.onnx"
                report = export_onnx(runs / run_id / "policy.pt", path, _check_obs(env))
                env_entry["models"][method] = {"file": f"models/{path.name}", **report}
        if args.what in ("episodes", "all"):
            models = {m: load_actor_critic(runs / r / "policy.pt")[0] for m, r in chosen.items()}
            env_entry["layouts"] = []
            for i in range(args.layouts):
                seed = 30_000 + i
                env_obj = make_env(env)
                env_obj.reset(seed=seed)
                env_entry["layouts"].append(
                    {
                        "seed": seed,
                        "layout": layout(env_obj),
                        "episodes": {
                            m: {
                                "sampled": rollout(model, env, seed, i),
                                "greedy": rollout(model, env, seed, i, greedy=True),
                            }
                            for m, model in models.items()
                        },
                    }
                )
            env_entry["traces"] = {
                m: teacher_trace(results / "runs" / r / "events.jsonl")
                for m, r in chosen.items()
                if m.startswith("teacher_llm")
            }
        manifest["envs"][env] = env_entry
    # Tasks the results no longer cover keep no demo entry.
    manifest["envs"] = {k: v for k, v in manifest["envs"].items() if k in exported}
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if args.what in ("onnx", "all"):
        # Policies no entry references (a method or task no longer exported) are not served.
        referenced = {
            m["file"] for e in manifest["envs"].values() for m in e.get("models", {}).values()
        }
        for stale in sorted((out / "models").glob("*.onnx")):
            if f"models/{stale.name}" not in referenced:
                stale.unlink()
    fixtures = parity_fixtures(list(VARIANTS), episodes=6, steps=200)
    fixture_path = Path(args.fixtures)
    fixture_path.parent.mkdir(parents=True, exist_ok=True)
    fixture_path.write_text(json.dumps(fixtures), encoding="utf-8")
    print(f"[export] wrote {manifest_path} and {fixture_path}")
    return 0

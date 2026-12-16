"""Expand a sweep file into runs and execute them in a resumable process pool.

Sweep file::

    name: main
    env_set:                       # optional per-env overrides for every group
      12-14: {run.total_steps: 2000000}
    groups:
      - method: ppo                # label used in run ids
        config: ../methods/ppo.yaml
        envs: [simple, lava]
        seeds: [1, 2, 3]
        tag: lr-high               # optional, appended to the method label
        set: {ppo.lr: 0.001}       # optional overrides

Run ids are ``<sweep>/<method>[-<tag>]/<env>/s<seed>``; each run lives in
``$RL_LAB_RUNS/<run id>``. Completed runs whose config hash matches are skipped;
interrupted runs resume from their last checkpoint.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import time
import traceback
from collections import Counter
from collections.abc import Iterable
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from rl_lab.config import (
    ExperimentConfig,
    apply_overrides,
    config_hash,
    load_yaml_tree,
    stored_config_hash,
)
from rl_lab.llm.backends.ollama import installed_models, loaded_models, unload_model
from rl_lab.runner.memory import (
    MemoryBudget,
    ModelRef,
    Reservation,
    idle_models,
    llm_reservation,
    local_ports,
    server_commit_gb,
    snapshot,
)
from rl_lab.runner.registry import Manifest, runs_root


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    config: dict[str, Any] = field(hash=False, compare=False)
    uses_llm: bool = False  # needs a live model (replayed LLM runs read a file instead)
    expected_hash: str = ""


def load_sweep(path: Path, overrides: dict[str, Any] | None = None) -> tuple[str, list[RunSpec]]:
    """Expand a sweep file into run specs. ``overrides`` apply to its LLM-teacher runs only
    (``rl-lab sweep --replay`` uses them to serve every answer from the replay table)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    name = str(data["name"])
    env_set: dict[str, dict[str, Any]] = data.get("env_set", {}) or {}
    extra = dict(overrides or {})
    specs: list[RunSpec] = []
    seen: set[str] = set()
    for group in data["groups"]:
        base = load_yaml_tree(path.parent / group["config"])
        label = group["method"] + (f"-{group['tag']}" if group.get("tag") else "")
        for env in group["envs"]:
            for seed in group["seeds"]:
                per_run: dict[str, Any] = {"env.name": env, "run.seed": int(seed)}
                per_run.update(env_set.get(env, {}))
                per_run.update(group.get("set", {}) or {})
                cfg_dict = apply_overrides(base, per_run)
                cfg = ExperimentConfig.model_validate(cfg_dict)
                if extra and cfg.uses_llm:
                    cfg_dict = apply_overrides(cfg_dict, extra)
                    cfg = ExperimentConfig.model_validate(cfg_dict)
                run_id = f"{name}/{label}/{env}/s{seed}"
                if run_id in seen:
                    raise ValueError(f"duplicate run id {run_id}")
                seen.add(run_id)
                specs.append(RunSpec(run_id, cfg_dict, cfg.needs_llm_server, config_hash(cfg)))
    return name, specs


def run_state(spec: RunSpec) -> str:
    """completed | running | failed | stale | changed | pending.

    ``stale``: completed under a different config (kept, never overwritten).
    ``changed``: unfinished under a different config (restarted from scratch).
    """
    m = Manifest.load(runs_root() / spec.run_id)
    if m is None:
        return "pending"
    status = str(m.data.get("status"))
    if current_hash(runs_root() / spec.run_id) not in (None, spec.expected_hash):
        return "stale" if status == "completed" else "changed"
    return status


def current_hash(run_dir: Path) -> str | None:
    """Hash of the run's stored config under the *current* schema.

    New config fields get their defaults when an older run's ``config.yaml`` is loaded,
    so adding a field never marks finished runs stale; changing a value does. The hash
    recorded at run time stays in the manifest as provenance.
    """
    stored = stored_config_hash(run_dir)
    if stored is not None:
        return stored
    m = Manifest.load(run_dir)
    return None if m is None else m.data.get("config_hash")


def _execute(run_id: str, cfg_dict: dict[str, Any], resume: bool = True) -> tuple[str, str, str]:
    """Worker entry point (runs in a fresh spawned process)."""
    from rl_lab.train.trainer import Trainer

    run_dir = runs_root() / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "train.log"
    try:
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:

            def log(line: str) -> None:
                fh.write(line + "\n")
                fh.flush()

            cfg = ExperimentConfig.model_validate(cfg_dict)
            Trainer(cfg, run_dir, run_id, log=log).train(resume=resume)
        return run_id, "completed", ""
    except BaseException as exc:
        with open(log_path, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(traceback.format_exc())
        return run_id, "failed", f"{type(exc).__name__}: {exc}"


def _write_status(sweep: str, counts: Counter[str], started: float) -> None:
    root = runs_root() / sweep
    root.mkdir(parents=True, exist_ok=True)
    (root / "sweep_status.json").write_text(
        json.dumps(
            {"counts": dict(counts), "elapsed_s": round(time.time() - started, 1)}, indent=2
        ),
        encoding="utf-8",
        newline="\n",
    )


@dataclass
class _LLMServers:
    """Ollama models needed by unfinished runs; unloads models nobody needs any more."""

    specs: list[RunSpec]
    enabled: bool = True
    released: set[ModelRef] = field(default_factory=set)

    @staticmethod
    def ref(spec: RunSpec) -> ModelRef | None:
        llm = spec.config.get("llm") or {}
        if not spec.uses_llm or llm.get("backend", "ollama") != "ollama":
            return None
        return ModelRef(
            str(llm.get("base_url") or "http://127.0.0.1:11434"),
            str(llm.get("model") or ""),
        )

    def needed(self, unfinished: list[RunSpec]) -> set[ModelRef]:
        return {r for s in unfinished if (r := self.ref(s)) is not None}

    def servers(self) -> set[str]:
        return {r.base_url for s in self.specs if (r := self.ref(s)) is not None}

    def reservation(self, unfinished: list[RunSpec]) -> Reservation:
        if not self.enabled:
            return Reservation()
        return llm_reservation(
            self.needed(unfinished),
            loaded_models,
            installed_models,
            server_commit=lambda: server_commit_gb(local_ports(self.servers())),
            servers=self.servers(),
        )

    def release_idle(self, unfinished: list[RunSpec]) -> None:
        if not self.enabled:
            return
        for ref in idle_models(self.needed(unfinished), self.servers(), loaded_models):
            if ref not in self.released and unload_model(ref.base_url, ref.model):
                self.released.add(ref)
                print(f"[sweep] unloaded idle model {ref.model} ({ref.base_url})", flush=True)


def run_sweep(
    path: Path,
    workers: int,
    llm_workers: int,
    dry_run: bool = False,
    only: str | None = None,
    budget: MemoryBudget | None = None,
    poll_s: float = 20.0,
    overrides: dict[str, Any] | None = None,
) -> int:
    """Run every unfinished run of a sweep.

    ``workers`` is a hard cap on concurrent runs and ``llm_workers`` on concurrent LLM
    runs. With a ``budget`` a run is only started while the machine keeps the budget's
    memory floors (see :mod:`rl_lab.runner.memory`); without one the caps alone apply.
    """
    name, specs = load_sweep(path, overrides)
    if only:
        specs = [s for s in specs if only in s.run_id]
    states = {s.run_id: run_state(s) for s in specs}
    stale = [rid for rid, st in states.items() if st == "stale"]
    if stale:
        print(f"[sweep] {len(stale)} run(s) completed with a different config; not overwritten:")
        for rid in stale[:10]:
            print("   ", rid)
    changed = [rid for rid, st in states.items() if st == "changed"]
    if changed:
        print(f"[sweep] {len(changed)} unfinished run(s) changed config; restarting from scratch")
    todo = [s for s in specs if states[s.run_id] not in ("completed", "stale")]
    done_count = len(specs) - len(todo)
    print(f"[sweep] {name}: {len(specs)} runs, {done_count} done/stale, {len(todo)} to run")
    if dry_run:
        for s in todo:
            print("   ", s.run_id, "(llm)" if s.uses_llm else "")
        return 0
    started = time.time()
    counts: Counter[str] = Counter(states.values())
    pending = list(todo)
    running: dict[Future[tuple[str, str, str]], RunSpec] = {}
    launched_at: dict[str, float] = {}
    llm = _LLMServers(specs, enabled=budget is not None)
    failures = 0
    waiting_at = -1  # running count when "waiting for memory" was last printed
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as pool:
        while pending or running:
            llm_running = sum(1 for s in running.values() if s.uses_llm)
            now = time.time()
            while pending and len(running) < workers:
                pick = next(
                    (s for s in pending if not s.uses_llm or llm_running < llm_workers), None
                )
                if pick is None:
                    break
                if budget is not None:
                    warming = sum(
                        1
                        for s in running.values()
                        if now - launched_at.get(s.run_id, 0.0) < budget.warmup_s
                    )
                    extra = llm.reservation([*running.values(), *pending])
                    snap = snapshot()
                    if not budget.admits(snap, warming, extra):
                        if running:
                            if waiting_at != len(running):
                                print(
                                    f"[sweep] {len(running)} running; waiting for memory "
                                    f"({budget.describe(snap)})",
                                    flush=True,
                                )
                                waiting_at = len(running)
                            break
                        print(
                            f"[sweep] starting one run below the memory floor so the sweep "
                            f"can progress ({budget.describe(snap)})",
                            flush=True,
                        )
                pending.remove(pick)
                resume = states.get(pick.run_id) != "changed"
                running[pool.submit(_execute, pick.run_id, pick.config, resume)] = pick
                launched_at[pick.run_id] = time.time()
                llm_running += int(pick.uses_llm)
                waiting_at = -1
            timeout = poll_s if (pending and budget is not None) else None
            done, _ = wait(list(running), timeout=timeout, return_when=FIRST_COMPLETED)
            for fut in done:
                spec = running.pop(fut)
                launched_at.pop(spec.run_id, None)
                run_id, status, error = fut.result()
                counts[status] += 1
                failures += status == "failed"
                elapsed = (time.time() - started) / 60
                print(f"[sweep] {status:9s} {run_id} ({elapsed:.1f} min) {error}", flush=True)
            if done:
                llm.release_idle([*running.values(), *pending])
                _write_status(name, Counter(run_state(s) for s in specs), started)
    print(f"[sweep] finished: {dict(Counter(run_state(s) for s in specs))}")
    return 1 if failures else 0


def print_status(path: Path) -> None:
    name, specs = load_sweep(path)
    by_state: dict[str, list[str]] = {}
    for s in specs:
        by_state.setdefault(run_state(s), []).append(s.run_id)
    print(f"[sweep] {name}: {len(specs)} runs")
    for state, ids in sorted(by_state.items()):
        print(f"  {state:9s} {len(ids)}")
        if state in ("failed", "stale", "running"):
            for rid in ids[:20]:
                print("     ", rid)


def iter_run_dirs(root: Path) -> Iterable[Path]:
    for manifest in root.rglob("manifest.json"):
        yield manifest.parent

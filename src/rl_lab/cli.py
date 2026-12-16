"""Command-line interface: ``rl-lab train | eval | sweep | replay | report | export``."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rl_lab import __version__
from rl_lab.config import load_config, parse_value


def _overrides(pairs: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for pair in pairs:
        if "=" not in pair:
            raise SystemExit(f"--set expects key=value, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = parse_value(value)
    return out


def replay_overrides(table: str | None) -> dict[str, Any]:
    """``--replay [TABLE]``: serve LLM answers from the replay table, never a live model."""
    if table is None:
        return {}
    out: dict[str, Any] = {"llm.cache.mode": "replay"}
    if table:
        out["llm.cache.replay"] = table
    return out


def _add_replay_flag(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--replay",
        nargs="?",
        const="",
        default=None,
        metavar="TABLE",
        help="LLM-teacher runs read every answer from the replay table (default "
        "results/llm/replay.jsonl.gz) and never ask a live model; a request the table has "
        "no answer for stops the run",
    )


def cmd_train(args: argparse.Namespace) -> int:
    from rl_lab.llm.replay import ReplayError, ReplayMissError
    from rl_lab.runner.registry import runs_root
    from rl_lab.train.trainer import ConfigMismatchError, Trainer

    overrides = _overrides(args.set)
    if args.env:
        overrides["env.name"] = args.env
    if args.seed is not None:
        overrides["run.seed"] = args.seed
    if args.steps is not None:
        overrides["run.total_steps"] = args.steps
    cfg = load_config(args.config, overrides)
    if cfg.uses_llm and args.replay is not None:
        cfg = load_config(args.config, {**overrides, **replay_overrides(args.replay)})
    trainer_id = args.run_id or f"adhoc/{Path(args.config).stem}/{cfg.env.name}/s{cfg.run.seed}"
    run_dir = Path(args.run_dir) if args.run_dir else runs_root() / trainer_id
    try:
        trainer = Trainer(cfg, run_dir, trainer_id)
        final = trainer.train(resume=not args.no_resume)
    except ConfigMismatchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (ReplayMissError, ReplayError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    print(json.dumps(final, indent=2))
    return 0


def cmd_eval(args: argparse.Namespace) -> int:
    from rl_lab.agent.model import ActorCritic
    from rl_lab.train.checkpoint import load_policy
    from rl_lab.train.evaluate import evaluate

    state = load_policy(Path(args.policy))
    meta = state["meta"]
    model = ActorCritic(
        tuple(meta["obs_shape"]), meta["n_actions"], meta["channels"], meta["hidden"], meta["pool"]
    )
    model.load_state_dict(state["model"])
    model.eval()
    env = args.env or meta["env"]
    res = evaluate(model, env, args.episodes, greedy=args.greedy, seed=args.seed)
    print(json.dumps({"env": env, "greedy": args.greedy, **res.__dict__}, indent=2))
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    from rl_lab.runner.memory import MemoryBudget, Reservation
    from rl_lab.runner.sweep import print_status, run_sweep

    if args.status:
        print_status(Path(args.sweep))
        return 0
    budget = (
        None
        if args.no_memory_guard
        else MemoryBudget(
            min_available_gb=args.min_free_gb,
            min_commit_headroom_gb=args.min_commit_headroom_gb,
            run=Reservation(args.run_ram_gb, args.run_commit_gb),
        )
    )
    return run_sweep(
        Path(args.sweep),
        workers=args.workers,
        llm_workers=args.llm_workers,
        dry_run=args.dry_run,
        only=args.only,
        budget=budget,
        overrides=replay_overrides(args.replay),
    )


def cmd_replay(args: argparse.Namespace) -> int:
    from rl_lab.config import CacheConfig
    from rl_lab.teacher.replay import export_replay_table, summarise, verify_replay_table

    runs = Path(args.runs)
    if args.action == "export":
        cache = Path(args.cache or CacheConfig().resolved_path())
        report = export_replay_table(runs, cache, Path(args.table))
        summary = {**report.table.as_dict(), **summarise(report.checks)}
        print(json.dumps(summary, indent=2))
        return 0
    checks = verify_replay_table(runs, Path(args.table))
    summary = summarise(checks)
    print(json.dumps(summary, indent=2))
    on = summary["cache_on"]
    ok = on["runs"] > 0 and on["runs_exact"] == on["runs"]
    print(
        f"{on['runs_exact']}/{on['runs']} runs that read the cache replay exactly "
        f"({on['plans_matched']}/{on['plans']} plans, "
        f"{on['reflections_matched']}/{on['reflections']} lessons)",
        file=sys.stderr,
    )
    off = summary["cache_off"]
    if off["runs"]:
        print(
            f"cache-off runs asked the live model and stored nothing: "
            f"{off['plans_matched']}/{off['plans']} of their plans equal the stored answers",
            file=sys.stderr,
        )
    return 0 if ok else 1


def cmd_report(args: argparse.Namespace) -> int:
    from rl_lab.report.build import build_report

    build_report(
        results=Path(args.results),
        runs=Path(args.runs) if args.runs else None,
        collect=args.collect,
    )
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from rl_lab.export.cli import run_export

    rc: int = run_export(args)
    return rc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rl-lab", description=__doc__)
    p.add_argument("--version", action="version", version=f"rl-lab {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="train one run (resumes if a checkpoint exists)")
    t.add_argument("--config", required=True, help="method YAML (e.g. configs/methods/ppo.yaml)")
    t.add_argument("--env", help="variant: simple | lava | colored | 8x8 | 12-14")
    t.add_argument("--seed", type=int)
    t.add_argument("--steps", type=int, help="override run.total_steps")
    t.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    t.add_argument("--run-id")
    t.add_argument("--run-dir")
    t.add_argument("--no-resume", action="store_true")
    _add_replay_flag(t)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("eval", help="evaluate a saved policy with the teacher off")
    e.add_argument("--policy", required=True, help="path to a run's policy.pt")
    e.add_argument("--env")
    e.add_argument("--episodes", type=int, default=256)
    e.add_argument("--greedy", action="store_true")
    e.add_argument("--seed", type=int, default=0)
    e.set_defaults(func=cmd_eval)

    s = sub.add_parser("sweep", help="run a sweep file in a resumable process pool")
    s.add_argument("sweep", help="sweep YAML (e.g. configs/sweeps/main.yaml)")
    s.add_argument(
        "--workers",
        type=int,
        default=8,
        help="hard cap on concurrent runs; within it, memory decides (see --min-free-gb)",
    )
    s.add_argument("--llm-workers", type=int, default=3, help="cap on concurrent LLM runs")
    mem = s.add_argument_group("memory guard (start a run only while these floors hold)")
    mem.add_argument("--min-free-gb", type=float, default=2.5, help="available RAM floor")
    mem.add_argument(
        "--min-commit-headroom-gb",
        type=float,
        default=4.0,
        help="Windows commit-charge headroom floor (ignored on Linux/macOS)",
    )
    mem.add_argument("--run-ram-gb", type=float, default=1.7, help="resident size of one run")
    mem.add_argument("--run-commit-gb", type=float, default=2.4, help="commit of one run")
    mem.add_argument("--no-memory-guard", action="store_true", help="use the fixed caps only")
    s.add_argument("--only", help="substring filter on run ids")
    s.add_argument("--dry-run", action="store_true")
    s.add_argument("--status", action="store_true")
    _add_replay_flag(s)
    s.set_defaults(func=cmd_sweep)

    rp = sub.add_parser(
        "replay", help="export or verify the replay table of the committed LLM answers"
    )
    rp.add_argument(
        "action",
        choices=["export", "verify"],
        help="export: write the answers the runs used from the response cache; "
        "verify: check that the table reproduces every committed plan and lesson",
    )
    rp.add_argument("--runs", default="results/runs", help="runs whose answers to export/check")
    rp.add_argument("--table", default="results/llm/replay.jsonl.gz")
    rp.add_argument("--cache", help="response cache to export from (default $RL_LAB_CACHE)")
    rp.set_defaults(func=cmd_replay)

    r = sub.add_parser("report", help="build figures and tables from results/")
    r.add_argument("--results", default="results")
    r.add_argument("--runs", help="runs root to collect from (default $RL_LAB_RUNS)")
    r.add_argument("--collect", action="store_true", help="copy finished runs into results/")
    r.set_defaults(func=cmd_report)

    x = sub.add_parser("export", help="export ONNX policies and recorded episodes for the site")
    x.add_argument("what", choices=["onnx", "episodes", "all"])
    x.add_argument("--results", default="results")
    x.add_argument("--runs", help="runs root (default $RL_LAB_RUNS)")
    x.add_argument("--out", default="site/public/data")
    x.add_argument("--layouts", type=int, default=8)
    x.add_argument(
        "--fixtures",
        default="site/tests/fixtures/parity.json",
        help="where to write the TypeScript environment's parity fixtures",
    )
    x.set_defaults(func=cmd_export)
    return p


# One BLAS/OpenMP thread per process: runs are parallelised across processes, and
# per-process thread pools multiply memory and contend for cores.
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


def main(argv: Sequence[str] | None = None) -> int:
    for var in THREAD_ENV:
        os.environ.setdefault(var, "1")
    args = build_parser().parse_args(argv)
    rc: int = args.func(args)
    return rc


if __name__ == "__main__":
    sys.exit(main())

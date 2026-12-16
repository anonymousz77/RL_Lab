"""The single training loop shared by every method (PPO, bonuses, teachers)."""

from __future__ import annotations

import json
import math
import os
import random
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil
import torch

from rl_lab.agent.gae import compute_gae
from rl_lab.agent.model import ActorCritic
from rl_lab.agent.ppo import Batch, PPOHyper, ppo_update
from rl_lab.config import ExperimentConfig, config_hash, dump_config, stored_config_hash
from rl_lab.envs.registry import variant
from rl_lab.envs.vector import DoorKeyVecEnv, Outcome
from rl_lab.explore.count import CountBonus
from rl_lab.explore.rnd import RNDBonus
from rl_lab.hostperf import disable_power_throttling
from rl_lab.runner.registry import Manifest
from rl_lab.seeding import env_seeds, seed_everything
from rl_lab.teacher.base import Teacher
from rl_lab.teacher.distill import DistillSchedule
from rl_lab.train.checkpoint import load_checkpoint, save_checkpoint, save_policy
from rl_lab.train.evaluate import evaluate

Logger = Callable[[str], None]


def resolve_device(choice: str) -> torch.device:
    """Pick the network device. CUDA determinism needs a fixed cuBLAS workspace."""
    if choice == "cpu" or (choice == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("run.device=cuda but CUDA is not available")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    return torch.device("cuda")


class EventLog:
    """Append-only JSONL event stream that can be truncated back to a checkpoint."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def write(self, kind: str, **payload: Any) -> None:
        self._fh.write(json.dumps({"kind": kind, **payload}, sort_keys=True) + "\n")
        self._fh.flush()

    def offset(self) -> int:
        self._fh.flush()
        return self._fh.tell()

    def truncate(self, offset: int) -> None:
        self._fh.close()
        with open(self.path, "r+b") as f:
            # Never extend the file: a shorter log than the checkpoint expects is left as is
            # rather than padded with NUL bytes.
            f.truncate(min(offset, self.path.stat().st_size))
        self._fh = open(self.path, "a", encoding="utf-8", newline="\n")  # noqa: SIM115

    def close(self) -> None:
        self._fh.close()


class ConfigMismatchError(RuntimeError):
    """A run directory's checkpoint was produced by a different configuration."""


class Trainer:
    """Trains one (method, env, seed) run inside ``run_dir``; resumable."""

    def __init__(
        self,
        cfg: ExperimentConfig,
        run_dir: Path,
        run_id: str,
        log: Logger = print,
        teacher_factory: Callable[[ExperimentConfig, EventLog], Teacher] | None = None,
    ) -> None:
        self.cfg = cfg
        self.run_dir = run_dir
        self.run_id = run_id
        self.log = log
        run_dir.mkdir(parents=True, exist_ok=True)
        disable_power_throttling()
        torch.set_num_threads(cfg.run.torch_threads)
        self.device = resolve_device(cfg.run.device)
        torch.use_deterministic_algorithms(True)
        seed_everything(cfg.run.seed)

        self.variant = variant(cfg.env.name)
        self.envs = DoorKeyVecEnv(
            self.variant.name, cfg.env.num_envs, env_seeds(cfg.run.seed, cfg.env.num_envs)
        )
        self.obs = self.envs.reset()
        self.model = ActorCritic(
            self.envs.obs_shape,
            self.envs.action_count,
            cfg.model.channels,
            cfg.model.hidden,
            cfg.model.pool,
        ).to(self.device)
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=cfg.ppo.lr, eps=cfg.ppo.adam_eps
        )
        self.hp = PPOHyper(
            clip=cfg.ppo.clip,
            epochs=cfg.ppo.epochs,
            minibatches=cfg.ppo.minibatches,
            ent_coef=cfg.ppo.ent_coef,
            vf_coef=cfg.ppo.vf_coef,
            max_grad_norm=cfg.ppo.max_grad_norm,
            norm_adv=cfg.ppo.norm_adv,
            clip_vloss=cfg.ppo.clip_vloss,
        )
        self.count_bonus: CountBonus | None = None
        self.rnd: RNDBonus | None = None
        if cfg.bonus.kind == "count":
            self.count_bonus = CountBonus(cfg.bonus.beta)
        elif cfg.bonus.kind == "rnd":
            r = cfg.bonus.rnd
            self.rnd = RNDBonus(
                self.envs.obs_shape,
                cfg.bonus.beta,
                r.feature_dim,
                r.lr,
                r.update_proportion,
                str(self.device),
            )
        self.events = EventLog(run_dir / "events.jsonl")
        self.teacher: Teacher | None = None
        self.schedule: DistillSchedule | None = None
        if cfg.teacher.kind != "none":
            if teacher_factory is None:
                from rl_lab.teacher.build import build_teacher

                teacher_factory = build_teacher
            self.teacher = teacher_factory(cfg, self.events)
            self.schedule = DistillSchedule(cfg.teacher.distill, cfg.total_updates)

        self.update = 0
        self.env_steps = 0
        self.wall_offset = 0.0
        self.rows: list[dict[str, Any]] = []
        self.recent_success: deque[float] = deque(maxlen=100)
        self.manifest: Manifest | None = None

    # ------------------------------------------------------------------ state
    def _state(self) -> dict[str, Any]:
        return {
            "update": self.update,
            "env_steps": self.env_steps,
            "wall": self.wall_offset + (time.perf_counter() - self._t0),
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "envs": self.envs,
            "obs": self.obs,
            "rng": {
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "python": random.getstate(),
            },
            "count": self.count_bonus.state_dict() if self.count_bonus else None,
            "rnd": self.rnd.state_dict() if self.rnd else None,
            "teacher": self.teacher.state_dict() if self.teacher else None,
            "schedule": self.schedule.state_dict() if self.schedule else None,
            "rows": self.rows,
            "recent_success": list(self.recent_success),
            "events_offset": self.events.offset(),
        }

    def _restore(self, state: dict[str, Any]) -> None:
        self.update = int(state["update"])
        self.env_steps = int(state["env_steps"])
        self.wall_offset = float(state["wall"])
        self.model.load_state_dict(state["model"])  # tensors are mapped to the model's device
        self.optimizer.load_state_dict(state["optimizer"])
        self.envs.close()
        self.envs = state["envs"]
        self.obs = state["obs"]
        torch.set_rng_state(state["rng"]["torch"])
        np.random.set_state(state["rng"]["numpy"])
        random.setstate(state["rng"]["python"])
        if self.count_bonus and state["count"]:
            self.count_bonus.load_state_dict(state["count"])
        if self.rnd and state["rnd"]:
            self.rnd.load_state_dict(state["rnd"])
        if self.teacher and state["teacher"]:
            self.teacher.load_state_dict(state["teacher"])
        if self.schedule and state["schedule"]:
            self.schedule.load_state_dict(state["schedule"])
        self.rows = list(state["rows"])
        self.recent_success = deque(state["recent_success"], maxlen=100)
        self.events.truncate(int(state["events_offset"]))

    def _clear_outputs(self) -> None:
        """Remove a previous attempt's checkpoint and results before starting from scratch."""
        for name in (
            "checkpoints/latest.pt",
            "metrics.parquet",
            "eval_final.json",
            "llm_accounting.json",
            "policy.pt",
        ):
            (self.run_dir / name).unlink(missing_ok=True)

    @property
    def ckpt_path(self) -> Path:
        return self.run_dir / "checkpoints" / "latest.pt"

    def checkpoint(self) -> None:
        save_checkpoint(self.ckpt_path, self._state())
        self._write_metrics()

    def _write_metrics(self) -> None:
        if self.rows:
            pd.DataFrame(self.rows).to_parquet(self.run_dir / "metrics.parquet", index=False)

    # ------------------------------------------------------------------ loop
    def _distill_coef(self) -> float:
        return self.schedule.coef if self.schedule else 0.0

    def collect(self) -> tuple[Batch, dict[str, float]]:
        cfg = self.cfg
        T, N = cfg.ppo.rollout, cfg.env.num_envs
        shape = self.envs.obs_shape
        n_act = self.envs.action_count
        obs_buf = np.zeros((T, N, *shape), dtype=np.uint8)
        act_buf = np.zeros((T, N), dtype=np.int64)
        logp_buf = np.zeros((T, N), dtype=np.float32)
        val_buf = np.zeros((T, N), dtype=np.float32)
        rew_buf = np.zeros((T, N), dtype=np.float32)
        int_buf = np.zeros((T, N), dtype=np.float32)
        term_buf = np.zeros((T, N), dtype=bool)
        trunc_buf = np.zeros((T, N), dtype=bool)
        tval_buf = np.zeros((T, N), dtype=np.float32)
        use_teacher = self.teacher is not None and self._distill_coef() > 0.0
        tprob_buf = np.zeros((T, N, n_act), dtype=np.float32) if use_teacher else None
        episodes: list[tuple[float, int, Outcome]] = []
        teacher_time = 0.0

        for t in range(T):
            obs_t = torch.as_tensor(self.obs, device=self.device)
            with torch.no_grad():
                logits, value = self.model(obs_t)
                log_probs = torch.log_softmax(logits.cpu(), dim=-1)
                action = torch.multinomial(log_probs.exp(), 1).squeeze(1)
                logp = log_probs.gather(1, action.unsqueeze(1)).squeeze(1)
                value = value.cpu()
            obs_buf[t] = self.obs
            act_buf[t] = action.numpy()
            logp_buf[t] = logp.numpy()
            val_buf[t] = value.numpy()
            if use_teacher:
                assert self.teacher is not None and tprob_buf is not None
                t0 = time.perf_counter()
                tprob_buf[t] = self.teacher.probs(self.obs)
                teacher_time += time.perf_counter() - t0
            prev_obs = self.obs
            res = self.envs.step(act_buf[t])
            rew_buf[t] = res.rewards
            term_buf[t] = res.terminated
            trunc_buf[t] = res.truncated
            next_obs = res.obs.copy()
            for i, fo in res.final_obs.items():
                next_obs[i] = fo
            if self.count_bonus is not None:
                int_buf[t] = self.count_bonus(next_obs)
            elif self.rnd is not None:
                int_buf[t] = self.rnd(next_obs)
            trunc_idx = [i for i in res.final_obs if res.truncated[i] and not res.terminated[i]]
            if trunc_idx:
                with torch.no_grad():
                    finals = np.stack([res.final_obs[i] for i in trunc_idx])
                    _, tv = self.model(torch.as_tensor(finals, device=self.device))
                tval_buf[t, trunc_idx] = tv.cpu().numpy()
            if self.teacher is not None:
                self.teacher.observe(prev_obs, act_buf[t], res)
            for ep in res.episodes:
                episodes.append((ep.episode_return, ep.length, ep.outcome))
            self.obs = res.obs

        with torch.no_grad():
            _, last_v = self.model(torch.as_tensor(self.obs, device=self.device))
            last_v = last_v.cpu()
        total_rew = torch.as_tensor(rew_buf + int_buf)
        adv, ret = compute_gae(
            total_rew,
            torch.as_tensor(val_buf),
            torch.as_tensor(term_buf),
            torch.as_tensor(trunc_buf),
            last_v,
            torch.as_tensor(tval_buf),
            cfg.ppo.gamma,
            cfg.ppo.gae_lambda,
        )
        B = T * N
        dev = self.device
        batch = Batch(
            obs=torch.as_tensor(obs_buf.reshape(B, *shape), device=dev),
            actions=torch.as_tensor(act_buf.reshape(B), device=dev),
            logp=torch.as_tensor(logp_buf.reshape(B), device=dev),
            values=torch.as_tensor(val_buf.reshape(B), device=dev),
            advantages=adv.reshape(B).to(dev),
            returns=ret.reshape(B).to(dev),
            teacher_probs=(
                torch.as_tensor(tprob_buf.reshape(B, n_act), device=dev)
                if tprob_buf is not None
                else None
            ),
            teacher_mask=(
                torch.ones(B, dtype=torch.bool, device=dev) if tprob_buf is not None else None
            ),
        )
        self.env_steps += B
        stats: dict[str, float] = {
            "train/episodes": float(len(episodes)),
            "train/success": math.nan,
            "train/return": math.nan,
            "train/length": math.nan,
            "train/lava": math.nan,
            "train/timeout": math.nan,
            "bonus/intrinsic_mean": float(int_buf.mean()),
            "teacher/active": float(use_teacher),
            "teacher/seconds": teacher_time,
        }
        if episodes:
            outcomes = np.array([int(o) for _, _, o in episodes])
            stats["train/success"] = float(np.mean(outcomes == Outcome.SUCCESS))
            stats["train/return"] = float(np.mean([r for r, _, _ in episodes]))
            stats["train/length"] = float(np.mean([n for _, n, _ in episodes]))
            stats["train/lava"] = float(np.mean(outcomes == Outcome.LAVA))
            stats["train/timeout"] = float(np.mean(outcomes == Outcome.TIMEOUT))
            self.recent_success.extend(float(o == Outcome.SUCCESS) for o in outcomes)
        return batch, stats

    def train(self, resume: bool = True) -> dict[str, Any]:
        cfg = self.cfg
        self.manifest = Manifest.load(self.run_dir)
        if resume and self.ckpt_path.exists():
            previous = stored_config_hash(self.run_dir)
            if previous is not None and previous != config_hash(cfg):
                raise ConfigMismatchError(
                    f"{self.run_dir} holds a checkpoint for a different config "
                    f"({previous} != {config_hash(cfg)}); start over without resuming "
                    "or use another run directory"
                )
            self._restore(load_checkpoint(self.ckpt_path))
            self.log(f"[{self.run_id}] resumed at update {self.update} ({self.env_steps:,} steps)")
        else:
            self._clear_outputs()
            self.events.truncate(0)
        (self.run_dir / "config.yaml").write_text(dump_config(cfg), encoding="utf-8", newline="\n")
        fields = {
            "method": self.method_name(),
            "env": self.variant.name,
            "gym_id": self.variant.gym_id,
            "seed": cfg.run.seed,
            "config_hash": config_hash(cfg),
            "total_steps": cfg.run.total_steps,
            "llm_model": cfg.llm.model if cfg.uses_llm else None,
            "llm_backend": cfg.llm.backend if cfg.uses_llm else None,
            "device": str(self.device),
        }
        if cfg.uses_llm:
            # One entry per distinct source of answers this run has used (a resumed run can
            # meet a different server), so the manifest says exactly what served it.
            from rl_lab.llm.gateway import llm_provenance

            seen = list(self.manifest.data.get("llm_provenance", [])) if self.manifest else []
            current = llm_provenance(cfg.llm)
            fields["llm_provenance"] = seen if current in seen else [*seen, current]
        if self.manifest is None:
            self.manifest = Manifest.create(self.run_dir, run_id=self.run_id, **fields)
        else:
            self.manifest.update(status="running", **fields)
        self._t0 = time.perf_counter()
        process = psutil.Process()
        total_updates = cfg.total_updates
        try:
            while self.update < total_updates:
                t_update = time.perf_counter()
                coef = self._distill_coef()
                batch, stats = self.collect()
                losses = ppo_update(self.model, self.optimizer, batch, self.hp, coef)
                if self.rnd is not None:
                    stats["rnd/loss"] = self.rnd.update(batch.obs, cfg.ppo.minibatches)
                self.update += 1
                recent = float(np.mean(self.recent_success)) if self.recent_success else 0.0
                if self.schedule is not None:
                    self.schedule.step(recent)
                if self.teacher is not None:
                    self.teacher.end_update(self.update)
                dt = time.perf_counter() - t_update
                row: dict[str, Any] = {
                    "update": self.update,
                    "env_steps": self.env_steps,
                    "wall_s": self.wall_offset + (time.perf_counter() - self._t0),
                    "sps": batch.obs.shape[0] / dt,
                    "distill/coef": coef,
                    **stats,
                    **losses,
                    "rss_mb": process.memory_info().rss / 2**20,
                }
                if self.teacher is not None:
                    row.update(self.teacher.stats())
                if self.update % cfg.run.eval_every == 0 or self.update == total_updates:
                    ev = evaluate(
                        self.model,
                        self.variant.name,
                        cfg.run.eval_episodes,
                        seed=cfg.run.seed,
                        device=str(self.device),
                    )
                    row.update(ev.as_dict("eval"))
                self.rows.append(row)
                self._log_row(row, total_updates)
                if self.update % cfg.run.checkpoint_every == 0:
                    self.checkpoint()
            return self._finish()
        except BaseException as exc:
            self.manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            self.events.close()
            if self.teacher is not None:
                self.teacher.close()

    def method_name(self) -> str:
        cfg = self.cfg
        if cfg.teacher.kind == "llm":
            return "teacher_llm_reflexion" if cfg.reflexion.enabled else "teacher_llm"
        if cfg.teacher.kind == "oracle":
            return "teacher_oracle"
        return {"none": "ppo", "count": "ppo_count", "rnd": "ppo_rnd"}[cfg.bonus.kind]

    def _log_row(self, row: dict[str, Any], total: int) -> None:
        ev = row.get("eval/success")
        ev_s = f" eval={ev:.2f}" if ev is not None else ""
        tr = row["train/success"]
        tr_s = "  -  " if math.isnan(tr) else f"{tr:.2f}"
        self.log(
            f"[{self.run_id}] upd {self.update}/{total} steps {self.env_steps:,} "
            f"sps {row['sps']:.0f} train={tr_s}{ev_s} lam={row['distill/coef']:.3f}"
        )

    def _finish(self) -> dict[str, Any]:
        cfg = self.cfg
        assert self.manifest is not None
        self.checkpoint()
        n_final = cfg.run.final_eval_episodes
        dev = str(self.device)
        final_s = evaluate(
            self.model, self.variant.name, n_final, seed=cfg.run.seed + 1, device=dev
        )
        final_g = evaluate(
            self.model, self.variant.name, n_final, greedy=True, seed=cfg.run.seed + 2, device=dev
        )
        final = {
            "episodes": cfg.run.final_eval_episodes,
            "teacher": "off",
            "stochastic": final_s.__dict__,
            "greedy": final_g.__dict__,
        }
        (self.run_dir / "eval_final.json").write_text(
            json.dumps(final, indent=2), encoding="utf-8", newline="\n"
        )
        if self.teacher is not None:
            (self.run_dir / "llm_accounting.json").write_text(
                json.dumps(self.teacher.stats(), indent=2, sort_keys=True),
                encoding="utf-8",
                newline="\n",
            )
        save_policy(
            self.run_dir / "policy.pt",
            {k: v.cpu() for k, v in self.model.state_dict().items()},
            {
                "obs_shape": list(self.envs.obs_shape),
                "n_actions": self.envs.action_count,
                "channels": list(cfg.model.channels),
                "hidden": cfg.model.hidden,
                "pool": cfg.model.pool,
                "env": self.variant.name,
                "run_id": self.run_id,
            },
        )
        wall = self.wall_offset + (time.perf_counter() - self._t0)
        self.manifest.update(
            status="completed",
            env_steps=self.env_steps,
            updates=self.update,
            wall_clock_s=wall,
            final_success=final_s.success,
            final_success_greedy=final_g.success,
            peak_rss_mb=max((r["rss_mb"] for r in self.rows), default=0.0),
        )
        self.envs.close()
        return final

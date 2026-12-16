"""Experiment configuration: YAML files validated by pydantic models.

A config file may list other files under ``extends`` (paths relative to itself); they are
deep-merged in order and the file's own keys win. ``--set a.b=value`` overrides are applied
last. Unknown keys are rejected everywhere.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(_Strict):
    seed: int = 1
    total_steps: int = Field(1_000_000, gt=0)
    eval_every: int = Field(10, gt=0, description="updates between teacher-off evaluations")
    eval_episodes: int = Field(32, gt=0)
    final_eval_episodes: int = Field(256, gt=0)
    checkpoint_every: int = Field(25, gt=0)
    torch_threads: int = Field(1, gt=0)
    device: Literal["auto", "cpu", "cuda"] = Field(
        "auto", description="network device; auto = cuda when available. Sampling is always on CPU."
    )


class EnvConfig(_Strict):
    name: str = "simple"
    num_envs: int = Field(16, gt=0)


class PPOConfig(_Strict):
    rollout: int = Field(128, gt=0)
    gamma: float = Field(0.99, ge=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip: float = Field(0.2, gt=0)
    epochs: int = Field(4, gt=0)
    minibatches: int = Field(4, gt=0)
    lr: float = Field(2.5e-4, gt=0)
    adam_eps: float = 1e-5
    ent_coef: float = Field(0.01, ge=0)
    vf_coef: float = Field(0.5, ge=0)
    max_grad_norm: float = Field(0.5, gt=0)
    norm_adv: bool = True
    clip_vloss: bool = True


class ModelConfig(_Strict):
    channels: tuple[int, int, int] = (16, 32, 64)
    hidden: int = 128
    pool: bool = True


class RNDConfig(_Strict):
    feature_dim: int = 64
    lr: float = 1e-4
    update_proportion: float = Field(0.25, gt=0, le=1)


class BonusConfig(_Strict):
    kind: Literal["none", "count", "rnd"] = "none"
    beta: float = Field(0.01, ge=0)
    rnd: RNDConfig = RNDConfig()


class DistillConfig(_Strict):
    schedule: Literal["linear", "exponential", "constant", "adaptive"] = "linear"
    coef0: float = Field(1.0, ge=0)
    anneal_frac: float = Field(
        0.5, gt=0, le=1, description="fraction of all updates after which the teacher is off"
    )
    floor: float = Field(
        0.01, gt=0, description="exponential: value reached at the end of the horizon"
    )


class PlannerConfig(_Strict):
    n_samples: int = Field(4, gt=0)
    temperature: float = Field(0.7, ge=0)
    max_tokens: int = Field(256, gt=0)
    colors: Literal["auto", "always", "never"] = "auto"


class TeacherConfig(_Strict):
    kind: Literal["none", "oracle", "llm"] = "none"
    eps: float = Field(0.01, ge=0, lt=1)
    planner: PlannerConfig = PlannerConfig()
    distill: DistillConfig = DistillConfig()


class ReflexionConfig(_Strict):
    enabled: bool = False
    capacity: int = Field(4, gt=0)
    similarity: float = Field(0.6, gt=0, le=1)
    reflect_every: int = Field(5, gt=0)
    max_reflections: int = Field(60, ge=0)
    max_lesson_words: int = Field(30, gt=0)
    temperature: float = Field(0.3, ge=0)


class CacheConfig(_Strict):
    mode: Literal["readwrite", "off", "replay"] = Field(
        "readwrite",
        description="readwrite: SQLite cache in front of the live model; off: live model only; "
        "replay: answers only from the replay table, no live model, a missing answer is an error",
    )
    path: str | None = Field(
        None,
        description="SQLite response cache. Unset, the run uses $RL_LAB_CACHE, else "
        "llm_cache.sqlite, chosen when the cache is opened, so a run's config.yaml records no "
        "machine path (runs before 1.0.1 recorded the resolved, absolute path here)",
    )
    replay: str = Field(
        "results/llm/replay.jsonl.gz",
        description="replay table read in replay mode (see rl-lab replay export)",
    )

    def resolved_path(self) -> str:
        """The cache file this configuration opens: ``path``, else $RL_LAB_CACHE, else
        ``llm_cache.sqlite`` in the working directory."""
        return self.path or os.environ.get("RL_LAB_CACHE") or "llm_cache.sqlite"


class LLMConfig(_Strict):
    backend: Literal["ollama", "openai", "anthropic", "scripted"] = "ollama"
    model: str = "qwen2.5:7b-instruct"
    base_url: str | None = None
    timeout_s: float = Field(60.0, gt=0)
    max_retries: int = Field(4, ge=0)
    max_reasks: int = Field(2, ge=0)
    rate_limit_per_s: float = Field(20.0, gt=0)
    seed: int = Field(0, description="base sampling seed; sample k of a prompt uses seed + 1000k")
    effort: Literal["low", "medium", "high"] = Field("low", description="anthropic backend only")
    api_key_env: str = Field("OPENAI_API_KEY", description="openai backend: env var with the key")
    price_in_per_mtok: float = Field(0.0, ge=0, description="USD per 1M prompt tokens (0 = local)")
    price_out_per_mtok: float = Field(0.0, ge=0, description="USD per 1M completion tokens")
    cache: CacheConfig = CacheConfig()


class ExperimentConfig(_Strict):
    run: RunConfig = RunConfig()
    env: EnvConfig = EnvConfig()
    ppo: PPOConfig = PPOConfig()
    model: ModelConfig = ModelConfig()
    bonus: BonusConfig = BonusConfig()
    teacher: TeacherConfig = TeacherConfig()
    reflexion: ReflexionConfig = ReflexionConfig()
    llm: LLMConfig = LLMConfig()

    @model_validator(mode="after")
    def _check(self) -> ExperimentConfig:
        if self.reflexion.enabled and self.teacher.kind != "llm":
            raise ValueError("reflexion.enabled requires teacher.kind == 'llm'")
        batch = self.env.num_envs * self.ppo.rollout
        if batch % self.ppo.minibatches:
            raise ValueError("num_envs * rollout must be divisible by ppo.minibatches")
        return self

    @property
    def uses_llm(self) -> bool:
        return self.teacher.kind == "llm"

    @property
    def needs_llm_server(self) -> bool:
        """True when the run asks a live model (a replayed run reads its answers from a file)."""
        return self.uses_llm and self.llm.cache.mode != "replay"

    @property
    def steps_per_update(self) -> int:
        return self.env.num_envs * self.ppo.rollout

    @property
    def total_updates(self) -> int:
        return -(-self.run.total_steps // self.steps_per_update)


# Fields that do not change the experiment definition and are excluded from the config hash.
# (The device actually used is recorded in each run's manifest.)
_NON_SEMANTIC = (
    ("llm", "cache", "path"),
    ("llm", "cache", "replay"),
    ("llm", "price_in_per_mtok"),
    ("llm", "price_out_per_mtok"),
    ("llm", "api_key_env"),
    ("run", "device"),
    ("run", "torch_threads"),
)


def config_hash(cfg: ExperimentConfig) -> str:
    """sha256 over the canonical JSON of every result-affecting field."""
    data = cfg.model_dump(mode="json")
    for path in _NON_SEMANTIC:
        node: Any = data
        for part in path[:-1]:
            node = node[part]
        node.pop(path[-1], None)
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_yaml_tree(path: str | Path) -> dict[str, Any]:
    """Load a YAML config and resolve its ``extends`` chain."""
    p = Path(path)
    data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{p}: top level must be a mapping")
    parents = data.pop("extends", [])
    if isinstance(parents, str):
        parents = [parents]
    merged: dict[str, Any] = {}
    for parent in parents:
        merged = deep_merge(merged, load_yaml_tree(p.parent / parent))
    return deep_merge(merged, data)


def parse_value(text: str) -> Any:
    """Parse an override value with YAML rules (``1e-4``, ``true``, ``[1, 2]``)."""
    return yaml.safe_load(text)


def apply_overrides(data: dict[str, Any], overrides: Mapping[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(data)
    for dotted, value in overrides.items():
        node = out
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set {dotted}: {part} is not a mapping")
        node[parts[-1]] = value
    return out


def load_config(
    path: str | Path | None = None, overrides: Mapping[str, Any] | None = None
) -> ExperimentConfig:
    data = load_yaml_tree(path) if path else {}
    if overrides:
        data = apply_overrides(data, overrides)
    return ExperimentConfig.model_validate(data)


def stored_config_hash(run_dir: str | Path) -> str | None:
    """Hash of a run directory's ``config.yaml`` under the *current* schema (None if absent).

    New config fields get their defaults when an older run's file is loaded, so adding a
    field never changes the hash of an existing run; changing a value does.
    """
    path = Path(run_dir) / "config.yaml"
    if not path.exists():
        return None
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return config_hash(ExperimentConfig.model_validate(data))


def dump_config(cfg: ExperimentConfig) -> str:
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False)

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from rl_lab.config import ExperimentConfig, config_hash, dump_config, load_config
from tests.conftest import CONFIGS, REPO

RESULTS_RUNS = REPO / "results" / "runs"

METHODS = sorted(p.stem for p in (CONFIGS / "methods").glob("*.yaml"))


@pytest.mark.parametrize("method", METHODS)
def test_every_method_config_validates(method: str) -> None:
    cfg = load_config(CONFIGS / "methods" / f"{method}.yaml")
    assert cfg.steps_per_update == 2048


def test_extends_and_overrides(tmp_path: Path) -> None:
    child = tmp_path / "child.yaml"
    child.write_text(
        f"extends: {(CONFIGS / 'methods' / 'ppo.yaml').as_posix()}\nppo:\n  lr: 0.001\n"
    )
    cfg = load_config(child, {"env.name": "lava", "run.seed": 9})
    assert cfg.ppo.lr == 0.001 and cfg.ppo.epochs == 4
    assert cfg.env.name == "lava" and cfg.run.seed == 9


def test_unknown_keys_rejected() -> None:
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "methods" / "ppo.yaml", {"ppo.learning_rate": 1.0})


def test_reflexion_requires_llm_teacher() -> None:
    with pytest.raises(ValidationError):
        load_config(CONFIGS / "methods" / "ppo.yaml", {"reflexion.enabled": True})


def test_hash_ignores_cache_path_but_not_semantics() -> None:
    base = load_config(CONFIGS / "methods" / "teacher_llm.yaml")
    moved = load_config(
        CONFIGS / "methods" / "teacher_llm.yaml", {"llm.cache.path": "elsewhere.db"}
    )
    changed = load_config(
        CONFIGS / "methods" / "teacher_llm.yaml", {"llm.model": "qwen2.5:3b-instruct"}
    )
    assert config_hash(base) == config_hash(moved)
    assert config_hash(base) != config_hash(changed)


def test_new_runs_record_no_machine_cache_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The resolved config.yaml leaves the cache path unset; the cache opens $RL_LAB_CACHE."""
    machine = tmp_path / "somewhere" / "llm_cache.sqlite"
    monkeypatch.setenv("RL_LAB_CACHE", str(machine))
    cfg = load_config(CONFIGS / "methods" / "teacher_llm.yaml")
    dumped = yaml.safe_load(dump_config(cfg))
    assert dumped["llm"]["cache"]["path"] is None
    assert str(tmp_path) not in dump_config(cfg)
    assert cfg.llm.cache.resolved_path() == str(machine)
    monkeypatch.delenv("RL_LAB_CACHE")
    assert cfg.llm.cache.resolved_path() == "llm_cache.sqlite"
    named = load_config(CONFIGS / "methods" / "teacher_llm.yaml", {"llm.cache.path": "my.db"})
    assert named.llm.cache.resolved_path() == "my.db"


def test_committed_configs_with_an_absolute_cache_path_still_load_and_hash_the_same() -> None:
    """Runs before 1.0.1 recorded the training machine's cache path; they stay valid."""
    run = RESULTS_RUNS / "main" / "teacher_llm" / "colored" / "s1"
    data = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))
    assert data["llm"]["cache"]["path"]  # the old, resolved form
    old = ExperimentConfig.model_validate(data)
    data["llm"]["cache"]["path"] = None
    assert config_hash(old) == config_hash(ExperimentConfig.model_validate(data))
    assert config_hash(old) == json.loads((run / "manifest.json").read_text())["config_hash"]

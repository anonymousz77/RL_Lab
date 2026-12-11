from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rl_lab.config import config_hash, load_config
from tests.conftest import CONFIGS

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

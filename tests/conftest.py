from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

torch.set_num_threads(1)


@pytest.fixture(autouse=True)
def _isolated_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RL_LAB_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("RL_LAB_CACHE", str(tmp_path / "llm_cache.sqlite"))


REPO = Path(__file__).resolve().parents[1]
CONFIGS = REPO / "configs"
os.environ.setdefault("PYTHONHASHSEED", "0")

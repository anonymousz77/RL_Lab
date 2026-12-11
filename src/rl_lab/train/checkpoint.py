"""Atomic checkpoint save/load (full training state, for exact resume)."""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any

import torch


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    buf = io.BytesIO()
    torch.save(state, buf)
    atomic_write_bytes(path, buf.getvalue())


def load_checkpoint(path: Path) -> dict[str, Any]:
    """Load a full training checkpoint.

    The checkpoint pickles environment and plug-in state, so it must only be loaded from
    this run's own directory (never from an untrusted source). Model weights meant for
    sharing are saved separately by :func:`save_policy` and load with ``weights_only=True``.
    """
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    return state


def save_policy(path: Path, model_state: dict[str, Any], meta: dict[str, Any]) -> None:
    buf = io.BytesIO()
    torch.save({"model": model_state, "meta": meta}, buf)
    atomic_write_bytes(path, buf.getvalue())


def load_policy(path: Path) -> dict[str, Any]:
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
    return state

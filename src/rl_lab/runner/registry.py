"""Run manifests, hardware/version probes and the results registry."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import psutil

from rl_lab import __version__

MANIFEST = "manifest.json"
RUN_FILES = (
    "manifest.json",
    "config.yaml",
    "metrics.parquet",
    "eval_final.json",
    "llm_accounting.json",
)


def runs_root() -> Path:
    return Path(os.environ.get("RL_LAB_RUNS", "runs"))


def _run(cmd: list[str], cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=10, check=True
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return out


@lru_cache(maxsize=1)
def git_info(cwd: str | None = None) -> dict[str, Any]:
    """Commit SHA and whether tracked files differ from it."""
    path = Path(cwd) if cwd else Path(__file__).resolve().parent
    sha = _run(["git", "rev-parse", "HEAD"], path)
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"], path)
    return {"sha": sha, "dirty": bool(status) if status is not None else None}


@lru_cache(maxsize=1)
def hardware_info() -> dict[str, Any]:
    import gymnasium
    import minigrid
    import numpy
    import torch

    gpu = None
    if shutil.which("nvidia-smi"):
        gpu = _run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
    cpu = platform.processor()
    if platform.system() == "Windows":
        name = _run(
            ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]
        )
        cpu = name or cpu
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {
        "cpu": cpu,
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
        "gpu": gpu,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": numpy.__version__,
        "gymnasium": gymnasium.__version__,
        "minigrid": minigrid.__version__,
        "rl_lab": __version__,
    }


@dataclass
class Manifest:
    path: Path
    data: dict[str, Any]

    @classmethod
    def create(cls, run_dir: Path, **fields: Any) -> Manifest:
        data = {
            "run_id": fields.pop("run_id"),
            "status": "running",
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "git": git_info(),
            "hardware": hardware_info(),
            **fields,
        }
        m = cls(run_dir / MANIFEST, data)
        m.save()
        return m

    @classmethod
    def load(cls, run_dir: Path) -> Manifest | None:
        p = run_dir / MANIFEST
        if not p.exists():
            return None
        return cls(p, json.loads(p.read_text(encoding="utf-8")))

    def update(self, **fields: Any) -> None:
        self.data.update(fields)
        self.data["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.data, indent=2, sort_keys=True), encoding="utf-8", newline="\n"
        )
        os.replace(tmp, self.path)

"""Memory-aware admission for the sweep scheduler.

A training run on CUDA holds roughly 1.6 GB of resident memory and commits about
2.3 GB; a local LLM server holding a 7B model commits several more. On a shared
workstation a fixed worker count is either wasteful or dangerous, so the scheduler
admits a new run only while the machine keeps a configured floor of available RAM
and (on Windows, where commit charge is a hard limit) of commit headroom.

Runs that started recently have not reached their steady footprint yet, so their
full estimate stays reserved for ``warmup_s`` seconds after launch. LLM models that
pending or running runs will need but that are not loaded yet are reserved too, so
a model being loaded later cannot push the machine past the floor. A model that is
loaded keeps growing until its first requests have allocated their GPU buffers; the
gap between its expected footprint and the measured commit of the server processes
stays reserved until it closes.
"""

from __future__ import annotations

import ctypes
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import psutil

GB = 1024**3


@dataclass(frozen=True)
class MemorySnapshot:
    available_gb: float
    """Physical memory available without paging (free + standby)."""
    commit_headroom_gb: float | None
    """Commit limit minus commit charge; ``None`` where the OS overcommits (Linux, macOS)."""


if sys.platform == "win32":

    class _MemoryStatusEx(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong),
            ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    def _commit_headroom() -> float | None:
        """Commit limit minus commit charge (GlobalMemoryStatusEx.ullAvailPageFile)."""
        status = _MemoryStatusEx()
        status.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return None
        return float(status.ullAvailPageFile) / GB

else:

    def _commit_headroom() -> float | None:
        """Linux and macOS overcommit: there is no hard commit limit to respect."""
        return None


def snapshot() -> MemorySnapshot:
    return MemorySnapshot(
        available_gb=psutil.virtual_memory().available / GB,
        commit_headroom_gb=_commit_headroom(),
    )


@dataclass(frozen=True)
class Reservation:
    ram_gb: float = 0.0
    commit_gb: float = 0.0

    def __add__(self, other: Reservation) -> Reservation:
        return Reservation(self.ram_gb + other.ram_gb, self.commit_gb + other.commit_gb)

    def scaled(self, k: float) -> Reservation:
        return Reservation(self.ram_gb * k, self.commit_gb * k)


@dataclass(frozen=True)
class MemoryBudget:
    """Floors the machine must keep, and the footprint assumed for one run."""

    min_available_gb: float = 2.5
    min_commit_headroom_gb: float = 4.0
    run: Reservation = Reservation(ram_gb=1.7, commit_gb=2.4)
    warmup_s: float = 120.0

    def admits(
        self, snap: MemorySnapshot, starting: int = 0, extra: Reservation | None = None
    ) -> bool:
        """True if one more run fits after reserving ``starting`` warming-up runs and ``extra``."""
        need = self.run.scaled(1 + starting) + (extra or Reservation())
        if snap.available_gb - need.ram_gb < self.min_available_gb:
            return False
        if snap.commit_headroom_gb is None:
            return True
        return snap.commit_headroom_gb - need.commit_gb >= self.min_commit_headroom_gb

    def describe(self, snap: MemorySnapshot) -> str:
        commit = (
            f", commit headroom {snap.commit_headroom_gb:.1f} GB"
            if snap.commit_headroom_gb is not None
            else ""
        )
        return f"available {snap.available_gb:.1f} GB{commit}"


@dataclass(frozen=True)
class ModelRef:
    base_url: str
    model: str


# Process names of local inference servers whose commit counts against loaded models.
SERVER_PROCESSES = ("llama-server", "ollama_llama_server")


def server_commit_gb() -> float:
    """Private commit of the local inference server processes, in GB (0 where not measurable)."""
    total = 0
    for proc in psutil.process_iter(["name"]):
        name = (proc.info.get("name") or "").lower()
        if not name.startswith(SERVER_PROCESSES):
            continue
        try:
            mem = proc.memory_info()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        # Windows reports private (committed) bytes; elsewhere commit is not a hard limit.
        total += int(getattr(mem, "private", 0))
    return total / GB


def llm_reservation(
    needed: Iterable[ModelRef],
    loaded: Callable[[str], Mapping[str, int]],
    sizes: Callable[[str], Mapping[str, int]],
    commit_factor: float = 1.85,
    ram_factor: float = 0.2,
    server_commit: Callable[[], float] | None = None,
) -> Reservation:
    """Memory to keep free for the models that pending or running runs need.

    ``loaded(base_url)`` maps loaded model names to their size in bytes, ``sizes(base_url)``
    maps installed models to their file size. A fully GPU-offloaded model commits about
    ``commit_factor`` times its file size in host memory but keeps only a fraction resident:
    on Windows the GPU allocations are charged to the commit limit as well. Measured for
    qwen2.5:7b-instruct Q4_K_M (4.68 GB file) under Ollama 0.32 with full offload: the
    server's private commit settles at 8.5 GB, a factor of 1.82.

    Models not loaded yet reserve their whole estimate. If ``server_commit`` is given, loaded
    models reserve the part of their estimate the servers have not committed yet, so a server
    that is still allocating cannot push the machine past the floor.
    """
    total = Reservation()
    expected_loaded_gb = 0.0
    by_server: dict[str, set[str]] = {}
    for ref in needed:
        by_server.setdefault(ref.base_url, set()).add(ref.model)
    for base_url, models in by_server.items():
        resident = loaded(base_url)
        installed = sizes(base_url)
        for model in models:
            size_gb = installed.get(model, 0) / GB
            if model in resident:
                expected_loaded_gb += size_gb * commit_factor
                continue
            total = total + Reservation(size_gb * ram_factor, size_gb * commit_factor)
    if server_commit is not None and expected_loaded_gb > 0:
        total = total + Reservation(0.0, max(0.0, expected_loaded_gb - server_commit()))
    return total


def idle_models(
    needed: Iterable[ModelRef], servers: Iterable[str], loaded: Callable[[str], Mapping[str, int]]
) -> list[ModelRef]:
    """Loaded models on ``servers`` that no pending or running run needs any more."""
    need = set(needed)
    out: list[ModelRef] = []
    for base_url in servers:
        for model in loaded(base_url):
            ref = ModelRef(base_url, model)
            if ref not in need:
                out.append(ref)
    return out

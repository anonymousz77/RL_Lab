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
import functools
import socket
import sys
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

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


def _is_server_process(name: str, cmdline: list[str]) -> bool:
    """llama.cpp servers (Ollama's runner for most models) or Ollama's own engine runner."""
    name = name.lower()
    if name.startswith(("llama-server", "ollama_llama_server")):
        return True
    return name.startswith("ollama") and "runner" in cmdline


def _private_bytes(proc: psutil.Process) -> int:
    return int(getattr(proc.memory_info(), "private", 0))


def _listening_pid(port: int) -> int | None:
    """The process listening on a local TCP port, if the OS lets us see it."""
    try:
        for conn in psutil.net_connections(kind="tcp"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr and conn.laddr.port == port:
                return conn.pid
    except (psutil.AccessDenied, OSError):
        return None
    return None


def _processes_behind(ports: Iterable[int]) -> list[psutil.Process] | None:
    """Each port's listener and everything it spawned, or None unless every port resolves."""
    ports = list(ports)
    if not ports:
        return None
    procs: list[psutil.Process] = []
    for port in ports:
        pid = _listening_pid(port)
        if pid is None:
            return None
        try:
            root = psutil.Process(pid)
            procs += [root, *root.children(recursive=True)]
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return None
    return procs


if sys.platform == "win32":

    def server_commit_gb(ports: Iterable[int] = ()) -> float | None:
        """Private commit, in GB, of the inference processes behind the given local ports.

        Each port's listener (``ollama serve``, or a standalone ``llama-server``) and the
        processes it spawned are measured, so an unrelated inference server on the machine
        cannot mask the growth of a model the sweep depends on. If any port's listener
        cannot be seen, every inference server process on the machine is measured instead.
        """
        procs = _processes_behind(ports)
        if procs is None:
            procs = list(psutil.process_iter())
        total = 0
        seen: set[int] = set()
        for proc in procs:
            try:
                if proc.pid in seen or not _is_server_process(proc.name(), proc.cmdline()):
                    continue
                seen.add(proc.pid)
                total += _private_bytes(proc)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return total / GB

else:

    def server_commit_gb(ports: Iterable[int] = ()) -> float | None:
        """Only Windows enforces a commit limit; elsewhere there is nothing to measure."""
        return None


@functools.cache
def _own_addresses() -> frozenset[str]:
    names = {"localhost", "127.0.0.1", "::1", "0.0.0.0", "::"}
    for name in (socket.gethostname(), socket.getfqdn()):
        names.add(name.lower())
    try:
        for addrs in psutil.net_if_addrs().values():
            for a in addrs:
                if a.family in (socket.AF_INET, socket.AF_INET6):
                    names.add(a.address.split("%")[0].lower())
    except OSError:
        pass
    return frozenset(names)


def is_local(base_url: str) -> bool:
    """Whether a server runs on this machine, so its models take this machine's memory."""
    if _port(base_url) is None:
        return False
    host = (urlsplit(base_url).hostname or "").lower()
    return host.endswith(".localhost") or host in _own_addresses()


def _port(base_url: str) -> int | None:
    parts = urlsplit(base_url)
    try:
        return parts.port or (443 if parts.scheme == "https" else 80)
    except ValueError:  # malformed or out-of-range port
        return None


def server_key(base_url: str) -> str:
    """One key per server, however its address is spelled (localhost, 127.0.0.1, hostname)."""
    port = _port(base_url)
    if port is None:
        return base_url  # unparseable: its own server, never local
    host = "local" if is_local(base_url) else (urlsplit(base_url).hostname or "").lower()
    return f"{host}:{port}"


def local_ports(servers: Iterable[str]) -> list[int]:
    """Ports of the local servers among ``servers``."""
    return sorted({p for u in servers if is_local(u) and (p := _port(u)) is not None})


def llm_reservation(
    needed: Iterable[ModelRef],
    loaded: Callable[[str], Mapping[str, int]],
    sizes: Callable[[str], Mapping[str, int]],
    commit_factor: float = 1.85,
    ram_factor: float = 0.2,
    server_commit: Callable[[], float | None] | None = None,
    servers: Iterable[str] = (),
) -> Reservation:
    """Memory to keep free for the models that pending or running runs need.

    ``loaded(base_url)`` maps loaded model names to their size in bytes, ``sizes(base_url)``
    maps installed models to their file size. A fully GPU-offloaded model commits about
    ``commit_factor`` times its file size in host memory but keeps only a fraction resident:
    on Windows the GPU allocations are charged to the commit limit as well. Measured for
    qwen2.5:7b-instruct Q4_K_M (4.68 GB file) under Ollama 0.32 with full offload: the
    server's private commit settles at 8.5 GB, a factor of 1.82.

    Only servers on this machine count. Needed models that are not loaded yet reserve their
    whole estimate. If ``server_commit`` returns a measurement, the part of the loaded models'
    expected footprint that the server processes have not committed yet is reserved as well,
    so a server that is still allocating cannot push the machine past the floor. Every
    model loaded on the local servers (the needed ones' servers plus ``servers``) is
    expected, needed or not, because the measurement covers all of those servers' processes;
    ``server_commit`` should measure exactly those servers (see ``server_commit_gb``).
    """
    total = Reservation()
    # Keyed by server, not by spelling: one server reached as localhost and as 127.0.0.1
    # must count its models once. ``urls`` keeps one address per server for the queries.
    urls: dict[str, str] = {}
    by_server: dict[str, set[str]] = {}
    for url in servers:
        urls.setdefault(server_key(url), url)
        by_server.setdefault(server_key(url), set())
    for ref in needed:
        key = server_key(ref.base_url)
        urls.setdefault(key, ref.base_url)
        by_server.setdefault(key, set()).add(ref.model)
    expected_loaded_gb = 0.0
    for key, models in by_server.items():
        base_url = urls[key]
        if not is_local(base_url):
            continue
        resident = loaded(base_url)
        installed = sizes(base_url)
        for model in resident:
            expected_loaded_gb += installed.get(model, 0) / GB * commit_factor
        for model in models - set(resident):
            size_gb = installed.get(model, 0) / GB
            total = total + Reservation(size_gb * ram_factor, size_gb * commit_factor)
    measured = server_commit() if server_commit is not None else None
    if measured is not None and expected_loaded_gb > 0:
        total = total + Reservation(0.0, max(0.0, expected_loaded_gb - measured))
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

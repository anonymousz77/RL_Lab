"""Memory-aware admission for the sweep scheduler."""

from __future__ import annotations

import os
import socket
import sys

from rl_lab.runner.memory import (
    GB,
    MemoryBudget,
    MemorySnapshot,
    ModelRef,
    Reservation,
    _is_server_process,
    _processes_behind,
    idle_models,
    is_local,
    llm_reservation,
    local_ports,
    server_commit_gb,
    server_key,
    snapshot,
)

BUDGET = MemoryBudget(
    min_available_gb=2.5, min_commit_headroom_gb=4.0, run=Reservation(ram_gb=1.7, commit_gb=2.4)
)


def test_admits_only_while_both_floors_hold() -> None:
    assert BUDGET.admits(MemorySnapshot(available_gb=4.2, commit_headroom_gb=6.4))
    assert not BUDGET.admits(MemorySnapshot(available_gb=4.1, commit_headroom_gb=20.0))
    assert not BUDGET.admits(MemorySnapshot(available_gb=20.0, commit_headroom_gb=6.3))


def test_commit_floor_ignored_where_os_overcommits() -> None:
    assert BUDGET.admits(MemorySnapshot(available_gb=4.2, commit_headroom_gb=None))


def test_warming_runs_and_extra_reservations_are_held_back() -> None:
    snap = MemorySnapshot(available_gb=6.0, commit_headroom_gb=10.0)
    assert BUDGET.admits(snap, starting=1)  # 2.5 + 2 * 1.7 = 5.9 <= 6.0
    assert not BUDGET.admits(snap, starting=2)
    assert not BUDGET.admits(snap, extra=Reservation(ram_gb=0.0, commit_gb=4.0))


def test_snapshot_reports_positive_memory() -> None:
    snap = snapshot()
    assert snap.available_gb > 0
    assert snap.commit_headroom_gb is None or snap.commit_headroom_gb > 0


LOCAL = "http://127.0.0.1:11434"


def test_llm_reservation_counts_only_models_not_yet_loaded() -> None:
    loaded = {LOCAL: {"big": 5 * GB}}
    sizes = {LOCAL: {"big": 4 * GB, "small": 2 * GB}}
    need = [ModelRef(LOCAL, "big"), ModelRef(LOCAL, "small"), ModelRef(LOCAL, "small")]
    res = llm_reservation(need, loaded.__getitem__, sizes.__getitem__, commit_factor=1.25)
    assert abs(res.commit_gb - 2.5) < 1e-9  # only "small", once
    assert res.ram_gb > 0
    none = llm_reservation([], loaded.__getitem__, sizes.__getitem__)
    assert none == Reservation()


def test_llm_reservation_holds_back_growth_of_loaded_models() -> None:
    # A server commits more than the model file once its first requests allocate GPU buffers.
    # Until the measured server commit reaches the expected footprint, the gap stays reserved.
    loaded = {LOCAL: {"big": 5 * GB}}
    sizes = {LOCAL: {"big": 4 * GB}}
    need = [ModelRef(LOCAL, "big")]

    def reserve(measured_gb: float | None) -> Reservation:
        return llm_reservation(
            need,
            loaded.__getitem__,
            sizes.__getitem__,
            commit_factor=1.85,
            server_commit=lambda: measured_gb,
        )

    assert abs(reserve(5.0).commit_gb - 2.4) < 1e-9
    assert reserve(9.0) == Reservation()
    # Unmeasurable (no commit limit on this OS) or not measured: the loaded model is settled.
    assert reserve(None) == Reservation()
    assert llm_reservation(need, loaded.__getitem__, sizes.__getitem__) == Reservation()


def test_idle_loaded_models_are_expected_so_their_commit_cannot_hide_growth() -> None:
    # "old" is loaded and settled at 1.85 x 2 GB; "big" just loaded and has committed 1 GB.
    loaded = {LOCAL: {"big": 5 * GB, "old": 2 * GB}}
    sizes = {LOCAL: {"big": 4 * GB, "old": 2 * GB}}
    res = llm_reservation(
        [ModelRef(LOCAL, "big")],
        loaded.__getitem__,
        sizes.__getitem__,
        commit_factor=1.85,
        server_commit=lambda: 3.7 + 1.0,
    )
    assert abs(res.commit_gb - (7.4 - 1.0)) < 1e-9


def test_models_on_other_machines_take_no_local_memory() -> None:
    remote = "http://gpu-box:11434"
    loaded = {remote: {"big": 5 * GB}}
    sizes = {remote: {"big": 4 * GB, "small": 2 * GB}}
    need = [ModelRef(remote, "big"), ModelRef(remote, "small")]
    res = llm_reservation(need, loaded.__getitem__, sizes.__getitem__, server_commit=lambda: 0.0)
    assert res == Reservation()
    assert is_local("http://localhost:11434") and is_local(LOCAL) and not is_local(remote)


def test_one_server_spelled_two_ways_counts_its_models_once() -> None:
    other = "http://localhost:11434"
    tables = {LOCAL: {"big": 5 * GB}, other: {"big": 5 * GB}}
    sizes = {LOCAL: {"big": 4 * GB}, other: {"big": 4 * GB}}
    res = llm_reservation(
        [ModelRef(LOCAL, "big"), ModelRef(other, "big")],
        tables.__getitem__,
        sizes.__getitem__,
        commit_factor=1.85,
        server_commit=lambda: 7.4,
        servers=[LOCAL, other],
    )
    assert res == Reservation()  # 7.4 GB expected once, 7.4 GB measured
    assert server_key(LOCAL) == server_key(other) == "local:11434"
    assert local_ports([LOCAL, other, "http://gpu-box:8080"]) == [11434]


def test_this_machines_own_name_is_local() -> None:
    assert is_local(f"http://{socket.gethostname()}:11434")


def test_a_malformed_server_address_is_never_local_and_never_raises() -> None:
    bad = "http://localhost:99999999"
    assert not is_local(bad)
    assert server_key(bad) == bad
    assert local_ports([bad, LOCAL]) == [11434]
    assert llm_reservation([ModelRef(bad, "m")], lambda _: {}, lambda _: {"m": GB}) == Reservation()


def test_processes_behind_a_port_include_the_listener_itself() -> None:
    # The test process listens on an ephemeral port; it must be among the measured processes.
    with socket.socket() as srv:
        srv.bind(("127.0.0.1", 0))
        srv.listen()
        port = srv.getsockname()[1]
        procs = _processes_behind([port])
    if procs is not None:  # None where the OS hides other processes' sockets
        assert os.getpid() in {p.pid for p in procs}
    assert _processes_behind([]) is None


def test_server_processes_are_llama_servers_and_ollama_runners() -> None:
    assert _is_server_process("llama-server.exe", [])
    assert _is_server_process("ollama_llama_server", [])
    assert _is_server_process("ollama.exe", ["ollama.exe", "runner", "--ollama-engine"])
    assert not _is_server_process("ollama.exe", ["ollama.exe", "serve"])
    assert not _is_server_process("python.exe", ["python", "runner"])


def test_server_commit_is_measured_only_where_commit_is_limited() -> None:
    for measured in (server_commit_gb(), server_commit_gb([11434]), server_commit_gb([1])):
        if sys.platform == "win32":
            assert measured is not None and measured >= 0.0
        else:
            assert measured is None


def test_idle_models_are_loaded_models_nobody_needs() -> None:
    server = "http://llm:11434"
    loaded = {server: {"a": 1, "b": 1}}
    idle = idle_models([ModelRef(server, "a")], [server], loaded.__getitem__)
    assert idle == [ModelRef(server, "b")]

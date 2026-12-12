"""Memory-aware admission for the sweep scheduler."""

from __future__ import annotations

from rl_lab.runner.memory import (
    GB,
    MemoryBudget,
    MemorySnapshot,
    ModelRef,
    Reservation,
    idle_models,
    llm_reservation,
    server_commit_gb,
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


def test_llm_reservation_counts_only_models_not_yet_loaded() -> None:
    server = "http://llm:11434"
    loaded = {server: {"big": 5 * GB}}
    sizes = {server: {"big": 4 * GB, "small": 2 * GB}}
    need = [ModelRef(server, "big"), ModelRef(server, "small"), ModelRef(server, "small")]
    res = llm_reservation(need, loaded.__getitem__, sizes.__getitem__, commit_factor=1.25)
    assert abs(res.commit_gb - 2.5) < 1e-9  # only "small", once
    assert res.ram_gb > 0
    none = llm_reservation([], loaded.__getitem__, sizes.__getitem__)
    assert none == Reservation()


def test_llm_reservation_holds_back_growth_of_loaded_models() -> None:
    # A server commits more than the model file once its first requests allocate GPU buffers.
    # Until the measured server commit reaches the expected footprint, the gap stays reserved.
    server = "http://llm:11434"
    loaded = {server: {"big": 5 * GB}}
    sizes = {server: {"big": 4 * GB}}
    need = [ModelRef(server, "big")]

    def reserve(measured_gb: float) -> Reservation:
        return llm_reservation(
            need,
            loaded.__getitem__,
            sizes.__getitem__,
            commit_factor=1.85,
            server_commit=lambda: measured_gb,
        )

    assert abs(reserve(5.0).commit_gb - 2.4) < 1e-9
    assert reserve(9.0) == Reservation()
    # Without a measurement the loaded model is taken as settled (previous behaviour).
    assert llm_reservation(need, loaded.__getitem__, sizes.__getitem__) == Reservation()


def test_server_commit_is_a_non_negative_measurement() -> None:
    assert server_commit_gb() >= 0.0


def test_idle_models_are_loaded_models_nobody_needs() -> None:
    server = "http://llm:11434"
    loaded = {server: {"a": 1, "b": 1}}
    idle = idle_models([ModelRef(server, "a")], [server], loaded.__getitem__)
    assert idle == [ModelRef(server, "b")]

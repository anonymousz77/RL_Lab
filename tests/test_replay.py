"""Replay table: export, deterministic format, replay mode, and the committed runs' answers."""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from rl_lab.cli import main, replay_overrides
from rl_lab.config import ExperimentConfig, LLMConfig, config_hash, load_config
from rl_lab.llm.backends import ollama
from rl_lab.llm.backends.base import ChatRequest
from rl_lab.llm.backends.scripted import ScriptedBackend
from rl_lab.llm.cache import request_key
from rl_lab.llm.gateway import Gateway, llm_provenance
from rl_lab.llm.replay import ReplayError, ReplayMissError, ReplayTable, write_table
from rl_lab.runner.sweep import load_sweep
from rl_lab.teacher.build import build_teacher
from rl_lab.teacher.replay import export_replay_table, summarise, verify_replay_table
from rl_lab.train.trainer import EventLog, Trainer
from tests.conftest import CONFIGS, REPO

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
TINY = {
    "env.name": "colored",
    "env.num_envs": 4,
    "ppo.rollout": 16,
    "ppo.minibatches": 2,
    "run.total_steps": 256,
    "run.eval_every": 2,
    "run.eval_episodes": 2,
    "run.final_eval_episodes": 2,
    "run.checkpoint_every": 2,
    "llm.backend": "scripted",
}
TIME_COLS = {"wall_s", "sps", "rss_mb", "teacher/seconds"}


def _row(key: str, text: str, **extra: Any) -> dict[str, Any]:
    return {
        "key": key,
        "purpose": "planner",
        "model": "m",
        "sample_idx": 0,
        "user": "u",
        "response": text,
        "prompt_tokens": 3,
        "completion_tokens": 2,
        **extra,
    }


def _key(cfg: LLMConfig, user: str, sample_idx: int = 0) -> str:
    req = ChatRequest(cfg.model, "sys", user, SCHEMA, 0.0, 16, cfg.seed + 1000 * sample_idx)
    return request_key(req.cache_payload(cfg.backend, sample_idx))


def _ask(gw: Gateway, user: str) -> Any:
    def validate(data: Any) -> int:
        if not isinstance(data.get("x"), int):
            raise ValueError("x must be an integer")
        return int(data["x"])

    return gw.request(
        purpose="planner",
        system="sys",
        user=user,
        schema=SCHEMA,
        validate=validate,
        fallback=-1,
        max_tokens=16,
    )


def test_table_bytes_do_not_depend_on_row_order(tmp_path: Path) -> None:
    rows = [_row("b" * 64, '{"x": 2}'), _row("a" * 64, '{"x": 1}', user="ü")]
    first = write_table(tmp_path / "one.jsonl.gz", rows)
    second = write_table(tmp_path / "two.jsonl.gz", list(reversed(rows)))
    assert (tmp_path / "one.jsonl.gz").read_bytes() == (tmp_path / "two.jsonl.gz").read_bytes()
    assert first.sha256 == second.sha256 and first.entries == 2
    lines = gzip.decompress((tmp_path / "one.jsonl.gz").read_bytes()).decode().splitlines()
    assert json.loads(lines[0]) == {"entries": 2, "format": "rl-lab-replay", "version": 1}
    assert [json.loads(line)["key"] for line in lines[1:]] == ["a" * 64, "b" * 64]
    table = ReplayTable.load(tmp_path / "one.jsonl.gz")
    hit = table.get("a" * 64)
    assert hit is not None and hit.text == '{"x": 1}' and hit.prompt_tokens == 3
    assert table.get("c" * 64) is None and len(table) == 2
    assert table.info.sha256 == first.sha256
    with pytest.raises(ReplayError, match="read-only"):
        table.put("k")


def test_malformed_tables_are_refused(tmp_path: Path) -> None:
    with pytest.raises(ReplayError, match="not found"):
        ReplayTable.load(tmp_path / "missing.jsonl.gz")
    with pytest.raises(ReplayError, match="gzip"):
        write_table(tmp_path / "plain.jsonl", [])
    bad = tmp_path / "bad.jsonl.gz"
    bad.write_bytes(gzip.compress(b'{"format": "other", "version": 1, "entries": 0}\n'))
    with pytest.raises(ReplayError, match="not a version-1"):
        ReplayTable.load(bad)
    short = tmp_path / "short.jsonl.gz"
    short.write_bytes(gzip.compress(b'{"format": "rl-lab-replay", "version": 1, "entries": 3}\n'))
    with pytest.raises(ReplayError, match="declares 3 entries but holds 0"):
        ReplayTable.load(short)
    twice = tmp_path / "twice.jsonl.gz"
    write_table(twice, [_row("a" * 64, "{}"), _row("a" * 64, "{}")])
    with pytest.raises(ReplayError, match="repeats a key"):
        ReplayTable.load(twice)


def test_replay_mode_serves_the_table_and_never_asks_a_model(tmp_path: Path) -> None:
    table = tmp_path / "t.jsonl.gz"
    cfg = LLMConfig(backend="ollama", base_url="http://127.0.0.1:9", cache={"mode": "replay"})
    write_table(table, [_row(_key(cfg, "known"), '{"x": 7}'), _row(_key(cfg, "bad"), '{"x": "?"}')])
    cfg = cfg.model_copy(update={"cache": cfg.cache.model_copy(update={"replay": str(table)})})
    gw = Gateway(cfg)  # port 9 is closed: any live call would fail, and none may be made
    result = _ask(gw, "known")
    assert (result.value, result.source) == (7, "replay")
    assert gw.acct.cache_hits == 1 and gw.acct.backend_calls == 0
    with pytest.raises(ReplayMissError, match="has no answer for this planner request") as miss:
        _ask(gw, "never seen")
    assert "'never seen'" in str(miss.value) and not miss.value.stored
    with pytest.raises(ReplayMissError, match="fails validation"):
        _ask(gw, "bad")
    assert gw.acct.backend_calls == 0


def test_replay_mode_is_offered_by_the_config_and_both_clis() -> None:
    assert replay_overrides(None) == {}
    assert replay_overrides("") == {"llm.cache.mode": "replay"}
    assert replay_overrides("t.jsonl.gz") == {
        "llm.cache.mode": "replay",
        "llm.cache.replay": "t.jsonl.gz",
    }
    cfg = load_config(CONFIGS / "methods" / "teacher_llm.yaml", replay_overrides(""))
    assert cfg.llm.cache.replay == "results/llm/replay.jsonl.gz"
    assert cfg.uses_llm and not cfg.needs_llm_server
    moved = load_config(CONFIGS / "methods" / "teacher_llm.yaml", replay_overrides("x.gz"))
    assert config_hash(moved) == config_hash(cfg)  # where the table lives is not a result


def test_sweep_replay_applies_to_llm_runs_only() -> None:
    sweep = CONFIGS / "sweeps" / "main.yaml"
    _, plain = load_sweep(sweep)
    _, replayed = load_sweep(sweep, replay_overrides(""))
    assert [s.run_id for s in plain] == [s.run_id for s in replayed]
    llm = 0
    for before, after in zip(plain, replayed, strict=True):
        cfg = ExperimentConfig.model_validate(after.config)
        if cfg.uses_llm:
            llm += 1
            assert cfg.llm.cache.mode == "replay" and not after.uses_llm  # no live model needed
            assert before.uses_llm and before.expected_hash != after.expected_hash
        else:
            assert before.config == after.config and before.expected_hash == after.expected_hash
    assert llm == 50


def _responder(request: ChatRequest, index: int) -> str:
    plans = (["explore"], ["go to <blue key>", "pick up <blue key>"], ["pick up <red key>"])
    return json.dumps({"reasoning": "scripted", "plan": plans[(index + len(request.user)) % 3]})


def test_a_recorded_run_exports_and_replays_bit_exact(tmp_path: Path) -> None:
    cache = tmp_path / "cache.sqlite"
    recorded = load_config(
        CONFIGS / "methods" / "teacher_llm.yaml", {**TINY, "llm.cache.path": str(cache)}
    )
    backend = ScriptedBackend(_responder)

    def scripted_teacher(cfg: ExperimentConfig, events: EventLog) -> Any:
        return build_teacher(cfg, events, backend=backend)

    first = tmp_path / "runs" / "rec"
    Trainer(recorded, first, "rec", log=lambda _: None, teacher_factory=scripted_teacher).train()
    assert backend.calls > 0
    table = tmp_path / "replay.jsonl.gz"
    report = export_replay_table(tmp_path / "runs", cache, table)
    assert [c.exact for c in report.checks] == [True] and report.table.entries == backend.calls

    replayed = load_config(
        CONFIGS / "methods" / "teacher_llm.yaml",
        {**TINY, **replay_overrides(str(table))},
    )
    second = tmp_path / "replayed"
    Trainer(replayed, second, "rep", log=lambda _: None).train()  # no backend exists at all

    def plans(run: Path) -> list[tuple[Any, ...]]:
        events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
        return [(e["step"], e["description"], e["plans"]) for e in events if e["kind"] == "plan"]

    assert plans(first) and plans(first) == plans(second)
    # Everything but timings and the LLM accounting (recorded: backend calls; replayed: hits).
    a, b = (pd.read_parquet(run / "metrics.parquet") for run in (first, second))
    keep = [c for c in a.columns if c not in TIME_COLS and not c.startswith("llm/")]
    assert "train/success" in keep and "planner/queries" in keep
    pd.testing.assert_frame_equal(a[keep], b[keep])
    assert json.loads((first / "eval_final.json").read_text()) == json.loads(
        (second / "eval_final.json").read_text()
    )
    rec = json.loads((first / "manifest.json").read_text())["llm_provenance"]
    rep = json.loads((second / "manifest.json").read_text())["llm_provenance"]
    assert rec == [{"mode": "readwrite", "backend": "scripted", "model": recorded.llm.model}]
    assert rep == [
        {
            "mode": "replay",
            "backend": "scripted",
            "model": recorded.llm.model,
            "table": table.as_posix(),
            "sha256": report.table.sha256,
            "entries": report.table.entries,
        }
    ]


def test_train_cli_stops_loudly_when_the_table_has_no_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty.jsonl.gz"
    write_table(empty, [])
    sets = [f"{k}={v}" for k, v in TINY.items() if k != "env.name"]
    rc = main(
        [
            "train",
            "--config",
            str(CONFIGS / "methods" / "teacher_llm.yaml"),
            "--env",
            "colored",
            "--run-dir",
            str(tmp_path / "run"),
            "--replay",
            str(empty),
            *[arg for s in sets for arg in ("--set", s)],
        ]
    )
    assert rc == 3
    err = capsys.readouterr().err
    assert "replay table has no answer for this planner request" in err
    assert "Situation: Agent sees" in err


def test_committed_runs_replay_exactly_from_the_committed_table() -> None:
    checks = verify_replay_table(
        REPO / "results" / "runs", REPO / "results" / "llm" / "replay.jsonl.gz"
    )
    summary = summarise(checks)
    on, off = summary["cache_on"], summary["cache_off"]
    assert on == {
        "runs": 95,
        "runs_exact": 95,
        "plans": 13851,
        "plans_matched": 13851,
        "reflections": 2209,
        "reflections_matched": 2209,
        "stopped": [],
    }
    # The cache-off ablation asked the live model for every plan and stored nothing. Its
    # answers equal the stored answers to the very same requests in only half the cases:
    # the evidence that the model does not answer the same way twice (README, Limitations).
    assert (off["runs"], off["plans"], off["plans_matched"], off["stopped"]) == (5, 90, 45, [])


class _Reply:
    def __init__(self, payload: Any) -> None:
        self.payload = payload

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self.payload


def test_ollama_server_version_and_model_digest_are_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tags = {
        "models": [
            {
                "name": "qwen2.5:7b-instruct",
                "model": "qwen2.5:7b-instruct",
                "digest": "845dbda0ea48",
                "details": {"quantization_level": "Q4_K_M"},
            }
        ]
    }

    def fake_get(url: str, timeout: float) -> _Reply:
        return _Reply({"version": "0.32.5"} if url.endswith("/api/version") else tags)

    monkeypatch.setattr(ollama.httpx, "get", fake_get)
    cfg = LLMConfig(backend="ollama", model="qwen2.5:7b-instruct")
    assert llm_provenance(cfg) == {
        "mode": "readwrite",
        "backend": "ollama",
        "model": "qwen2.5:7b-instruct",
        "server_version": "0.32.5",
        "model_digest": "845dbda0ea48",
        "quantization": "Q4_K_M",
    }
    missing = ollama.server_info("http://x", "llama3")
    assert missing["server_version"] == "0.32.5" and missing["model_digest"] is None
    assert "not installed" in str(missing["error"])

    def down(url: str, timeout: float) -> _Reply:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(ollama.httpx, "get", down)
    info = ollama.server_info("http://x", "qwen2.5:7b-instruct")
    assert info["server_version"] is None and "ConnectError" in str(info["error"])

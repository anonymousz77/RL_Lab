"""LLM gateway: cache, retries/backoff, Retry-After, rate limit, validation, accounting."""

from __future__ import annotations

import json
import multiprocessing as mp
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rl_lab.config import LLMConfig
from rl_lab.llm.backends.anthropic_api import AnthropicBackend, anthropic_schema
from rl_lab.llm.backends.base import BackendError, ChatRequest
from rl_lab.llm.backends.scripted import ScriptedBackend
from rl_lab.llm.cache import CachedResponse, ResponseCache, request_key
from rl_lab.llm.gateway import Gateway, TokenBucket

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


def validate(data: Any) -> int:
    if not isinstance(data, dict) or not isinstance(data.get("x"), int):
        raise ValueError("bad")
    return int(data["x"])


def make(
    tmp_path: Path, backend: ScriptedBackend, mode: str = "readwrite", **cfg: Any
) -> tuple[Gateway, list[float]]:
    sleeps: list[float] = []
    config = LLMConfig(
        backend="scripted", cache={"mode": mode, "path": str(tmp_path / "c.sqlite")}, **cfg
    )
    return Gateway(config, backend=backend, sleep=sleeps.append), sleeps


def ask(gw: Gateway, user: str = "u", sample_idx: int = 0) -> Any:
    return gw.request(
        purpose="t",
        system="s",
        user=user,
        schema=SCHEMA,
        validate=validate,
        fallback=-1,
        sample_idx=sample_idx,
    )


def test_cache_hit_returns_without_backend_call(tmp_path: Path) -> None:
    backend = ScriptedBackend(lambda r, i: json.dumps({"x": i}))
    gw, _ = make(tmp_path, backend)
    assert ask(gw).value == 0 and ask(gw).source == "cache"
    assert backend.calls == 1
    s = gw.acct.summary()
    assert s["llm/calls"] == 2 and s["llm/cache_hits"] == 1 and s["llm/cache_hit_rate"] == 0.5
    # Different sample index or prompt -> different key.
    assert ask(gw, sample_idx=1).source == "backend"
    assert ask(gw, user="other").source == "backend"
    gw.close()
    # Persistent across gateways (processes).
    gw2, _ = make(tmp_path, ScriptedBackend(lambda r, i: json.dumps({"x": 99})))
    assert ask(gw2).value == 0


def test_cache_off_always_calls_backend(tmp_path: Path) -> None:
    backend = ScriptedBackend(lambda r, i: json.dumps({"x": 1}))
    gw, _ = make(tmp_path, backend, mode="off")
    ask(gw)
    ask(gw)
    assert backend.calls == 2 and gw.acct.cache_hits == 0


def test_retries_with_backoff_and_retry_after(tmp_path: Path) -> None:
    failures = {0: BackendError("timeout", True), 1: BackendError("429", True, retry_after=7.0)}
    backend = ScriptedBackend(lambda r, i: json.dumps({"x": 5}), failures)
    gw, sleeps = make(tmp_path, backend, max_retries=4)
    assert ask(gw).value == 5
    assert gw.acct.retries == 2 and backend.calls == 3
    assert 0.5 <= sleeps[0] <= 0.625 and sleeps[1] == 7.0


def test_non_retryable_error_falls_back(tmp_path: Path) -> None:
    backend = ScriptedBackend(lambda r, i: "{}", {0: BackendError("400", False)})
    gw, _ = make(tmp_path, backend)
    res = ask(gw)
    assert res.value == -1 and res.source == "fallback"
    assert gw.acct.errors == 1 and gw.acct.fallbacks == 1


def test_retries_exhausted_falls_back(tmp_path: Path) -> None:
    backend = ScriptedBackend(lambda r, i: "{}", {i: BackendError("503", True) for i in range(10)})
    gw, sleeps = make(tmp_path, backend, max_retries=2)
    assert ask(gw).source == "fallback"
    assert backend.calls == 3 and len(sleeps) == 2


def test_invalid_output_reasks_with_new_seed_then_caches_valid(tmp_path: Path) -> None:
    backend = ScriptedBackend(lambda r, i: "not json" if i < 2 else json.dumps({"x": 3}))
    gw, _ = make(tmp_path, backend, max_reasks=2)
    assert ask(gw).value == 3
    assert gw.acct.validation_failures == 2
    seeds = [r.seed for r in backend.requests]
    assert len(set(seeds)) == 3
    assert ask(gw).source == "cache"


def test_rate_limiter_sleeps_when_bucket_empty() -> None:
    t = [0.0]
    slept: list[float] = []
    bucket = TokenBucket(
        2.0, clock=lambda: t[0], sleep=lambda s: (slept.append(s), t.__setitem__(0, t[0] + s))
    )
    for _ in range(4):
        bucket.acquire()
    assert slept == [0.5, 0.5]


def test_cache_key_sensitive_to_every_field() -> None:
    base = ChatRequest("m", "s", "u", SCHEMA, 0.7, 64, 0).cache_payload("ollama", 0)
    keys = {request_key(base)}
    for field, value in [
        ("model", "m2"),
        ("system", "s2"),
        ("user", "u2"),
        ("temperature", 0.1),
        ("max_tokens", 65),
        ("sample_idx", 1),
        ("backend", "openai"),
        ("schema", {}),
    ]:
        keys.add(request_key({**base, field: value}))
    assert len(keys) == 9


def _writer(path: str, start: int) -> None:
    cache = ResponseCache(path)
    for i in range(start, start + 50):
        cache.put(f"k{i}", "b", "m", {}, CachedResponse("{}", 1, 1, 0.0))
    cache.close()


def test_cache_concurrent_writers(tmp_path: Path) -> None:
    path = str(tmp_path / "shared.sqlite")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_writer, args=(path, 50 * k)) for k in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert len(ResponseCache(path)) == 200


def test_corrupt_cache_is_quarantined(tmp_path: Path) -> None:
    path = tmp_path / "bad.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 100)
    cache = ResponseCache(path)
    assert cache.quarantined is not None and cache.quarantined.exists()
    cache.put("k", "b", "m", {}, CachedResponse("{}", 1, 1, 0.0))
    assert cache.get("k") is not None


def test_anthropic_backend_request_shape_and_parsing() -> None:
    calls: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return SimpleNamespace(
            stop_reason="end_turn",
            model="claude-opus-5-5",
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text='{"x": 2}'),
            ],
            usage=SimpleNamespace(input_tokens=11, output_tokens=4),
        )

    client = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    backend = AnthropicBackend(client=client)
    schema = {
        "type": "object",
        "properties": {
            "s": {"type": "string", "maxLength": 5},
            "a": {"type": "array", "maxItems": 2},
        },
    }
    resp = backend.chat(ChatRequest("claude-opus-5-5", "sys", "user", schema, 0.7, 128), 30.0)
    assert resp.text == '{"x": 2}' and resp.prompt_tokens == 11 and resp.completion_tokens == 4
    sent = calls[0]
    assert "temperature" not in sent and sent["fallbacks"] == "default"
    fmt = sent["output_config"]["format"]["schema"]
    assert "maxLength" not in json.dumps(fmt) and "maxItems" not in json.dumps(fmt)
    assert fmt["additionalProperties"] is False
    assert anthropic_schema({"type": "object"})["additionalProperties"] is False


def test_anthropic_refusal_is_not_retried() -> None:
    def create(**_: Any) -> Any:
        return SimpleNamespace(
            stop_reason="refusal",
            content=[],
            usage=SimpleNamespace(input_tokens=1, output_tokens=0),
        )

    backend = AnthropicBackend(
        client=SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    )
    with pytest.raises(BackendError) as info:
        backend.chat(ChatRequest("m", "s", "u", {}, 0.0, 16), 5.0)
    assert info.value.retryable is False


def _opener(path: str, barrier_path: str) -> None:
    import time as _t

    while not Path(barrier_path).exists():
        _t.sleep(0.001)
    cache = ResponseCache(path)
    cache.put("k", "b", "m", {}, CachedResponse("{}", 1, 1, 0.0))
    cache.close()


def test_simultaneous_first_open_does_not_quarantine(tmp_path: Path) -> None:
    path = str(tmp_path / "fresh.sqlite")
    barrier = tmp_path / "go"
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_opener, args=(path, str(barrier))) for _ in range(6)]
    for p in procs:
        p.start()
    barrier.write_text("go")
    for p in procs:
        p.join(60)
        assert p.exitcode == 0
    assert not list(tmp_path.glob("*.corrupt-*"))
    assert len(ResponseCache(path)) == 1


def test_lock_errors_are_not_corruption() -> None:
    import sqlite3

    from rl_lab.llm.cache import is_corruption

    assert not is_corruption(sqlite3.OperationalError("database is locked"))
    assert is_corruption(sqlite3.DatabaseError("file is not a database"))


def test_fallback_reason_separates_outage_from_invalid_replies(tmp_path: Path) -> None:
    down = ScriptedBackend(lambda r, i: "{}", {i: BackendError("503", True) for i in range(10)})
    gw, _ = make(tmp_path, down, max_retries=1)
    assert ask(gw).reason == "unavailable"
    garbage = ScriptedBackend(lambda r, i: "not json")
    gw2, _ = make(tmp_path / "b", garbage)
    res = ask(gw2)
    assert res.source == "fallback" and res.reason == "invalid"


def test_malformed_200_response_is_a_retryable_backend_error() -> None:
    import httpx

    from rl_lab.llm.backends.ollama import OllamaBackend
    from rl_lab.llm.backends.openai_compat import OpenAICompatBackend

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>gateway hiccup</html>")

    for backend in (OllamaBackend(), OpenAICompatBackend("http://x/v1")):
        backend._client = httpx.Client(transport=httpx.MockTransport(handler))
        with pytest.raises(BackendError) as info:
            backend.chat(ChatRequest("m", "s", "u", {}, 0.0, 16), 5.0)
        assert info.value.retryable is True


def test_anthropic_rate_limit_with_http_date_retry_after_is_retryable() -> None:
    import anthropic
    import httpx

    response = httpx.Response(
        429,
        headers={"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"},
        request=httpx.Request("POST", "https://api.example/v1/messages"),
    )

    def create(**_: Any) -> Any:
        raise anthropic.RateLimitError("rate limited", response=response, body=None)

    backend = AnthropicBackend(
        client=SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    )
    with pytest.raises(BackendError) as info:
        backend.chat(ChatRequest("m", "s", "u", {}, 0.0, 16), 5.0)
    assert info.value.retryable is True and info.value.retry_after is None


def test_quarantine_tolerates_a_concurrent_winner(tmp_path: Path, monkeypatch: Any) -> None:
    path = tmp_path / "shared.sqlite"
    path.write_bytes(b"this is not a sqlite database" * 100)
    real_rename = Path.rename

    def rename_after_other_process_won(self: Path, target: Any) -> Any:
        # Another worker quarantined the file and created a fresh cache in its place.
        if self == path:
            monkeypatch.setattr(Path, "rename", real_rename)
            real_rename(path, tmp_path / "other.corrupt")
            ResponseCache(path).close()
            raise FileNotFoundError(str(path))
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", rename_after_other_process_won)
    cache = ResponseCache(path)
    assert cache.quarantined is None  # the other process did it
    cache.put("k", "b", "m", {}, CachedResponse("{}", 1, 1, 0.0))
    assert cache.get("k") is not None

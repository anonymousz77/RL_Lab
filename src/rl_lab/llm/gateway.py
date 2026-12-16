"""LLM gateway: cache, rate limiting, retries with backoff, validation, fallback, accounting.

Every planner and reflector call goes through :meth:`Gateway.request`::

    cache hit? -> return cached (validated) value
    rate limit -> backend call (timeout) -> retry retryable errors with exponential
    backoff + jitter (honours Retry-After) -> parse JSON -> domain validation
    -> invalid: re-ask with a different seed (bounded) -> still invalid: fallback value
    -> valid: write cache -> accounting

In replay mode the cache is the read-only replay table (:mod:`rl_lab.llm.replay`) and no
live model is ever asked: a request without a valid stored answer raises ``ReplayMissError``.
"""

from __future__ import annotations

import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Generic, TypeVar

import numpy as np

from rl_lab.config import LLMConfig
from rl_lab.llm.backends.base import Backend, BackendError, ChatRequest, ChatResponse
from rl_lab.llm.cache import CachedResponse, ResponseCache, request_key
from rl_lab.llm.replay import OfflineBackend, RecordingStore, ReplayMissError, ReplayTable

T = TypeVar("T")


class TokenBucket:
    """Simple token-bucket rate limiter (per process)."""

    def __init__(
        self,
        rate_per_s: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.rate = rate_per_s
        self.capacity = max(1.0, rate_per_s)
        self.tokens = self.capacity
        self.clock = clock
        self.sleep = sleep
        self.updated = clock()
        self.waited_s = 0.0

    def acquire(self) -> None:
        now = self.clock()
        self.tokens = min(self.capacity, self.tokens + (now - self.updated) * self.rate)
        self.updated = now
        if self.tokens < 1.0:
            wait = (1.0 - self.tokens) / self.rate
            self.waited_s += wait
            self.sleep(wait)
            self.tokens = 1.0
            self.updated = self.clock()
        self.tokens -= 1.0


@dataclass
class Accounting:
    """Per-run counters. Tokens served from the cache are counted separately (cost $0)."""

    calls: int = 0
    backend_calls: int = 0
    cache_hits: int = 0
    retries: int = 0
    errors: int = 0
    validation_failures: int = 0
    fallbacks: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_prompt_tokens: int = 0
    cached_completion_tokens: int = 0
    cost_usd: float = 0.0
    latencies: list[float] = field(default_factory=list)
    by_purpose: dict[str, dict[str, int]] = field(default_factory=dict)

    def bump(self, purpose: str, key: str, n: int = 1) -> None:
        self.by_purpose.setdefault(purpose, {}).setdefault(key, 0)
        self.by_purpose[purpose][key] += n

    def summary(self, prefix: str = "llm/") -> dict[str, float]:
        lat = np.asarray(self.latencies, dtype=float)
        out = {
            "calls": self.calls,
            "backend_calls": self.backend_calls,
            "cache_hits": self.cache_hits,
            "cache_hit_rate": self.cache_hits / self.calls if self.calls else 0.0,
            "retries": self.retries,
            "errors": self.errors,
            "validation_failures": self.validation_failures,
            "fallbacks": self.fallbacks,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
            "cached_tokens": self.cached_prompt_tokens + self.cached_completion_tokens,
            "cost_usd": self.cost_usd,
            "latency_mean_s": float(lat.mean()) if lat.size else 0.0,
            "latency_p50_s": float(np.percentile(lat, 50)) if lat.size else 0.0,
            "latency_p95_s": float(np.percentile(lat, 95)) if lat.size else 0.0,
        }
        flat = {f"{prefix}{k}": float(v) for k, v in out.items()}
        for purpose, counters in self.by_purpose.items():
            for k, v in counters.items():
                flat[f"{prefix}{purpose}/{k}"] = float(v)
        return flat

    def state_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


@dataclass(frozen=True)
class GatewayResult(Generic[T]):
    value: T
    source: str  # "cache" | "replay" | "backend" | "fallback"
    latency_s: float
    raw: str | None = None
    reason: str | None = None
    """Why a fallback was returned: "unavailable" (backend errors) or "invalid" (bad replies)."""


def build_backend(cfg: LLMConfig) -> Backend:
    if cfg.backend == "ollama":
        from rl_lab.llm.backends.ollama import OllamaBackend

        return OllamaBackend(cfg.base_url or "http://127.0.0.1:11434")
    if cfg.backend == "openai":
        from rl_lab.llm.backends.openai_compat import OpenAICompatBackend

        return OpenAICompatBackend(cfg.base_url or "https://api.openai.com", cfg.api_key_env)
    if cfg.backend == "anthropic":
        from rl_lab.llm.backends.anthropic_api import AnthropicBackend

        return AnthropicBackend(effort=cfg.effort)
    raise ValueError("the scripted backend must be passed in explicitly (tests only)")


AnswerStore = ResponseCache | ReplayTable | RecordingStore


def llm_provenance(cfg: LLMConfig) -> dict[str, Any]:
    """What serves a run's answers, for the manifest.

    Replay mode: the table's path, sha256 and size. Live Ollama: the server version and the
    model's digest and quantisation (``null`` with an ``error`` if the server cannot be asked).
    Other backends: the backend and model name.
    """
    info: dict[str, Any] = {"mode": cfg.cache.mode, "backend": cfg.backend, "model": cfg.model}
    if cfg.cache.mode == "replay":
        return {**info, **ReplayTable.peek(cfg.cache.replay).as_dict()}
    if cfg.backend == "ollama":
        from rl_lab.llm.backends.ollama import server_info

        info.update(server_info(cfg.base_url or "http://127.0.0.1:11434", cfg.model))
    return info


class Gateway:
    """One gateway per run; owns the backend, the cache handle and the accounting."""

    def __init__(
        self,
        cfg: LLMConfig,
        backend: Backend | None = None,
        cache: AnswerStore | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.replay = cfg.cache.mode == "replay"
        if self.replay:
            # Never a live model: the backend only lends its name to the request keys.
            self.backend: Backend = backend or OfflineBackend(cfg.backend)
            cache = cache if cache is not None else ReplayTable.load(cfg.cache.replay)
        else:
            self.backend = backend or build_backend(cfg)
            if cache is None and cfg.cache.mode == "readwrite":
                cache = ResponseCache(cfg.cache.resolved_path())
        self.cache: AnswerStore | None = cache if cfg.cache.mode != "off" else None
        self.sleep = sleep
        self.limiter = TokenBucket(cfg.rate_limit_per_s, clock=clock, sleep=sleep)
        self.acct = Accounting()
        self._jitter = random.Random(cfg.seed)  # private: never touches the training RNG

    def _call(self, req: ChatRequest, purpose: str) -> ChatResponse:
        for attempt in range(self.cfg.max_retries + 1):
            self.limiter.acquire()
            self.acct.backend_calls += 1
            self.acct.bump(purpose, "backend_calls")
            try:
                resp = self.backend.chat(req, self.cfg.timeout_s)
            except BackendError as err:
                if not err.retryable or attempt == self.cfg.max_retries:
                    raise
                self.acct.retries += 1
                delay = err.retry_after
                if delay is None:
                    delay = min(30.0, 0.5 * 2**attempt) * (1.0 + 0.25 * self._jitter.random())
                self.sleep(delay)
                continue
            self.acct.latencies.append(resp.latency_s)
            self.acct.prompt_tokens += resp.prompt_tokens
            self.acct.completion_tokens += resp.completion_tokens
            self.acct.cost_usd += (
                resp.prompt_tokens * self.cfg.price_in_per_mtok
                + resp.completion_tokens * self.cfg.price_out_per_mtok
            ) / 1e6
            self.acct.bump(purpose, "prompt_tokens", resp.prompt_tokens)
            self.acct.bump(purpose, "completion_tokens", resp.completion_tokens)
            return resp
        raise AssertionError("unreachable")

    def request(
        self,
        *,
        purpose: str,
        system: str,
        user: str,
        schema: dict[str, Any],
        validate: Callable[[Any], T],
        fallback: T,
        sample_idx: int = 0,
        temperature: float = 0.0,
        max_tokens: int = 256,
    ) -> GatewayResult[T]:
        self.acct.calls += 1
        self.acct.bump(purpose, "calls")
        base = ChatRequest(
            model=self.cfg.model,
            system=system,
            user=user,
            schema=schema,
            temperature=temperature,
            max_tokens=max_tokens,
            seed=self.cfg.seed + 1000 * sample_idx,
        )
        key = request_key(base.cache_payload(self.backend.name, sample_idx))
        if self.cache is not None:
            hit = self.cache.get(key)
            if hit is not None:
                try:
                    value = validate(json.loads(hit.text))
                except (ValueError, TypeError, KeyError):
                    value = None
                if value is not None:
                    self.acct.cache_hits += 1
                    self.acct.bump(purpose, "cache_hits")
                    self.acct.cached_prompt_tokens += hit.prompt_tokens
                    self.acct.cached_completion_tokens += hit.completion_tokens
                    return GatewayResult(value, "replay" if self.replay else "cache", 0.0, hit.text)
        if self.replay:
            stored = self.cache is not None and self.cache.get(key) is not None
            raise ReplayMissError(purpose, key, user, sample_idx, stored)
        latency = 0.0
        reason = "invalid"
        for reask in range(self.cfg.max_reasks + 1):
            req = ChatRequest(**{**base.__dict__, "seed": (base.seed or 0) + reask})
            try:
                resp = self._call(req, purpose)
            except BackendError:
                self.acct.errors += 1
                self.acct.bump(purpose, "errors")
                reason = "unavailable"
                break
            latency += resp.latency_s
            try:
                value = validate(json.loads(resp.text))
            except (ValueError, TypeError, KeyError):
                self.acct.validation_failures += 1
                self.acct.bump(purpose, "validation_failures")
                continue
            if self.cache is not None:
                self.cache.put(
                    key,
                    self.backend.name,
                    self.cfg.model,
                    base.cache_payload(self.backend.name, sample_idx),
                    CachedResponse(resp.text, resp.prompt_tokens, resp.completion_tokens, latency),
                )
            return GatewayResult(value, "backend", latency, resp.text)
        self.acct.fallbacks += 1
        self.acct.bump(purpose, "fallbacks")
        return GatewayResult(fallback, "fallback", latency, None, reason)

    def close(self) -> None:
        self.backend.close()
        if self.cache is not None:
            self.cache.close()

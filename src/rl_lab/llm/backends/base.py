"""Backend interface shared by every LLM provider adapter."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass(frozen=True)
class ChatRequest:
    model: str
    system: str
    user: str
    schema: dict[str, Any]
    temperature: float
    max_tokens: int
    seed: int | None = None

    def cache_payload(self, backend: str, sample_idx: int) -> dict[str, Any]:
        return {
            "backend": backend,
            "model": self.model,
            "system": self.system,
            "user": self.user,
            "schema": self.schema,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
            "sample_idx": sample_idx,
        }


@dataclass(frozen=True)
class ChatResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    extra: dict[str, Any] = field(default_factory=dict)


class BackendError(Exception):
    """A failed backend call. ``retryable`` errors are retried with backoff."""

    def __init__(self, message: str, retryable: bool, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.retry_after = retry_after


class Backend(Protocol):
    name: str

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse: ...

    def close(self) -> None: ...


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


def http_error(status: int, body: str, retry_after: str | None) -> BackendError:
    retryable = status == 429 or status >= 500 or status == 408
    return BackendError(f"HTTP {status}: {body[:300]}", retryable, retry_after_seconds(retry_after))

"""Deterministic in-process backend for tests and CI (no network)."""

from __future__ import annotations

from collections.abc import Callable

from rl_lab.llm.backends.base import BackendError, ChatRequest, ChatResponse

Responder = Callable[[ChatRequest, int], str]


class ScriptedBackend:
    """Answers with ``responder(request, call_index)``; can inject failures by index."""

    name = "scripted"

    def __init__(
        self,
        responder: Responder,
        failures: dict[int, BackendError] | None = None,
        latency_s: float = 0.0,
    ) -> None:
        self.responder = responder
        self.failures = dict(failures or {})
        self.latency_s = latency_s
        self.calls = 0
        self.requests: list[ChatRequest] = []

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse:
        index = self.calls
        self.calls += 1
        self.requests.append(request)
        if index in self.failures:
            raise self.failures[index]
        text = self.responder(request, index)
        return ChatResponse(
            text=text,
            prompt_tokens=len(request.system.split()) + len(request.user.split()),
            completion_tokens=len(text.split()),
            latency_s=self.latency_s,
        )

    def close(self) -> None:
        return None

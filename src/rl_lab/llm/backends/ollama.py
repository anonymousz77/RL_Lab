"""Ollama ``/api/chat`` with JSON-schema constrained output."""

from __future__ import annotations

import time

import httpx

from rl_lab.llm.backends.base import BackendError, ChatRequest, ChatResponse, http_error


class OllamaBackend:
    name = "ollama"

    def __init__(self, base_url: str = "http://127.0.0.1:11434", keep_alive: str = "30m") -> None:
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self._client = httpx.Client()

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse:
        options: dict[str, object] = {
            "temperature": request.temperature,
            "num_predict": request.max_tokens,
        }
        if request.seed is not None:
            options["seed"] = request.seed
        body = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "stream": False,
            "format": request.schema,
            "options": options,
            "keep_alive": self.keep_alive,
        }
        start = time.perf_counter()
        try:
            resp = self._client.post(f"{self.base_url}/api/chat", json=body, timeout=timeout_s)
        except httpx.TimeoutException as exc:
            raise BackendError(f"timeout: {exc}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise BackendError(f"transport: {exc}", retryable=True) from exc
        latency = time.perf_counter() - start
        if resp.status_code != 200:
            raise http_error(resp.status_code, resp.text, resp.headers.get("retry-after"))
        data = resp.json()
        return ChatResponse(
            text=str(data.get("message", {}).get("content", "")),
            prompt_tokens=int(data.get("prompt_eval_count") or 0),
            completion_tokens=int(data.get("eval_count") or 0),
            latency_s=latency,
            extra={"done_reason": data.get("done_reason")},
        )

    def close(self) -> None:
        self._client.close()

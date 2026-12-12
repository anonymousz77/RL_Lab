"""Any OpenAI-compatible ``/v1/chat/completions`` server (OpenAI, vLLM, LM Studio, ...)."""

from __future__ import annotations

import os
import time

import httpx

from rl_lab.llm.backends.base import BackendError, ChatRequest, ChatResponse, http_error


class OpenAICompatBackend:
    name = "openai"

    def __init__(
        self, base_url: str = "https://api.openai.com", api_key_env: str = "OPENAI_API_KEY"
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._api_key = os.environ.get(api_key_env, "")
        self._client = httpx.Client()

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse:
        body: dict[str, object] = {
            "model": request.model,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.user},
            ],
            "temperature": request.temperature,
            "max_tokens": request.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "response", "schema": request.schema, "strict": True},
            },
        }
        if request.seed is not None:
            body["seed"] = request.seed
        headers = {"Authorization": f"Bearer {self._api_key}"} if self._api_key else {}
        start = time.perf_counter()
        try:
            resp = self._client.post(
                f"{self.base_url}/v1/chat/completions",
                json=body,
                headers=headers,
                timeout=timeout_s,
            )
        except httpx.TimeoutException as exc:
            raise BackendError(f"timeout: {exc}", retryable=True) from exc
        except httpx.TransportError as exc:
            raise BackendError(f"transport: {exc}", retryable=True) from exc
        latency = time.perf_counter() - start
        if resp.status_code != 200:
            raise http_error(resp.status_code, resp.text, resp.headers.get("retry-after"))
        try:
            data = resp.json()
            usage = data.get("usage") or {}
            choice = (data.get("choices") or [{}])[0]
            return ChatResponse(
                text=str((choice.get("message") or {}).get("content") or ""),
                prompt_tokens=int(usage.get("prompt_tokens") or 0),
                completion_tokens=int(usage.get("completion_tokens") or 0),
                latency_s=latency,
                extra={"finish_reason": choice.get("finish_reason")},
            )
        except (ValueError, TypeError, AttributeError, IndexError) as exc:
            raise BackendError(f"malformed response: {resp.text[:200]!r}", True) from exc

    def close(self) -> None:
        self._client.close()

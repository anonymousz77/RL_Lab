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
        try:
            data = resp.json()
            return ChatResponse(
                text=str(data.get("message", {}).get("content", "")),
                prompt_tokens=int(data.get("prompt_eval_count") or 0),
                completion_tokens=int(data.get("eval_count") or 0),
                latency_s=latency,
                extra={"done_reason": data.get("done_reason")},
            )
        except (ValueError, TypeError, AttributeError) as exc:
            raise BackendError(f"malformed response: {resp.text[:200]!r}", True) from exc

    def close(self) -> None:
        self._client.close()


# ---------------------------------------------------------------- server residency helpers
# Used by the sweep scheduler to budget memory for models that are (or will be) loaded.


def loaded_models(base_url: str, timeout_s: float = 3.0) -> dict[str, int]:
    """Models the server holds in memory now, name -> size in bytes ({} if unreachable)."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/ps", timeout=timeout_s)
        resp.raise_for_status()
        return {str(m["name"]): int(m.get("size") or 0) for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {}


def installed_models(base_url: str, timeout_s: float = 3.0) -> dict[str, int]:
    """Models available on the server, name -> file size in bytes ({} if unreachable)."""
    try:
        resp = httpx.get(f"{base_url.rstrip('/')}/api/tags", timeout=timeout_s)
        resp.raise_for_status()
        return {str(m["name"]): int(m.get("size") or 0) for m in resp.json().get("models", [])}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {}


def unload_model(base_url: str, model: str, timeout_s: float = 30.0) -> bool:
    """Ask the server to release ``model`` now (keep_alive 0). True on success."""
    try:
        resp = httpx.post(
            f"{base_url.rstrip('/')}/api/generate",
            json={"model": model, "keep_alive": 0},
            timeout=timeout_s,
        )
        return resp.status_code == 200
    except httpx.HTTPError:
        return False

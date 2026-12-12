"""Anthropic Messages API through the official ``anthropic`` SDK (optional extra).

Structured JSON comes from ``output_config.format`` (forced tool use is rejected by
current models). Sampling parameters are not sent: current API versions reject
``temperature``; diversity across samples comes from the model itself. Server-side
refusal fallbacks are enabled. The SDK's own retries are disabled so the gateway's retry,
backoff and accounting apply uniformly to every backend.
"""

from __future__ import annotations

import time
from typing import Any

from rl_lab.llm.backends.base import (
    BackendError,
    ChatRequest,
    ChatResponse,
    retry_after_seconds,
)

FALLBACK_BETA = "server-side-fallback-2026-07-01"
UNSUPPORTED_SCHEMA_KEYS = ("maxLength", "minLength", "minItems", "maxItems", "minimum", "maximum")


def anthropic_schema(schema: Any) -> Any:
    """Drop constraints the API does not accept; the gateway validates them client-side."""
    if isinstance(schema, dict):
        out = {
            k: anthropic_schema(v) for k, v in schema.items() if k not in UNSUPPORTED_SCHEMA_KEYS
        }
        if out.get("type") == "object":
            out["additionalProperties"] = False
        return out
    if isinstance(schema, list):
        return [anthropic_schema(v) for v in schema]
    return schema


class AnthropicBackend:
    name = "anthropic"

    def __init__(self, client: Any | None = None, effort: str = "low") -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic(max_retries=0)
        self._client: Any = client
        self.effort = effort

    def chat(self, request: ChatRequest, timeout_s: float) -> ChatResponse:
        import anthropic

        start = time.perf_counter()
        try:
            resp = self._client.beta.messages.create(
                model=request.model,
                max_tokens=request.max_tokens,
                system=request.system,
                messages=[{"role": "user", "content": request.user}],
                output_config={
                    "effort": self.effort,
                    "format": {"type": "json_schema", "schema": anthropic_schema(request.schema)},
                },
                betas=[FALLBACK_BETA],
                fallbacks="default",
                timeout=timeout_s,
            )
        except anthropic.RateLimitError as exc:
            retry_after = retry_after_seconds(exc.response.headers.get("retry-after"))
            raise BackendError(str(exc), True, retry_after) from exc
        except anthropic.APITimeoutError as exc:
            raise BackendError(f"timeout: {exc}", True) from exc
        except anthropic.APIConnectionError as exc:
            raise BackendError(f"connection: {exc}", True) from exc
        except anthropic.APIStatusError as exc:
            raise BackendError(str(exc), exc.status_code >= 500 or exc.status_code == 408) from exc
        latency = time.perf_counter() - start
        if resp.stop_reason == "refusal":
            raise BackendError("model refused the request", retryable=False)
        text = next((b.text for b in resp.content if getattr(b, "type", "") == "text"), "")
        return ChatResponse(
            text=text,
            prompt_tokens=int(resp.usage.input_tokens),
            completion_tokens=int(resp.usage.output_tokens),
            latency_s=latency,
            extra={"stop_reason": resp.stop_reason, "model": getattr(resp, "model", None)},
        )

    def close(self) -> None:
        close = getattr(self._client, "close", None)
        if callable(close):
            close()

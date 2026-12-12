# ADR-0004: One LLM gateway with a persistent SQLite cache keyed on the full request

- Status: Accepted
- Date: 2026-12-11

## Context
Planner and reflector calls must be reproducible across seeds and reruns, cheap,
robust to a local server that can be slow or down, and portable to hosted APIs.
Up to 10 worker processes share one machine.

## Decision
All LLM traffic goes through `rl_lab.llm.gateway`: backend adapters (Ollama,
OpenAI-compatible, Anthropic, scripted), a token-bucket rate limiter, per-call timeout,
exponential backoff with jitter honouring `Retry-After`, JSON-schema + domain validation
with bounded re-asks and a fallback value, and per-run accounting. Responses are cached
in SQLite (WAL mode, `busy_timeout`) under
`sha256(backend, model, messages, sampling params, schema, sample_idx)`. Only validated
responses are cached. Cache mode is `readwrite` or `off`.

## Alternatives considered
- **No persistent cache.** Every seed pays full LLM cost and gets different samples, so
  seed variance mixes RL noise with LLM noise. Kept as the `cache off` ablation.
- **Redis / a cache server.** Handles concurrency well but adds a service to install and
  run for a single-machine workload; SQLite WAL handles 10 writers at our call rate.
- **`functools.lru_cache` / joblib.** Per-process or file-per-entry; no multi-process
  safety guarantees and no accounting hooks.
- **Provider SDKs directly in planner code.** Couples algorithm code to a vendor and
  duplicates retry/validation logic per call site.

## Consequences
- With the cache warm, LLM runs are deterministic and nearly free; the cache-off
  ablation quantifies what the cache hides (cost, latency, variance).
- `sample_idx` in the key means "4 samples at temperature 0.7" is reproducible.
- The cache file can grow; it is small (KBs per entry) and lives outside the repo.

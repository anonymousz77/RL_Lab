# ADR-0004: One LLM gateway with a persistent SQLite cache keyed on the full request

- Status: Accepted — revised 2026-12-16: replay mode, and the cache is the only source of reproducible answers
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
responses are cached. Cache mode is `readwrite`, `off` or `replay` (added 2026-12-16): in
replay mode the answers come only from a committed replay table exported from the cache, no
live model is built, and a request without a stored answer is an error.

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
- `sample_idx` in the key gives each of the "4 samples at temperature 0.7" its own entry,
  so a warm cache serves the same four answers every time.
- A fixed seed does **not** make the model itself reproducible: asked again, Ollama 0.32.5
  with the same model build returned the stored plan distribution in only 45 of 90
  situations (the cache-off runs). The stored answers are therefore part of the results;
  the 177 MB cache stays outside the repo, and the answers the committed runs used are
  committed as `results/llm/replay.jsonl.gz` (3.3 MB) for `--replay`.
- Run manifests record what served the answers: the Ollama server version and model digest,
  or the replay table's sha256.

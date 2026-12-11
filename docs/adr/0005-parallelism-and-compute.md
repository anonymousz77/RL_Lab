# ADR-0005: Parallelise across runs with a process pool; PPO on CPU, LLM on GPU

- Status: Accepted
- Date: 2026-12-11

## Context
~190 runs of 1–2M steps on one workstation: 16 logical cores, 15.6 GB RAM, one RTX 4060
(8 GB) that must also host the 7B LLM (~4.7 GB VRAM). The policy network is small
(~0.3–0.8M parameters).

## Decision
`ProcessPoolExecutor` (spawn) runs up to N runs at once (default 10); each worker uses one
torch thread on CPU and a `SyncVectorEnv` of 16 envs. The GPU is reserved for Ollama.
LLM-using runs are additionally limited by a semaphore so their GPU queueing does not
starve CPU-only runs. Every run is resumable from atomic checkpoints.

## Alternatives considered
- **GPU for PPO.** One CUDA context per process (~300–500 MB) × 10 workers competes with
  the LLM for VRAM; per-step batches of 16 observations are too small to benefit. Measured
  CPU cost: 30–90 ms per 512-sample update step for the pooled CNN.
- **Ray / Ray Tune.** Good scheduler and fault tolerance, but a heavy dependency and a
  daemon for a single-machine sweep; resumability is easy to get from manifests.
- **AsyncVectorEnv inside each run.** Parallelises env steps, but env stepping is a
  small share of time, adds IPC per step and complicates bit-reproducible resume.

## Consequences
- Throughput scales with cores until memory or the LLM queue saturates; the runner
  records RSS and LLM latency to show which.
- Runs are independent, so a crash costs at most 25 updates of one run.

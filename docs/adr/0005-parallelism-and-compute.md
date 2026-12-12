# ADR-0005: Parallelise across runs with a process pool; network on the GPU, sampling on the CPU

- Status: Accepted — revised 2026-12-12 after measurement (first version chose CPU-only PPO)
- Date: 2026-12-11

## Context
~250 runs of 1–2M steps on one laptop workstation: 16 logical cores, 15.6 GB RAM, one
RTX 4060 (8 GB) that must also host the 7B LLM, and a commit limit of ~29 GB shared with
other work. The policy network is small (0.3–0.8M parameters).

## Decision
- `ProcessPoolExecutor` (spawn, `max_tasks_per_child=1`) runs several runs at once; each
  worker steps a 16-env `DoorKeyVecEnv` in-process with one BLAS/OpenMP thread.
- The network runs on **CUDA** when available. Action sampling, minibatch permutation and
  every other random draw stay on the CPU RNG, so a run is reproducible on either device
  and resumes bit-exactly from its checkpoint (tested on both).
- Workers opt out of Windows EcoQoS power throttling for themselves (`rl_lab.hostperf`).
- Concurrency is bounded by memory, not cores: each CUDA worker commits ~2.8 GB (1.6 GB
  resident) and Ollama's runner commits ~5.5 GB while the 7B model is loaded. Default is 4
  workers; the main sweep runs non-LLM methods with 4 workers first, then LLM methods with
  2, keeping ≥2.5 GB RAM free and ≥4 GB commit headroom.

## Measurements (this machine, `bench/model_throughput.py`, 512-sample forward+backward)
| Device | 8×8 | 10×10 | 14×14 |
|---|---|---|---|
| CPU, 1 thread, throttled (EcoQoS) | — | 386 ms | — |
| CPU, 1 thread, EcoQoS off | 136 ms | 218 ms | 390 ms |
| CUDA (RTX 4060 Laptop) | 6.9 ms | 8.1 ms | 7.5 ms |

Pilot with 8 CUDA workers: 1.9 GB VRAM in total, ~1.6–1.9k env steps/s per worker
(~14k aggregate). Disabling cuDNN saved no host memory and was 40× slower.

## Alternatives considered
- **CPU-only PPO (original decision).** Assumed ~50 ms per update step from an early
  benchmark on an idle machine; under shared load the CPU ran at ~70% of base clock and the
  same step took 218 ms, which would have made the sweep take days.
- **Ray / Ray Tune.** Good scheduling and fault tolerance, but a heavy daemon for one
  machine; resumability already comes from manifests and checkpoints.
- **One GPU process training many runs in a batch.** Highest throughput, but couples runs
  (one failure stops all), complicates per-run determinism and checkpointing.
- **AsyncVectorEnv inside each run.** Adds IPC per step and multiplies processes (and
  memory) without addressing the bottleneck.

## Consequences
- Runs record their device and torch build (`2.14.1+cu126`) in the manifest. CPU and CUDA
  results are statistically comparable but not bit-identical.
- Throughput is limited by memory headroom on this laptop; on a larger machine raise
  `--workers`.

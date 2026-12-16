# ADR-0008: Research site runs exported ONNX policies on a TypeScript port of DoorKey

- Status: Accepted
- Date: 2026-12-11

## Context
The site should let readers watch PPO, Teacher and Teacher+Reflexion students act on the
same layout and see the recorded plans/reflections, within a strict performance budget
(LCP < 2.5 s, Lighthouse ≥ 95).

## Decision
Export policies to ONNX; run them with `onnxruntime-web` (WASM, single thread) on a
TypeScript re-implementation of DoorKey dynamics and the historical observation encoding.
Layouts and LLM traces are recorded from Python as JSON. A parity suite replays recorded
Python episodes (layout + action sequence) through the TS env and requires identical
observations, rewards and terminations at every step.

## Alternatives considered
- **Pre-rendered videos/GIFs.** Simplest and fast, but not interactive and cannot show
  policies on new layouts.
- **Pyodide running the Python env and torch-free numpy policy.** One source of truth,
  but a 10+ MB runtime download and multi-second start that breaks the LCP budget.
- **Server-side inference API.** Needs a backend, cold starts, and costs; unnecessary for
  a 1.7 MB model.

## Consequences
- Two implementations of the dynamics; the parity suite is the guard.
- The ORT WASM runtime (`ort-wasm-simd-threaded.wasm` in onnxruntime-web 1.31, 14.8 MB)
  loads lazily after first paint, so it does not affect LCP.

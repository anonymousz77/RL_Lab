# ADR-0010: LLM4Teach CNN with one max-pool layer, trained on CPU

- Status: Accepted
- Date: 2026-12-11

## Context
The LLM4Teach network keeps full resolution through three 3×3 conv layers (16/32/64
channels) and flattens a 64×W×H map into the heads. Measured on one CPU thread
(torch 2.15, i7-13620H), one 512-sample forward+backward costs 72 ms (8×8), 134 ms
(10×10) and far more on 14×14 grids, which makes a 1M-step run take ~30–60 minutes per
core.

## Decision
Keep the same three conv layers and ReLUs, insert a 2×2 max-pool (ceil mode) after the
second conv, and use 128-unit actor and critic heads. Inputs are scaled per channel to
[0, 1]. Same network for every method.

## Alternatives considered
- **Unchanged LLM4Teach network.** Faithful, but ~2.5–3× slower on CPU, which would force
  fewer seeds.
- **Object/colour embeddings (BabyAI style).** Often learns faster, but changes the input
  representation relative to the baseline and adds tuning.
- **LSTM core.** The historical observation already provides memory; recurrence slows
  training and complicates PPO minibatching.

## Consequences
- Measured 30 ms (8×8) and 51 ms (10×10) per 512-sample update step.
- The new PPO baseline is not bit-comparable with the legacy one (different network
  and hyper-parameters); both are reported, and the new one is the reference.

# RL_Lab

LLM-guided exploration for sparse-reward RL on MiniGrid DoorKey: PPO with an
LLM4Teach-style LLM teacher and a Reflexion plug-in, compared against PPO, exploration
bonuses and an oracle teacher.

Design: [docs/DESIGN.md](docs/DESIGN.md) · Decisions: [docs/adr/](docs/adr/) ·
Original PPO-only baseline: [legacy/](legacy/)

## Install

```bash
uv sync
uv run rl-lab --help
```

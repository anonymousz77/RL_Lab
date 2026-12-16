# RL_Lab

[![CI](https://github.com/anonymousz77/RL_Lab/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/anonymousz77/RL_Lab/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Can a small language model running on a laptop teach a PPO agent to solve sparse-reward
MiniGrid DoorKey tasks? RL_Lab re-implements **LLM4Teach** (an LLM plans over options; the
student is distilled towards those plans with a KL weight that anneals to zero), adds a
**Reflexion** memory of lessons to the planner's prompt, and compares both with PPO, PPO
with count and RND exploration bonuses, and an oracle teacher: 6 methods, 5 tasks, 5 seeds,
plus 50 ablation runs, all evaluated with the teacher **off**.

- **Technical report:** [paper/report.pdf](paper/report.pdf) (method, setup, results,
  ablations, limitations)
- **Raw evidence:** every run's config, manifest, metrics, planner calls, reflections and
  final evaluation in [results/runs/](results/runs/); one command regenerates every table,
  figure and number from them
- **Research site:** [rllab.vercel.app](https://rllab.vercel.app): trained policies replayed
  in the browser with ONNX Runtime Web on a TypeScript port of the environment, next to the
  planner calls and lessons that taught them (source in [site/](site/))

## Findings

Final success with the teacher off, 256 held-out episodes per run; IQM over 5 seeds with the
95% stratified bootstrap interval
([results/tables/final_success.md](results/tables/final_success.md)).

| Method | Simple 5-10 | Lava 5-10 | Colored 5-10 | DoorKey 8x8 | DoorKey 12-14 | All (pooled) |
|:--|:--|:--|:--|:--|:--|:--|
| PPO | 0.01 [0.00, 0.02] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| PPO + count bonus | 0.04 [0.03, 0.06] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.16] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.02] |
| PPO + RND | 0.02 [0.01, 0.03] | 0.01 [0.01, 0.02] | 0.02 [0.01, 0.03] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.01 [0.01, 0.01] |
| LLM teacher | 0.98 [0.97, 0.99] | 0.63 [0.44, 0.72] | **0.10** [0.05, 0.15] | 0.99 [0.98, 1.00] | 0.66 [0.18, 0.79] | 0.75 [0.65, 0.81] |
| LLM teacher + Reflexion | 0.98 [0.97, 0.99] | 0.60 [0.52, 0.74] | 0.11 [0.05, 0.17] | 1.00 [0.99, 1.00] | 0.76 [0.44, 0.82] | 0.78 [0.70, 0.82] |
| Oracle teacher | 0.98 [0.97, 0.99] | 0.63 [0.44, 0.72] | **0.70** [0.58, 0.83] | 0.99 [0.98, 1.00] | 0.66 [0.18, 0.79] | 0.82 [0.76, 0.85] |

1. **Within the budget (1M steps, 2M on 12-14, 3×3 view), PPO and both exploration
   bonuses fail.** None of their 75 runs reaches 50% evaluation success at any point; the best
   final IQM on any task is 0.04. With the LLM teacher, four of the five tasks become
   learnable, and an LLM-teacher run beats a PPO run on the same task with probability
   0.98 [0.94, 1.00].
   Evidence: [sample_efficiency.md](results/tables/sample_efficiency.md),
   [learning_curves.png](results/figures/learning_curves.png), Table 3 of the report.
2. **On the four single-key tasks the LLM teacher *is* the oracle.** The LLM-teacher and
   oracle runs have identical evaluation curves for 5 of 5 seeds on each task. Every plan the
   model gave there executes, through the option policies, exactly as the oracle's plan
   does, so the teacher distributions are equal at every state. On these tasks the
   competence comes from the options and the distillation, not the language model.
   Evidence: `results/runs/main/teacher_llm/<task>/s*/metrics.parquet` against
   `results/runs/main/teacher_oracle/<task>/s*/metrics.parquet`; `rl-lab report` counts the
   identical seeds into the `same` entries of
   [results/paper/numbers.tex](results/paper/numbers.tex).
3. **On ColoredDoorKey, the one task that needs the colour rule, the 7B planner is
   wrong.** In half of the situations where the blue door and the red key are both known,
   most of its samples head for the red key; in a third, all four do. The student ends at
   0.10 against the oracle's 0.70, and no LLM-teacher seed ever reaches 50%.
   Evidence: [results/paper/tab_colour.tex](results/paper/tab_colour.tex) (Table 4 of the
   report), planner calls in
   `results/runs/main/teacher_llm/colored/s*/events.jsonl`.
4. **Reflexion gave no reliable gain at 29–38× the requests.** P(Reflexion > LLM teacher)
   = 0.56 [0.39, 0.72]. Of 1,229 reflections, 36% duplicated a stored lesson and 64% changed
   the memory (mostly evicting an older lesson), so the prompt kept changing and every
   situation was planned again. On ColoredDoorKey only 10 of 142 stored lessons named a
   colour at all. A Reflexion run made 0.42–2.11 LLM requests per 1k steps against
   0.01–0.07 without it, and took 17–48 minutes against 5–15.
   Evidence: [llm_cost.md](results/tables/llm_cost.md),
   `results/runs/main/teacher_llm_reflexion/*/s*/events.jsonl` (every reflection with its
   lesson, outcome and the memory afterwards).
5. **Ablations on ColoredDoorKey** ([ablations.md](results/tables/ablations.md)): no
   distillation schedule rescues a wrong teacher (constant 0.13, linear 0.10, adaptive 0.08,
   exponential 0.05). The smaller Qwen2.5 3B and 1.5B planners did *better* (0.29 and 0.34):
   fewer of their decisive situations are entirely wrong (17% against 33%). Memory size
   (1, 4, 8 lessons) changes cost (3.34, 2.11, 1.24 requests per 1k steps), not success.
   Turning the response cache off raises backend calls from 0.010 to 0.072 per 1k steps
   and leaves success unchanged.
6. **The students lose ground after the teacher is switched off on DoorKey 12-14**: a peak
   of 0.96 at 0.78M steps, 0.66 at the end, with one seed at zero.

What these results do not show, and why, is in the report's Limitations section: the
planner's sampling seed is fixed and its answers are cached, so all seeds of a method see
the same plans and each planner size is one draw of its answers; only one model family
(4-bit Qwen2.5, local) was run; and wall-clock times come from a shared laptop.

## How it works

```
observation ─▶ symbolic state ─▶ description ──▶ LLM planner (n=4, T=0.7) ─▶ grammar check
  (3×3 view,     (keys, doors,     "Agent sees      plans over: explore, go to,      │
   seen map)      carried, pose)    <key>, ..."     pick up, open, drop               ▼
                                                                         option policies (BFS)
 Reflexion: failed episode ─▶ reflector ─▶ lesson ─▶ memory (4, Jaccard dedup) ─▶ prompt
                                                                                    │
 student PPO  ◀── L = L_clip + c_v L_V − c_H H + λ(t) · KL(π_T ‖ π_θ)  ◀── teacher π_T
              λ: 1 → 0 over the first half of training; evaluation always with the teacher off
```

- **Planner and plan table.** Plans are cached per (description, memory version), so the
  model is asked only for new situations: 0.01–0.07 requests per 1,000 steps without
  Reflexion.
- **Gateway** (`src/rl_lab/llm/`): Ollama, OpenAI-compatible and Anthropic backends; a
  SQLite response cache keyed on the full request and sample index; token-bucket rate
  limiting; retries with backoff and jitter; JSON-schema validation, re-asking and a
  fallback plan; per-run accounting of requests, backend calls, tokens, latency and
  fallbacks.
- **Statistics** (`src/rl_lab/report/stats.py`): IQM with stratified bootstrap intervals
  (2,000 resamples) and probability of improvement, following Agarwal et al. (2021).

Design notes: [docs/DESIGN.md](docs/DESIGN.md) and the decision records in
[docs/adr/](docs/adr/).

## Quick start

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/). The LLM-teacher methods need an
[Ollama](https://ollama.com) server with `qwen2.5:7b-instruct` (or another backend, below).

```bash
uv sync --locked
uv run rl-lab --help

# One run: PPO with the oracle teacher on SimpleDoorKey, 400k steps (about 4 minutes on a CPU)
uv run rl-lab train --config configs/methods/teacher_oracle.yaml --env simple --steps 400000

# Evaluate the trained student with the teacher off
uv run rl-lab eval --policy runs/adhoc/teacher_oracle/simple/s1/policy.pt --env simple --episodes 256

# The LLM teacher (Ollama at http://127.0.0.1:11434)
ollama pull qwen2.5:7b-instruct
uv run rl-lab train --config configs/methods/teacher_llm.yaml --env colored
```

The quick-start run ends above 0.6 success with the teacher off. On a laptop CPU with the
locked environment it took 4.5 minutes and ended at 0.90 (seeds 2 and 3, with `--seed`:
0.82 and 0.65), and the `eval` line gives the same 0.90. Like every success rate here, that
is with actions sampled from the policy; `eval --greedy` takes the most likely action
instead and gives 0.19 for this student. `--steps` shortens the whole run: the teacher's
weight reaches zero at half the steps, as in the 1M-step runs of the study, so with fewer
steps the student is on its own sooner. At 300k steps the same run ended at 0.51.
`make test-slow` runs this command and checks the 0.6.

Any config value can be overridden with `--set key=value`, for example
`--set llm.model=qwen2.5:3b-instruct` or `--set teacher.distill.schedule=constant`.
Configs are pydantic-validated YAML: [configs/base.yaml](configs/base.yaml), one file per
method in [configs/methods/](configs/methods/), and the sweeps in
[configs/sweeps/](configs/sweeps/).

**Other LLM backends.** `--set llm.backend=openai --set llm.base_url=<server>` uses any
OpenAI-compatible server, with the key read from the variable named by `llm.api_key_env`
(default `OPENAI_API_KEY`); `--set llm.backend=anthropic --set llm.model=<model>` uses the
Anthropic Messages API with `ANTHROPIC_API_KEY`. Keys are read from the environment only and
are never written to configs, manifests or the cache.

## Reproducing the results

```bash
uv run rl-lab sweep configs/sweeps/main.yaml        # 150 runs, resumable
uv run rl-lab sweep configs/sweeps/ablations.yaml   # 50 runs on ColoredDoorKey
uv run rl-lab sweep configs/sweeps/baselines.yaml   # 75 runs, learning-rate sensitivity
uv run rl-lab report --collect                      # registry, figures, tables, paper inputs
uv run rl-lab export all --out site/public/data     # ONNX policies and recorded episodes
make paper                                          # paper/report.pdf (tectonic)
```

Runs go to `$RL_LAB_RUNS` (default `runs/`) and the response cache to `$RL_LAB_CACHE`. The
sweep runner admits runs by free memory, resumes interrupted runs from their last
checkpoint, and refuses to resume a run whose stored configuration differs. A test
(`tests/test_results_provenance.py`) checks that every committed run is one the sweep files
define and that its stored configuration hashes to what the sweep file produces at this
commit. The 275 runs add up to 58 hours of training time on one laptop (i7-13620H,
RTX 4060 Laptop GPU, 16 GB RAM), several runs at a time.

Each run's manifest records the commit it was trained with. Those commits are tagged
`runs/main-76c62c4`, `runs/main-815e698`, `runs/main-b35b766` (main sweep; the first also
trained every ablation) and `runs/baselines-3482093`, so the exact training code stays
reachable.

## Repository layout

| Path | What |
|:--|:--|
| `src/rl_lab/envs/` | DoorKey family (derived from LLM4Teach), vector env, symbolic state |
| `src/rl_lab/agent/`, `train/`, `explore/` | Actor-critic network, PPO with GAE, trainer with bit-exact resume; count and RND bonuses |
| `src/rl_lab/teacher/` | Description, planners (LLM, oracle), plan grammar, option policies, distillation schedules |
| `src/rl_lab/reflexion/` | Episode summaries, reflector, bounded de-duplicated memory |
| `src/rl_lab/llm/` | Gateway, backends, cache, accounting |
| `src/rl_lab/runner/`, `report/`, `export/` | Sweeps and registry; statistics, figures, tables and paper inputs; ONNX and episode export |
| `results/` | Committed raw runs, registry, figures, tables, site data, paper inputs |
| `paper/` | LaTeX sources and the built PDF |
| `site/` | Research site: TypeScript DoorKey port, ONNX Runtime Web replay, training log, curves |
| `legacy/` | The original PPO-only baseline, kept unchanged |

## Development

```bash
make lint typecheck test   # ruff, mypy --strict, the fast pytest suite
make test-perf             # throughput budgets for env stepping and rollouts
make test-slow             # the quick start reaches its stated success (~4 min)
make test-ollama           # live planner and reflector round trips through local Ollama
make smoke                 # three methods × four tiny updates through the sweep runner
make audit                 # pip-audit over the exact locked dependency set
make site                  # npm ci + build the research site
```

CI runs lint, types, the fast tests and the throughput budgets, a CPU smoke sweep, the
Docker build and smoke run, a secret scan, and the site's type check, unit and ONNX parity
tests, end-to-end tests at three viewport widths and Lighthouse budgets. The same Lighthouse
budgets are measured on the production site after every production deployment and weekly.
The slow quick-start test and the live-Ollama tests run locally only (`make test-all` runs
everything); selected without an Ollama server, the live tests fail rather than skip. See
[CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md).

## Credits and license

The DoorKey environments, the description format and the original PPO baseline derive from
[LLM4Teach](https://github.com/ZJLAB-AMMI/LLM4Teach) (Zhou et al., Apache-2.0); see
[NOTICE](NOTICE) for exactly which files and what changed. The first version of this
repository, a PPO-only baseline on the LLM4Teach code with one seed per task, is kept in
[legacy/](legacy/) with its results; its settings differ from this study's, so its numbers are
not comparable (report, Appendix C).

Licensed under the [Apache License 2.0](LICENSE).

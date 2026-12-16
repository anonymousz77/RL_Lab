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

[![The research site's first screen: the question, the answer in two paragraphs, and final
success with the teacher off for all six methods, pooled over the five tasks](docs/media/site.png)](https://rllab.vercel.app)

<p align="center"><img src="docs/media/demo.gif" width="720" alt="The site's demo on
SimpleDoorKey layout 2 with sampled actions: PPO, the LLM-taught student and the Reflexion
student step through the same recorded episode; both taught students pick up the red key and
open the door (steps 21 and 17) while PPO is still searching. Below the boards, each
teacher's current situation, its plan and the lessons in the Reflexion planner's memory."></p>

Both captured from [rllab.vercel.app](https://rllab.vercel.app) with Playwright
(`make readme-media`).

## Findings

Final success with the teacher off and actions sampled from the policy, 256 held-out
episodes per run; IQM over 5 seeds with the 95% stratified bootstrap interval
([results/tables/final_success.md](results/tables/final_success.md)). Every success rate in
this README is sampled unless it says greedy. The last column plays the same episodes with
the most likely action (greedy; per task in
[final_success_greedy.md](results/tables/final_success_greedy.md)): the students solve the
tasks as stochastic policies, and their greedy success is much lower. Bold: the highest IQM
in each column before rounding.

| Method | Simple 5-10 | Lava 5-10 | Colored 5-10 | DoorKey 8x8 | DoorKey 12-14 | All (pooled) | All, greedy |
|:--|:--|:--|:--|:--|:--|:--|:--|
| PPO | 0.01 [0.00, 0.02] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] |
| PPO + count bonus | 0.04 [0.03, 0.06] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.03] | 0.02 [0.01, 0.16] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.02] | 0.00 [0.00, 0.00] |
| PPO + RND | 0.02 [0.01, 0.03] | 0.01 [0.01, 0.02] | 0.02 [0.01, 0.03] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.00] | 0.01 [0.01, 0.01] | 0.00 [0.00, 0.00] |
| LLM teacher | 0.98 [0.97, 0.99] | **0.63** [0.44, 0.72] | 0.10 [0.05, 0.15] | 0.99 [0.98, 1.00] | 0.66 [0.18, 0.79] | 0.75 [0.65, 0.81] | 0.30 [0.25, 0.36] |
| LLM teacher + Reflexion | **0.98** [0.97, 0.99] | 0.60 [0.52, 0.74] | 0.11 [0.05, 0.17] | **1.00** [0.99, 1.00] | **0.76** [0.44, 0.82] | 0.78 [0.70, 0.82] | 0.28 [0.24, 0.32] |
| Oracle teacher | 0.98 [0.97, 0.99] | **0.63** [0.44, 0.72] | **0.70** [0.58, 0.83] | 0.99 [0.98, 1.00] | 0.66 [0.18, 0.79] | **0.82** [0.76, 0.85] | **0.35** [0.29, 0.40] |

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
   the memory (681 evicted an older lesson, 100 filled a free slot), so the prompt kept
   changing and every situation was planned again. On ColoredDoorKey only 10 of 142 stored lessons named a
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
   and leaves success unchanged, although the live model's plans differed from the stored
   answers in 45 of 90 situations.
6. **The students lose ground after the teacher is switched off on DoorKey 12-14**: a peak
   of 0.96 at 0.78M steps, 0.66 at the end, with one seed at zero.

What these results do not show, and why, is in the report's Limitations section: the
planner's sampling seed is fixed and its answers are cached, so all seeds of a method see
the same plans and each planner size is one draw of its answers; only one model family
(4-bit Qwen2.5, local) was run; and wall-clock times come from a shared laptop.

**The LLM-teacher results cannot be re-derived by asking the model again.** The local model
does not give the same answer twice, even for the same prompt, sampling seed, model build
and server version. The cache-off ablation runs asked it live and got the stored answers to
the very same requests in only 45 of 90 situations. An independent rerun of the
ColoredDoorKey seed-1 LLM-teacher run from an empty cache got different answers in 9 of its
18 situations and ended at 0.02 success, below every committed seed (0.04 to 0.18); it also
trained on the CPU build of PyTorch, which by itself changes the numerics. The answers the
committed runs used are therefore part of the evidence:
[results/llm/replay.jsonl.gz](results/llm/) holds all 49,928 of them, and `--replay` reruns
with exactly those answers and no model server. On the environment the runs were trained in,
a replayed run reproduces its committed run bit for bit; on others it does not
([Reproducing the results](#reproducing-the-results), evidence in
[results/repro/](results/repro/)).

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
uv sync --locked --python 3.11
uv run rl-lab replay verify                                  # the table gives every committed plan and lesson
uv run rl-lab sweep configs/sweeps/main.yaml --replay        # 150 runs, resumable
uv run rl-lab sweep configs/sweeps/ablations.yaml --replay   # 50 runs on ColoredDoorKey
uv run rl-lab sweep configs/sweeps/baselines.yaml            # 75 runs, learning-rate sensitivity
uv run rl-lab report --collect                               # registry, figures, tables, paper inputs
uv run rl-lab export all --out site/public/data              # ONNX policies and recorded episodes
make paper                                                   # paper/report.pdf (tectonic)
```

`--replay` serves every planner and reflector answer from
[results/llm/replay.jsonl.gz](results/llm/) instead of a live model, so no Ollama server is
needed and every LLM run sees the answers the committed run saw. A request the table has no
answer for stops the run with an error naming the situation. Without `--replay` the LLM runs
ask the live model, get new answers, and their results will differ from the committed ones.
Under `--replay` the cache-off ablation reads the table like every other run, so it says
nothing about the cache.

How close a rerun comes depends on the environment it runs in (next section). On the
environment the runs were trained in, replaying `main/teacher_llm/colored/s1` and
`main/teacher_llm_reflexion/colored/s1` reproduced every metric, plan, lesson and the final
evaluation exactly, in 5 minutes each (the committed runs took 6 and 76 minutes with the live
model, while other runs shared the machine). On the CPU build from the lock file the numerics
differ: the LLM-teacher run met the same 18 situations and got the same plans, but ended at
0.08 instead of 0.11; the Reflexion run failed different episodes, and at its second
reflection, in update 10 of 489, it asked something no committed run had asked, and replay
stopped it. Evidence for each rerun, with the independent from-scratch rerun above, is in
[results/repro/](results/repro/).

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
reachable. New runs also record what served their answers (`llm_provenance`): the replay
table's sha256, or the Ollama server version and the model's digest. The committed runs
predate that field; how their server version and model digests were recovered is in
[results/llm/README.md](results/llm/README.md).

### Exact environment and GPU

All 275 committed runs were trained in this environment, as each manifest records:

| | |
|:--|:--|
| Machine | Intel i7-13620H, 16 GB RAM, NVIDIA RTX 4060 Laptop GPU (8 GB), Windows 11 (the manifests say "Windows 10", which is what Python reports for Windows 11) |
| Python | 3.11.9 |
| PyTorch | **2.14.1+cu126** (the CUDA 12.6 wheel); the network on the GPU, every random draw on the CPU ([ADR-0005](docs/adr/0005-parallelism-and-compute.md)) |
| Everything else | as locked in `uv.lock` for Python 3.11 (numpy 2.4.6, gymnasium 1.4.0, minigrid 3.3.0) |
| Model server | Ollama 0.32.5 with Qwen2.5 Instruct 7B, 3B and 1.5B, Q4_K_M ([digests](results/llm/README.md)) |

`uv.lock` pins torch **2.15.0, CPU build**, so `uv sync --locked` gives an environment that
runs everything but does not reproduce the numbers bit for bit (on Python 3.12 or later the
lock also resolves a newer numpy). To train on the GPU build the runs used:

```bash
uv sync --locked --python 3.11
uv pip install --reinstall-package torch "torch==2.14.1" --index-url https://download.pytorch.org/whl/cu126
uv run --no-sync rl-lab train --config configs/methods/teacher_llm.yaml --env colored --seed 1 --replay
```

Keep `--no-sync` on every later command: a plain `uv run` re-syncs the environment to the
lock and puts the CPU build back. Runs use the GPU when one is available (`run.device:
auto`); `--set run.device=cpu` forces the CPU. The swap changes only torch (the CUDA wheel
also brought filelock 4.2.4, MarkupSafe 3.0.3 and setuptools 78.1.0 into the training
environment, none of which enters the computation). Bit-identical reruns were checked on the
training machine only: another GPU, driver or torch build can change the numerics, as the
CPU build does, and with them the results of individual runs. The Docker image is CPU-only.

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

## Roadmap

Open questions this study leaves, roughly in the order they would change its conclusions
(the report's limitations section gives the reasons):

- **More than one draw of the planner's answers.** Every seed of a method received the same
  cached plans, and a from-scratch rerun of one ColoredDoorKey run got different answers in
  9 of 18 situations. Running each LLM method with several planner sampling seeds would show
  how much of the result belongs to one draw.
- **A stronger planner on ColoredDoorKey.** The 7B model sent the agent for the wrong key;
  the gateway already supports OpenAI-compatible and Anthropic backends, but no hosted model
  has been run.
- **Keeping the student's success after the teacher.** On DoorKey 12-14 the students lose
  part of their success once the teacher's weight reaches zero; a small residual weight or an
  earlier stop to the anneal is untested.
- **Greedy success.** The students succeed as stochastic policies (IQM 0.75 sampled against
  greedy 0.30 for the LLM teacher, pooled); nearly every failed greedy episode is a timeout.
  Training towards a policy that also works greedily is open.
- **A different Reflexion design.** Lessons tied to a situation, a check that a lesson
  changes the plan it targets, or a reflector that also sees successful episodes.
- **Longer budgets and tuned bonuses for the baselines,** to find where count and RND
  bonuses start to solve these tasks.
- **Cross-machine reproducibility.** Bit-identical reruns are verified on the training
  machine only; a CUDA rerun on other hardware, and a CPU-built replay of every LLM run, would
  measure how far the numbers move.

## Credits and license

The DoorKey environments, the description format and the original PPO baseline derive from
[LLM4Teach](https://github.com/ZJLAB-AMMI/LLM4Teach) (Zhou et al., Apache-2.0); see
[NOTICE](NOTICE) for exactly which files and what changed. The first version of this
repository, a PPO-only baseline on the LLM4Teach code with one seed per task, is kept in
[legacy/](legacy/) with its results; its settings differ from this study's, so its numbers are
not comparable (report, Appendix C).

Licensed under the [Apache License 2.0](LICENSE).

# RL_Lab — Design

LLM-guided exploration for sparse-reward reinforcement learning on MiniGrid DoorKey.

| | |
|---|---|
| Status | Accepted (implementation tracks this document; deviations are recorded as ADRs) |
| Scope | `rl_lab` Python package, experiment pipeline, results, technical report, research site |
| Decisions | [`docs/adr/`](adr/) |

---

## 1. Problem

DoorKey is a gridworld where an agent must find a key, pick it up, walk to a locked
door and open it. The only reward arrives when the door opens. The agent sees a 3×3
patch in front of it (it keeps a memory of tiles it has already seen), rooms are
randomly sized from 5×5 up to 14×14, and episodes are cut off after 150–196 steps.

A standard deep-RL agent (PPO) explores by acting randomly. Random behaviour almost
never strings together the five sub-goals in the time limit, so the agent almost
never sees a reward and has nothing to learn from. This repository's previous
baselines measure exactly that: PPO with GAE and 8 parallel environments finished at
**0.000 success on all five DoorKey variants** after 0.3M–1.96M environment steps
(`results/legacy_ppo_baseline/`).

Large language models (LLMs) know, in words, how to solve this kind of task ("get the
key, then open the door"). They cannot act in the grid directly, are slow, cost money
per call, and sometimes produce wrong or malformed answers.

**Question this project answers:** does a teacher built from an LLM planner (LLM4Teach,
Zhou et al. 2024) make PPO learn DoorKey with fewer environment steps, does adding a
Reflexion-style verbal memory (Shinn et al. 2023) improve that teacher, and what does
it cost in LLM calls, tokens and wall-clock time compared with a non-LLM exploration
bonus and with a hand-written oracle teacher?

## 2. Goals and non-goals

### Goals
1. An installable, typed Python package (`rl_lab`) with one CLI: `train`, `eval`,
   `sweep`, `report`, `export`.
2. Six methods behind one training loop, selected by YAML config:
   PPO; PPO + count-based bonus; PPO + RND bonus; PPO + LLM teacher;
   PPO + LLM teacher + Reflexion; PPO + oracle teacher.
3. The LLM teacher and the Reflexion module are **plug-ins**: switching them on or
   off is a config change, and the final student is always evaluated with the teacher off.
4. An LLM gateway with pluggable backends (Ollama, OpenAI-compatible, Anthropic), a
   persistent SQLite response cache, retries, timeouts, rate limiting, structured-output
   validation with fallback, and per-run accounting (calls, tokens, latency, cache-hit
   rate, cost).
5. Real experiments: all five DoorKey variants × ≥5 seeds for the main methods, plus
   ablations (distillation schedule, LLM size, memory size, cache on/off).
6. Statistics that hold up with few seeds: interquartile mean (IQM) with 95% stratified
   bootstrap confidence intervals. All figures and tables come from one `report` command
   reading raw results.
7. Reproducibility: deterministic seeding, checkpoint/resume, a results registry whose
   manifests record git SHA, config hash, seed and hardware.
8. A paper-style technical report (LaTeX → PDF) and an interactive research site that
   runs the trained policies in the browser.

### Non-goals
- Beating published MiniGrid state of the art, or tuning PPO per method. All methods share
  one PPO configuration; only the plug-in changes.
- Fine-tuning LLMs. The LLM is used as-is.
- Distributed training across machines. One workstation with one consumer GPU, shared
  with the LLM, is the target; the runner parallelises across runs, not inside a run.
- A general-purpose RL library. Only what the six methods need is built.
- Environments outside the DoorKey family.

## 3. Background and current state

| Area | Today (`ppo` branch) | Problem |
|---|---|---|
| Code layout | Scripts at repo root importing `algos/`, `env/`, `utils/` copied from LLM4Teach | Not installable, no types, no tests, hard-coded CUDA assert |
| Trainer | `ppo_better_train.py`: correct PPO + GAE, 8 envs, single seed | One seed, no config files, no resume, no eval protocol beyond 10 episodes |
| Teacher | `algos/ppo.py` has a kickstarting loss; `utils/symbolic_parser.py` validates plans | No planner, no option policies, no LLM client — the loss is never fed |
| Reflexion | Absent | — |
| Results | One run per env, PNGs + CSV | No CIs, single seed, no manifest of what produced them |
| License | None in repo; code derived from LLM4Teach (Apache-2.0) | Attribution obligations unmet |

Audit notes (run on 2026-12-11, torch 2.15 CPU, gymnasium 1.4.0, minigrid 3.3.0):
- `python gae.py` self-checks pass.
- `python ppo_better_train.py --smoke` fails on any machine without CUDA (`assert torch.cuda.is_available()`).
- Raw env throughput: ~17–20k steps/s single-threaded (random actions).
- The LLM4Teach CNN (3 conv layers, no pooling, 64×H×W embedding) costs 72–134 ms per
  512-sample forward+backward on one CPU thread for 8×8–10×10 grids; adding one 2×2
  max-pool cuts that to 30–51 ms (measured with `bench/model_throughput.py`).

Upstream: [ZJLAB-AMMI/LLM4Teach](https://github.com/ZJLAB-AMMI/LLM4Teach), Apache-2.0.
The environments (`HistoricalObsEnv`, `DoorKeyEnv`, `LavaDoorKeyEnv`,
`ColoredDoorKeyEnv`) and the CNN design are derived from it; the planner, option
policies, gateway, Reflexion, runner and statistics are new code.

## 4. Proposed design

### 4.1 System context

```mermaid
flowchart LR
  subgraph WS[Workstation]
    CLI[rl-lab CLI] --> Runner[Sweep runner<br/>process pool]
    Runner --> W1[Worker: train/eval run]
    W1 --> Env[DoorKey vector env]
    W1 --> PPO[PPO learner]
    W1 --> Teacher[Teacher plug-in]
    W1 --> Refl[Reflexion plug-in]
    Teacher --> GW[LLM gateway]
    Refl --> GW
    GW --> Cache[(SQLite cache<br/>WAL)]
    GW --> Ollama[Ollama server<br/>GPU]
    W1 --> RunDir[(Run dir:<br/>manifest, metrics.parquet,<br/>events.jsonl, ckpt)]
    CLI --> Report[report] --> RunDir
    Report --> Out[(results/: parquet, CSV,<br/>figures, tables)]
    CLI --> Export[export] --> Onnx[(site/public: ONNX,<br/>episodes JSON)]
  end
  GW -. optional .-> Remote[OpenAI-compatible /<br/>Anthropic API]
  Out --> Paper[paper/ LaTeX → PDF]
  Onnx --> Site[Research site<br/>Vite + TS + onnxruntime-web]
  Site --> Vercel[(Vercel static hosting)]
```

**Boundaries.**
- *Inside the package:* environments, learner, plug-ins, gateway, runner, registry,
  statistics, export. Pure Python; no network except through the gateway.
- *Outside, trusted:* the local filesystem (runs, cache), the Ollama process.
- *Outside, untrusted:* every LLM response (validated before use, never executed),
  remote LLM APIs (credentials from environment variables only).
- *Site:* static files only. It never calls an LLM; it replays recorded plans and
  reflections and runs exported policies locally.

### 4.2 Package layout

```
src/rl_lab/
  cli.py                 # train | eval | sweep | report | export | replay | ...
  config.py              # pydantic models; YAML loading with includes; config hash
  seeding.py             # SeedSequence-based seeding of numpy/torch/envs
  envs/                  # LLM4Teach env family (modified, Apache-2.0) + registration
    historical.py        #   HistoricalObsEnv (3×3 view + persistent seen-mask)
    doorkey.py           #   the DoorKey, LavaDoorKey and ColoredDoorKey classes
    registry.py          #   the five variant ids
    vector.py            #   SyncVectorEnv(SAME_STEP) + image extraction + episode stats
    symbolic.py          #   obs grid → SymbolicState (objects seen, carrying, agent pose)
  agent/
    model.py             # ActorCritic CNN
    gae.py ppo.py        # GAE and the clipped PPO update (rollouts: train/trainer.py)
  explore/
    count.py rnd.py      # intrinsic-reward plug-ins
  teacher/
    base.py build.py     # plug-in interface; config → teacher
    grammar.py           # plan grammar (from utils/symbolic_parser.py, rewritten, typed)
    describe.py          # SymbolicState → text ("Agent sees <key>, holds <nothing>.")
    planners.py          # LLMPlanner, OraclePlanner → PlanDistribution
    options.py           # option policies (BFS over (x, y, dir)) → primitive action
    teacher.py           # Teacher: obs → action distribution π_T(·|s)
    distill.py           # KL loss + coefficient schedules
    replay.py            # re-drive a finished run's planner from its event log
  reflexion/
    memory.py            # bounded, deduplicated lesson memory
    reflector.py         # failed-episode summary → lesson (via gateway)
  llm/
    gateway.py           # retries, timeouts, rate limit, validation, fallback, accounting, cost
    cache.py             # SQLite (WAL) response cache
    replay.py            # replay table: the committed runs' answers, no live model
    backends/            # base.py ollama.py openai_compat.py anthropic_api.py scripted.py
  train/
    trainer.py           # the one training loop
    evaluate.py          # teacher-off evaluation on fixed held-out seeds
    checkpoint.py        # atomic save/load incl. RNG + env state
  runner/
    sweep.py             # expands sweep YAML → run specs; ProcessPool; resumable
    memory.py            # memory-aware admission of runs (RAM and commit headroom)
    registry.py          # manifests, hardware probe
  report/
    collect.py           # copy finished runs into results/ → registry parquet/CSV
    stats.py             # IQM, stratified bootstrap CIs, steps-to-threshold
    figures.py tables.py build.py
    paper.py site.py     # numbers for the LaTeX report and the site
    repro.py             # reruns compared with the runs they repeat
  export/
    cli.py               # rl-lab export
    onnx.py              # policy → ONNX (+ parity check with onnxruntime)
    episodes.py          # recorded layouts, actions, plans, reflections for the site
configs/                 # base.yaml, methods/, sweeps/ (variants are selected with --env)
bench/                   # throughput micro-benchmarks behind ADR-0010
legacy/                  # original ppo-branch scripts + results, unchanged, runnable
results/                 # committed: registry, per-run manifests/metrics, figures, tables
paper/                   # LaTeX source + built PDF
site/                    # research site (Vite + TypeScript)
```

### 4.3 Environments

The five variants (ids unchanged from the baseline so results stay comparable):

| Short name | Gym id | Room | Steps cap | What is hard |
|---|---|---|---|---|
| `simple` | `MiniGrid-SimpleDoorKey-Min5-Max10-View3` | 5–10 | 150 | finding key and door with a 3×3 view |
| `lava` | `MiniGrid-LavaDoorKey-Min5-Max10-View3` | 5–10 | 150 | one lava tile ends the episode with 0 reward |
| `colored` | `MiniGrid-ColoredDoorKey-Min5-Max10-View3` | 5–10 | 150 | two keys; only the blue one opens the blue door |
| `8x8` | `MiniGrid-SimpleDoorKey-Min8-Max8-View3` | 8 | 150 | fixed larger room |
| `12-14` | `MiniGrid-SimpleDoorKey-Min12-Max14-View3` | 12–14 | 196 | larger room, longer horizon |

Observation: `(W, H, 4)` uint8 = MiniGrid `(object, colour, state)` encoding of every
tile the agent has seen so far (unseen = 0) plus an agent-direction channel (4 = no
agent). Actions: MiniGrid's 7 discrete actions. Reward: `1 − 0.9·t/T` on opening the
door, else 0.

Vectorisation: `gymnasium.vector.SyncVectorEnv` with `AutoresetMode.SAME_STEP`, so the
true final observation is available for bootstrapping on truncation (`info["final_obs"]`).
Parallelism comes from running many runs at once (§4.8), not from sub-processes inside a
run; this keeps one run on one core and makes runs bit-reproducible.

### 4.4 Learner

One PPO implementation for all methods (CleanRL-style, verified against a reference
GAE in tests):

| Setting | Value | Source |
|---|---|---|
| envs × rollout | 16 × 128 = 2,048 steps/update | standard MiniGrid PPO |
| γ, λ | 0.99, 0.95 | baseline |
| clip ε, value clip | 0.2, 0.2 | baseline |
| epochs × minibatches | 4 × 8 (256) | torch-ac / rl-starter-files (ADR-0011) |
| Adam lr, eps | 1e-3, 1e-5 | torch-ac / rl-starter-files (ADR-0011) |
| entropy coef | 0.01 | standard |
| value coef, grad clip | 0.5, 0.5 | baseline |
| advantage norm | per minibatch | CleanRL |

Network: LLM4Teach's CNN (conv 16→32→64, 3×3, ReLU) with one 2×2 max-pool after the
second conv, then separate actor and critic MLPs (128 hidden). Input channels are
scaled to [0, 1] by their maximum code. Rationale and measurements: ADR-0010.

Loss per minibatch:

```
L = L_clip + c_v · L_value − c_ent · H(π_θ) + λ(t) · KL(π_T ‖ π_θ)
```

The last term exists only when a teacher plug-in is active. `π_T` is stored in the
rollout buffer at collection time (the teacher is a fixed function of the observation
during an update, so it is not recomputed).

**Exploration-bonus plug-ins (non-LLM baselines).** Both add an intrinsic reward
`r_int` to the extrinsic reward before GAE; neither is used at evaluation.
- *Count-based:* `r_int = β / √N(k)` with `k = (agent x, y, dir, carried object code,
  door-open flag)` counted globally over training (hash table), `β = 0.01`.
- *RND:* a fixed random CNN target and a trained predictor (same conv trunk as the
  policy, 64-d output); `r_int = β · ‖f̂(s) − f(s)‖² / σ_running`, `β = 0.01`, predictor
  trained on 25% of each batch (Burda et al. 2019). Intrinsic returns are not
  bootstrapped across episode ends, for simplicity and comparability with the count bonus.

### 4.5 Teacher plug-in (LLM4Teach)

```mermaid
sequenceDiagram
  participant E as Env obs (W×H×4)
  participant S as symbolic.py
  participant D as describe.py
  participant P as Planner (LLM or oracle)
  participant G as Gateway
  participant O as Option policies
  participant T as Teacher
  E->>S: grid
  S->>D: SymbolicState(seen keys/doors+colours, carrying, pose)
  D->>P: "Agent sees <blue key>, <red key>, <blue door>, holds <nothing>."
  alt description seen before in this run (plan table hit)
    P-->>T: PlanDistribution (cached in run)
  else new description
    P->>G: n=4 samples, JSON schema {"plan": [steps]}
    G-->>P: responses (validated by grammar) or fallback ["explore"]
    P-->>T: PlanDistribution {plan_i: freq_i}
  end
  T->>O: for each plan: first unfinished option → primitive action
  O-->>T: action per plan
  T-->>E: π_T(a|s) = (1−ε)·Σ freq_i·onehot(a_i) + ε/|A|
```

1. **Symbolic state.** From the observation grid alone (no privileged env state):
   positions and colours of every seen key and door, the carried object (the tile
   under the agent in the historical grid), seen lava tiles, agent position and
   direction.
2. **Description.** LLM4Teach's format: `Agent sees <obj>, <obj>, holds <obj>.`
   Colours are included for `colored` (where they matter) and omitted elsewhere,
   as in the paper.
3. **Planner.** `LLMPlanner` sends a system prompt (task rules, the option vocabulary,
   one worked example, Reflexion lessons when enabled) and the description; it asks for
   JSON `{"plan": ["go to <key>", "pick up <key>", ...]}` (Ollama/OpenAI JSON-schema
   mode; Anthropic tool-use). It draws `n_samples` (default 4, temperature 0.7) and
   turns the validated plans into an empirical distribution, which is LLM4Teach's "soft"
   teacher. The plan table is keyed by `(description, memory_version)` for the run, so
   the LLM is asked again only when the agent reaches a new symbolic situation or the
   Reflexion memory changes. `OraclePlanner` maps the same `SymbolicState` to the
   correct plan with hand-written rules (upper bound; zero LLM calls).
4. **Grammar.** `explore | go to <o> | pick up <o> | open <o> | drop <o>` over a fixed
   object whitelist (`key`, `door`, optional colour). Anything else is rejected; LLM
   output is parsed as data, never evaluated (upstream used `eval`).
5. **Option policies.** Deterministic, using only the observation:
   - `go to <o>`: shortest path in `(x, y, dir)` space (actions left/right/forward)
     to a cell adjacent to `<o>`, ending facing it. Walls, closed doors, keys and lava
     are not walkable.
   - `pick up <o>` / `open <o>`: if facing `<o>`, `pickup` / `toggle`; otherwise behave
     as `go to <o>`.
   - `drop <o>`: if carrying `<o>` and the front tile is empty, `drop`; otherwise turn
     to a free front tile.
   - `explore`: shortest path to the nearest pose whose view would reveal at least one
     unseen tile.
   - Completion (stateless, evaluated every step): `go to` done when adjacent and facing;
     `pick up` done when carrying; `open` done when the door is open; `drop` done when not
     carrying; `explore` done once any later step's object is known. The teacher runs the
     first unfinished step. If a step refers to an object that has not been seen, that
     step falls back to `explore`.
6. **Distribution.** Mixing with ε = 0.01 uniform keeps the KL finite.
7. **Schedules.** `λ(t)`: `linear` (1.0 → 0 by 50% of training, default), `exponential`
   (geometric 1.0 → 0.01 over the same horizon, then 0), `constant` (1.0), and `adaptive` (LLM4Teach-style: decay
   faster when recent train success is high). The teacher is consulted only while
   `λ(t) > 0`; after that the run is plain PPO, which also stops LLM calls.

### 4.6 Reflexion plug-in

- **Trigger.** After an episode ends without success (lava, wrong door, timeout).
  To bound cost, at most one reflection per `reflect_every` updates (default 5) and at
  most `max_reflections` per run (default 60); the most recent failed episode in the
  window is used.
- **Episode summary.** Compact and symbolic so similar failures produce identical
  prompts (and therefore cache hits): the sequence of distinct descriptions, the most
  likely teacher plan at each, notable events (`picked up red key`, `toggled locked
  door while holding red key`, `stepped into lava`, `time ran out`) and the outcome.
- **Reflector.** LLM returns JSON `{"lesson": "<≤30 words>"}`; validated for length and
  vocabulary; invalid → no lesson (counted).
- **Memory.** Capacity `K` (default 4). A new lesson whose normalised token-set Jaccard
  similarity with an existing lesson is ≥ 0.6 counts as a duplicate and refreshes that
  lesson's recency instead of being added; when full, the least-recently-confirmed lesson
  is evicted. `memory_version` increments only when the stored set changes.
- **Injection.** Lessons are listed under "Lessons from earlier attempts" in the
  planner's system prompt. Off switch: `reflexion.enabled: false`.

### 4.7 LLM gateway

```
request(prompt, model, params, schema, sample_idx)
  → key = sha256(canonical JSON of backend, model, messages, params, schema, sample_idx)
  → cache hit?  return (counted as hit, zero cost)
  → rate limiter (token bucket, per backend)
  → backend call with timeout; retry on timeout/5xx/429 (exponential backoff + jitter,
    honours Retry-After), max 4 attempts
  → validate: JSON parse → schema → domain validator (plan grammar / lesson rules)
      invalid → re-ask (counts as a call) up to 2 times → fallback value (counted)
  → write cache (only valid responses) → accounting
```

- **Backends:** `ollama` (`/api/chat`, `format` = JSON schema, `options.seed`),
  `openai` (any OpenAI-compatible `/v1/chat/completions` with `response_format`
  json_schema), `anthropic` (Messages API, forced tool call), `scripted` (deterministic
  test double). Keys come from `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`; never logged,
  never cached.
- **Cache:** SQLite in WAL mode with `busy_timeout`, safe for 10 concurrent worker
  processes. `sample_idx` is part of the key so the n samples for one prompt are distinct
  and reproducible. `cache.mode: readwrite | off | replay` (off = always call the
  backend; the in-run plan table still applies, because that is part of the algorithm;
  replay = answer only from the committed replay table, `results/llm/replay.jsonl.gz`,
  and fail on a request it does not hold, ADR-0004).
- **Accounting** (per run, written to `llm_accounting.json` and as columns in
  `metrics.parquet`): calls, backend calls, cache hits, hit rate, prompt/completion
  tokens, latency p50/p95, retries, validation failures, fallbacks, cost (USD, from the
  `llm.price_in_per_mtok` / `price_out_per_mtok` config fields; local Ollama = $0).

### 4.8 Experiment runner and results registry

- **Sweep file** (`configs/sweeps/*.yaml`): a base config plus a grid
  (`methods × envs × seeds`, and override lists for ablations). The runner expands it
  into run specs; `run_id = <sweep>/<method>/<env>/s<seed>[_<ablation>]`.
- **Execution:** `concurrent.futures.ProcessPoolExecutor(max_workers=N, spawn)`;
  each worker sets `torch.set_num_threads(1)`. LLM-using runs share the single Ollama
  server; a per-sweep semaphore limits concurrent LLM runs (default 4) so GPU queueing
  does not stall CPU-bound runs.
- **Resumability:** each run writes `manifest.json` with `status` ∈ {running,
  completed, failed}. Re-running a sweep skips completed runs and resumes running/failed
  ones from `checkpoints/latest.pt` (written atomically every 25 updates: model,
  optimiser, RNG states, pickled vector env, teacher plan table, Reflexion memory,
  metrics so far). A resumed run reproduces the uninterrupted run exactly (tested).
- **Run directory** (`$RL_LAB_RUNS`, default `runs/` under the working directory; it is
  git-ignored): `manifest.json`, `config.yaml` (resolved), `metrics.parquet`,
  `eval_final.json`, `llm_accounting.json`, `events.jsonl` (plans, reflections, memory
  changes), `checkpoints/`.
- **Portable configs:** `config.yaml` records no machine paths. The LLM response cache
  (`llm.cache.path`) stays unset unless a config or `--set` names it; the run then opens
  `$RL_LAB_CACHE`, else `llm_cache.sqlite` in the working directory, and records `null`.
  Runs trained before 1.0.1 recorded the resolved, absolute cache path of the training
  machine; those committed `config.yaml` files are left as they are, as raw evidence. The
  cache path is not part of the config hash, so the two forms hash the same.
- **Manifest:** run id, method, env, seed, config hash (sha256 of canonical resolved
  config), git SHA + dirty flag, package version, start/end time, wall-clock, status,
  hardware (CPU model, logical cores, RAM, GPU name, OS, Python, torch, gymnasium,
  minigrid versions), LLM backend/model.
- **Registry:** `rl-lab report --collect` copies manifests, metrics and final evals into
  `results/runs/<run_id>/` (small files only) and writes `results/registry.parquet` +
  `results/registry.csv` (one row per run). Checkpoints stay out of git; the policies
  used by the site are exported to ONNX and committed under `site/public/models/`.

### 4.9 Evaluation and statistics

- **During training:** every 10 updates (~20k steps), 32 episodes on fixed held-out seeds
  (`10_000_000 + i`), teacher off, stochastic actions.
- **Final:** 256 held-out episodes, teacher off, stochastic and greedy.
- **Metrics:** final eval success (teacher off); success curve vs env steps;
  steps to reach 50% and 80% eval success (censored at the budget when never reached,
  with the fraction of seeds that reached it); LLM calls and tokens per 1k env steps;
  wall-clock per run; cache-hit rate.
- **Aggregation:** IQM across seeds (and across seeds × envs for the overall score),
  with 95% percentile CIs from 2,000 stratified bootstrap resamples (resampling seeds
  within each env), following Agarwal et al. 2021 ("rliable"). Implemented in
  `report/stats.py` and checked against a direct NumPy reference in tests.
- **`rl-lab report`** regenerates every figure (PDF+SVG+PNG) and table (CSV + LaTeX +
  Markdown + JSON for the site) from `results/`. Nothing in the README, paper or site is
  typed in by hand.

### 4.10 Export and research site

- `rl-lab export onnx` writes each selected policy as ONNX (opset 17, input
  `obs: float32[1,W,H,4]` → `logits: float32[1,7]`, `value`), and checks
  `max |logit_torch − logit_ort| < 1e-4` on recorded observations.
- `rl-lab export episodes` records, for a fixed set of layouts: the initial grid, agent
  pose, the action sequence of each method's policy, the teacher's plan at each step, and
  the Reflexion memory/lessons, as JSON.
- Site (`site/`): Vite + TypeScript, no framework runtime beyond what the interactive
  pieces need. A TypeScript port of the DoorKey dynamics and historical observation
  encoding feeds `onnxruntime-web` (WASM). The three policies (PPO, Teacher,
  Teacher+Reflexion) run side by side on the same layout; a timeline shows the recorded
  plans and reflections in sync. Learning curves, ablation tables and the PDF come from
  `results/`. Parity: a Vitest suite replays the recorded Python episodes through the TS
  env and asserts identical observations, rewards and termination at every step.

## 5. Alternatives considered

| Decision | Chosen | Rejected and why |
|---|---|---|
| How the LLM helps | Plan over options → teacher distribution → KL distillation (LLM4Teach) | **LLM picks primitive actions**: one LLM call per step (~10⁶ calls per run), slow and unreliable at spatial reasoning. **LLM-written reward shaping**: changes the objective, can be gamed, harder to turn off cleanly. **LLM-written code policy**: brittle, executes untrusted code. (ADR-0002) |
| How the student uses the teacher | Annealed KL(π_T‖π_θ) added to PPO | **Teacher acts (DAgger / action replacement)**: off-policy data breaks PPO's ratio; **reward bonus for agreeing**: biases returns; **constant kickstarting**: student never becomes independent (kept as ablation). (ADR-0003) |
| Non-LLM baseline | Count-based and RND bonuses | Only one would leave the question "is the LLM better than a cheap exploration trick?" half answered; both are cheap to run. |
| Caching | Persistent SQLite keyed on full request + sample index | **No cache**: expensive and non-reproducible. **Redis**: extra service for a single-machine workload. **In-memory only**: lost between runs and processes. (ADR-0004) |
| Parallelism | Process pool across runs, 1 CPU thread each; the network on the GPU, every random draw on the CPU; concurrency bounded by memory | **Ray**: heavy dependency for one machine. **CPU-only PPO** (the first choice): measured slower than the GPU for this network once the pooling layer was in (ADR-0005, revised). **AsyncVectorEnv**: inter-process overhead per step and non-deterministic scheduling. (ADR-0005) |
| Statistics | IQM + stratified bootstrap CIs | **Mean ± std**: dominated by outlier seeds with 5 seeds. **Median**: high variance with 5 seeds. (ADR-0006) |
| Memory dedup | Token-set Jaccard | **Embedding similarity**: needs an embedding model and GPU time for marginal gain on ≤30-word lessons. **Exact match**: LLM paraphrases defeat it. (ADR-0007) |
| Site runtime | ONNX + TS env port in the browser | **Pre-rendered videos**: not interactive, can't try new layouts. **Pyodide**: 10+ MB download, slow start, fails LCP budget. (ADR-0008) |
| Results store | Parquet/CSV + JSON manifests in git | **MLflow / W&B**: external service, results not reviewable in the repo, account needed. (ADR-0009) |

## 6. Failure modes and mitigations

| Failure | Detection | Behaviour |
|---|---|---|
| Ollama down / slow | connect error, timeout (default 60 s) | retry ×4 with backoff; then fallback plan `["explore"]` for that description, counted as `fallbacks`; run continues. If >50% of planner requests fall back, the run is marked `degraded` in its manifest and excluded from headline results. |
| Malformed / off-grammar LLM output | JSON parse, schema, grammar validator | re-ask ×2, then fallback; counted as `validation_failures`; never cached. |
| Rate limit (remote API) | HTTP 429 | honour `Retry-After`, token-bucket limiter per backend. |
| Cache contention between workers | `SQLITE_BUSY` | WAL + `busy_timeout=30s`; on corruption the cache is quarantined (renamed) and recreated, logged. |
| Worker crash / machine restart | manifest `status=running` with stale heartbeat | `rl-lab sweep` resumes from the last checkpoint. |
| Partial checkpoint write | — | write to temp file, `fsync`, atomic rename. |
| NaN/Inf in loss | checked each update | run stops with `status=failed`, last good checkpoint kept, error in manifest. |
| Disk full | `OSError` | runs and the cache live under `$RL_LAB_RUNS` and `$RL_LAB_CACHE`, which can point at any disk; only compact results are committed. |
| Teacher references unseen object | option lookup fails | that step degrades to `explore` (by design, not an error). |
| Teacher dominates (student copies teacher, never learns alone) | teacher-off eval during training | λ anneals to 0; headline metrics are teacher-off only. |
| Non-determinism | resume-equality and same-seed tests | single-thread torch, `use_deterministic_algorithms`, seeded envs; LLM nondeterminism removed by the cache (cache-off ablation measures it). |

## 7. Performance budgets

| Budget | Target | How checked |
|---|---|---|
| Vector env step (16 envs, random actions, one thread) | ≥ 4k steps/s (measured 10.0k–20.7k on the training machine) | `tests/test_perf.py` (`make test-perf`, run in CI) |
| Rollout collection, one thread | PPO ≥ 2k steps/s, oracle teacher ≥ 1.2k steps/s | `tests/test_perf.py` |
| PPO training, no teacher, 10×10 | ≥ 1,000 env steps/s per worker (1 thread) | logged per run (`sps` column) |
| Teacher overhead (oracle) | ≤ 35% slower than PPO | compared from run logs |
| LLM calls (cache cold) | ≤ 5 backend calls per 1k env steps for the LLM teacher | accounting |
| Planner latency, qwen2.5:7b on the study's GPU | p95 ≤ 3 s per call | accounting |
| Worker memory | ≤ 1.8 GiB peak RSS per run with the network on CUDA, ≤ 1.0 GiB on the CPU (revised, see below) | the trainer samples RSS into `metrics.parquet` (`rss_mb`, MiB) |
| Full sweep wall-clock | ≤ 24 h on the workstation | runner summary |

The first version of this table set ≤ 1.0 GB RSS per worker, for CPU-only training. After
ADR-0005 moved the network to the GPU, 267 of the 275 committed runs peaked above 1 GiB
(median 1,633 MiB, maximum 1,671 MiB; the 8 below it are PPO baselines on SimpleDoorKey and
LavaDoorKey, at 432–924 MiB). The extra memory is the CUDA runtime and the cuBLAS/cuDNN
kernels every CUDA process maps: on the training machine a process holds 493 MiB after
importing torch and 884 MiB after one forward and backward pass on the GPU, before any
environment or rollout state. The same runs replayed on the CPU peak at 418–433 MiB
(`results/repro/`). The budget is therefore 1.8 GiB per CUDA run (the measured maximum plus
10%) and stays 1.0 GiB for CPU runs; the sweep's memory-aware admission (`runner/memory.py`)
plans with the CUDA figure.
| Site | LCP < 2.5 s, Lighthouse ≥ 95 all categories, JS ≤ 250 kB gz excluding ORT WASM, policy step ≤ 5 ms | Lighthouse CI, Playwright |

## 8. Threat model

Assets: LLM API keys, the integrity of reported results, users' browsers visiting the site.

| Threat | Mitigation |
|---|---|
| API key leakage | keys only from env vars; never written to configs, manifests, cache, logs or events; `.env*` git-ignored; gitleaks in CI. |
| Malicious/garbled LLM output | treated as data: JSON-parsed, grammar-checked, length-limited; no `eval`/`exec` anywhere (upstream's `eval(plans)` removed). |
| Prompt injection | prompts are built only from env-generated symbols and our own lesson text; lessons are length-limited and validated before re-injection. |
| Unsafe deserialisation | `yaml.safe_load`; model weights loaded with `torch.load(weights_only=True)`; pickled env state is only read from the run's own checkpoint directory (documented: never load checkpoints from untrusted sources). |
| Results tampering / cherry-picking | every reported number is produced by `report` from committed raw results whose manifests carry git SHA + config hash; failed/degraded runs are listed, not hidden. |
| Supply chain | `uv.lock` / `package-lock.json` committed; `pip-audit` and `npm audit` in CI; Dependabot. |
| Site | static only; strict CSP (`default-src 'self'`, `wasm-unsafe-eval` for ORT), no third-party scripts or trackers. |

## 9. Observability

- Console: one line per update (steps, sps, train/eval success, λ, LLM calls, hit rate).
- `metrics.parquet`: per update — env steps, wall time, sps, train success/return/length,
  eval success (when evaluated), losses (policy, value, entropy, KL), λ, intrinsic reward
  mean, cumulative LLM accounting, RSS.
- `events.jsonl`: planner queries (description, prompt hash, plans, frequencies, cache
  hit, latency), reflections (summary, lesson, accepted/duplicate/evicted), memory versions.
- Sweep: `rl-lab sweep --status` prints counts by status and ETA; the runner writes
  `sweep_status.json`.

## 10. Testing strategy

| Level | What |
|---|---|
| Unit | GAE vs a direct O(T²) reference sum (random rollouts incl. termination/truncation); PPO clipped loss vs hand-computed values and gradient sign; KL loss and schedules; grammar (Hypothesis property tests: generated valid plans always parse and round-trip; arbitrary text never raises); symbolic extraction and descriptions on hand-built grids; option policies (BFS optimal on hand-built grids; never walks into lava); oracle teacher solves 100% of 200 seeded episodes per variant when it acts directly; memory (bounded, dedup, LRU, version semantics); gateway (scripted backend: retries, timeout, 429/Retry-After, validation fallback, accounting); cache (key sensitivity to every field, hit/miss, multi-process writes, corruption recovery); stats (IQM, bootstrap CI vs NumPy reference); config validation (unknown keys rejected). |
| Determinism | same seed → identical first 2,000 steps of observations/actions; train k updates → checkpoint → resume equals uninterrupted run bit-for-bit. |
| Integration | CLI `train` 2 updates for every method with the scripted backend; `sweep` resume after a killed worker; `report` on fixture results; ONNX export parity. |
| CI | GitHub Actions: ruff, mypy (strict on `src/rl_lab`), pytest (CPU), a smoke sweep (3 methods × 1 env × 1 seed × 4 updates), report on fixtures, Docker build, site build + Vitest parity + Playwright + Lighthouse CI. |
| Live LLM | `make test-ollama` (`pytest -m ollama`) runs a planner and a reflector round trip against a live Ollama server; it needs the server, so CI does not run it. |
| Slow | `make test-slow` (`pytest -m slow`) runs the README quick start and checks the success rate the README states; not run in CI (about 4 minutes). |

## 11. Release strategy

- `main` is the default branch (the old `ppo` branch is kept unchanged). All changes land
  by pull request with CI green, squash-merged, conventional commits.
- SemVer for the package; `CHANGELOG.md` (Keep a Changelog). `v1.0.0` is the first
  release with full results: a tagged GitHub release with the report PDF attached. The
  results themselves are not a release asset; they are committed under `results/` at the
  tagged commit.
- Results are versioned by sweep name; each run's manifest pins git SHA and config hash,
  so any figure can be traced to the code that produced it.
- Site: Vercel builds from `main` (production) and from PRs (previews).
- Docker image built in CI for reproducibility (`make docker-smoke`).

## 12. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| PPO stays at 0% on every variant within budget | Expected for some variants; it is the finding | Report as-is; steps-to-threshold is censored, not dropped. |
| LLM teacher no better than the oracle-free baselines | Headline claim weaker | Report honestly; the oracle and LLM-size ablations show whether the planner or the distillation is the bottleneck. |
| Reflexion makes no difference with a 7B planner that is already correct | Expected | LLM-size × Reflexion ablation shows where it matters; reported as measured. |
| GPU queueing stalls LLM runs | Longer wall-clock | LLM-run semaphore; cache warms after the first seed. |
| Compute too small for 5 seeds everywhere | Fewer seeds | Minimum 3 seeds, stated in README and report. |

## 13. Cost and timeline

- Compute: one workstation with one consumer GPU (the exact machine is in the README,
  "Exact environment and GPU"). Estimated sweep:
  ~150 main runs + ~40 ablation runs at 1–2M steps each ≈ 6–10 h wall-clock with 10
  workers. LLM cost: $0 (local Ollama); token counts are reported so remote-API cost can
  be estimated from the accounting tables.
- Order: package + PPO + tests → launch PPO/count/RND sweeps → teacher + gateway →
  oracle and LLM sweeps → Reflexion → ablations → report → paper → site.

## 14. Exams (how we know it worked)

- Mid-term: oracle teacher reaches ≥ 80% teacher-off success on `simple` within 1M steps
  (validates distillation plumbing independent of the LLM).
- Final: every number in README, paper and site regenerates from `rl-lab report`;
  a fresh clone runs `make test` and the smoke sweep green; the site's parity tests pass.

## References

- Zhou, Z., Hu, B., Zhao, C., Zhang, P., Liu, B. *Large Language Model as a Policy Teacher
  for Training Reinforcement Learning Agents.* IJCAI 2024. Code: ZJLAB-AMMI/LLM4Teach (Apache-2.0).
- Shinn, N., Cassano, F., Berman, E., Gopinath, A., Narasimhan, K., Yao, S. *Reflexion:
  Language Agents with Verbal Reinforcement Learning.* NeurIPS 2023.
- Schulman, J. et al. *Proximal Policy Optimization Algorithms.* 2017.
- Burda, Y. et al. *Exploration by Random Network Distillation.* ICLR 2019.
- Agarwal, R. et al. *Deep Reinforcement Learning at the Edge of the Statistical Precipice.* NeurIPS 2021.
- Chevalier-Boisvert, M. et al. *Minigrid & Miniworld.* NeurIPS 2023 Datasets & Benchmarks.

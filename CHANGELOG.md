# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- The production Lighthouse workflow kept no reports: `upload-artifact` skips hidden
  folders by default, and the reports are written to `site/.lighthouseci/`. The step now
  includes hidden files, so each run's mobile and desktop reports are kept for 30 days.

## [1.0.1] - 2026-12-16

Fixes from an independent review of 1.0.0. The runs, models and results are unchanged;
what changed is how they are reported, reproduced and documented.

### Added
- Lighthouse budgets measured on the production site after every production deployment,
  weekly and on demand (`.github/workflows/lighthouse-production.yml`).
- Replay mode for the LLM teacher: `results/llm/replay.jsonl.gz` holds the 49,928 answers
  the committed runs used, and `rl-lab train|sweep --replay` serves every planner and
  reflector answer from it without a model server, failing loudly on a request it cannot
  answer. `rl-lab replay export|verify` writes the table from the response cache and checks
  it against every committed run. The Docker image includes the table.
- Run manifests record what served the LLM's answers (`llm_provenance`): the Ollama server
  version and the model's digest and quantisation, or the replay table's sha256.
- `results/repro/`: an independent from-scratch rerun and replayed reruns on the training
  environment and on the locked CPU environment, each compared with the committed run.
- README section "Exact environment and GPU": what produced the results (torch
  2.14.1+cu126 on CUDA) and how to install it, since the lock file gives the CPU build.
- Tests behind the `slow`, `perf` and `ollama` markers, which were declared but unused: the
  README quick start reaches its stated success (`make test-slow`), throughput budgets for
  vector-env stepping and PPO and oracle-teacher rollouts (`make test-perf`, also run in
  CI), and live planner and reflector round trips through a local Ollama server
  (`make test-ollama`). Selected without a server, the live tests fail rather than skip.
- README: a screenshot of the research site and a GIF of its demo, both captured from the
  live site with Playwright (`make readme-media`), and a Roadmap of the open questions.
- An end-to-end check that no page is wider than the viewport, on the home page and the 404
  page at 375, 768 and 1440 px.

### Fixed
- The README and the report claimed the LLM-teacher runs reproduce from the configs and
  said a rerun "may change some plans". They do not: the model answers differently when asked
  again (45 of 90 situations in the cache-off runs; 9 of 18 and 0.02 success instead of
  0.04 to 0.18 in an independent rerun). Both now say so and point to `--replay`.
- ADR-0010 said the network was trained on the CPU; the runs trained on the GPU (ADR-0005).
  CONTRIBUTING and the Dockerfile now point to the README's environment section.
- The quick start trained the oracle teacher for 200k steps. `--steps` also shortens the
  teacher's anneal, so the student was on its own after 100k steps and ended near zero
  success. It now trains 400k steps, which ends at 0.90 on a laptop CPU, and the README
  states that result; the study's runs are unchanged.
- Every success rate the README, site and report give samples the student's actions from
  its policy, and none of them said so; the greedy (most likely action) success, recorded in
  every run's final evaluation, was not reported. Every table and figure caption now says
  "sampled", the report builder writes a greedy column and `final_success_greedy`, and the
  report's final-success table has a greedy half. Greedy success is much lower (LLM teacher,
  pooled: 0.30 against 0.75 sampled).
- The site said 64% of the 1,229 reflections "replaced a stored lesson". 681 (55%) evicted
  one and 100 (8%) filled a free slot; together 64% changed the memory. The site, report and
  README now say that.
- Copy: the report's identical-seeds sentence reads "all five seeds on each of the four
  tasks"; the README's bold marks the best score in each column (it had marked the LLM
  teacher's 0.10 on ColoredDoorKey, the worst teacher score); ADR-0008 gives the WASM
  runtime as 14.8 MB and the policy as 1.7 MB (it said about 10 MB and 1 MB); the site
  footer labels the SHAs as training commits.
- On Windows, `rl-lab report` wrote `registry.csv`, the site JSON files and the SVG figures,
  and training wrote its run files and logs, with CRLF line endings. Every text output is
  now LF on every platform, so re-running the report on Windows reproduces the committed
  files byte for byte (in 1.0.0 they differed only in line endings).
- At 375 px the site was 397 px wide: the demo's run label
  (`main/teacher_llm_reflexion/simple/s1`) has no spaces and did not wrap. It now breaks
  anywhere.
- New runs record no machine path in `config.yaml`: `llm.cache.path` stays unset and the
  cache file is resolved when it is opened (`$RL_LAB_CACHE`, else `llm_cache.sqlite`). The
  committed runs keep the absolute path they recorded; the path is not part of the config
  hash, so both forms hash the same.
- `docs/DESIGN.md` described files and settings that do not exist: the package layout now
  matches the code, the run directory defaults to `runs/`, the release section describes
  v1.0.0 (the report PDF), the worker-memory budget is revised to the measured peak (267 of
  275 runs above 1 GiB, at most 1,671 MiB, because of the CUDA runtime), and machine-specific
  details are gone.
- NOTICE named two derived files that do not exist (`envs/lava.py`, `envs/colored.py`) and
  left out others; it now lists every file derived from LLM4Teach, including the network and
  the site's TypeScript ports, and links ADR-0010 under its current name.
- The end-to-end screenshots went to an untracked folder named after a design tool; they now
  go to Playwright's own git-ignored `test-results/`. A design-tool working file
  (`site/PRODUCT.md`) is no longer tracked.

## [1.0.0] - 2026-12-16

First release: the complete study, its raw outputs, the technical report and the research
site at https://rllab.vercel.app.

### Added
- `rl_lab` package (src layout, typed, mypy strict) with the `rl-lab` CLI:
  `train`, `eval`, `sweep`, `report`, `export`.
- Typed DoorKey environment family derived from LLM4Teach (parity-tested against the
  original classes), a picklable vector env and symbolic state extraction.
- PPO with GAE (tested against an O(T²) reference), count-based and RND exploration
  bonuses.
- LLM4Teach-style teacher: grammar-validated plans over options, BFS option policies with
  tie-aware targets, oracle and LLM planners, annealed KL distillation (four schedules).
- Reflexion plug-in: failed-episode summaries, LLM reflector, bounded de-duplicated memory.
- LLM gateway: Ollama, OpenAI-compatible and Anthropic backends, SQLite response cache,
  retries/backoff, rate limiting, validation with fallback, per-run accounting.
- Resumable process-pool sweep runner, run manifests, results registry, IQM + stratified
  bootstrap statistics, figures and tables from one command, ONNX export.
- Design document and ADRs 0001–0011, CI, Dockerfile, Makefile.
- Memory-aware sweep admission: runs start only while free RAM and Windows commit
  headroom stay above configurable floors, with the language model server's footprint
  reserved.
- Results of the full study, committed with their raw outputs: 150 main runs (6 methods ×
  5 tasks × 5 seeds), 50 ablation runs on ColoredDoorKey and 75 learning-rate sensitivity
  runs, with the registry, figures, tables and site data `rl-lab report` builds from them.
- `rl-lab report` also writes the paper's inputs: one LaTeX macro per reported number,
  generated table bodies, probability of improvement, the ColoredDoorKey planner-error
  analysis, Reflexion memory statistics and measured run concurrency.
- Technical report (`paper/report.pdf`, LaTeX sources in `paper/`).
- Research site (`site/`): TypeScript port of the DoorKey family with step parity against
  Python, ONNX Runtime Web replay of the trained policies (PPO, LLM teacher, LLM teacher
  with Reflexion) checked against every recorded greedy episode, a training log of planner
  calls and reflections synced to the replay, interactive learning curves, the method
  diagram, results and ablation tables and the PDF; Playwright and Lighthouse checks in CI.
- Tests that the committed runs are exactly the runs the sweep files define, with matching
  configurations.
- Site findings section: six findings, each with the numbers it rests on and a link to the
  committed file they come from. Page numbers are read from `results/paper/numbers.json`,
  the same values the PDF prints, and a missing value fails the build.
- `site/DESIGN.md` (the site's design system), `robots.txt` and `sitemap.xml` for the
  canonical origin.

### Fixed
- Table captions are LaTeX-escaped ("95%" no longer comments out the rest of the line).
- Figures are byte-stable across report runs (no embedded dates, fixed SVG id salt).
- Report text files are written with LF line endings on every platform.
- The baselines sweep file pins the PPO settings its runs used (lr 2.5e-4, 4 minibatches),
  so it reproduces the committed runs.

### Changed
- The original PPO-only baseline moved unchanged to `legacy/`.
- Shared PPO recipe is the torch-ac / rl-starter-files MiniGrid default (ADR-0011).
- Dependabot no longer proposes updates to the frozen `legacy/requirements.txt`.

[Unreleased]: https://github.com/anonymousz77/RL_Lab/compare/v1.0.1...HEAD
[1.0.1]: https://github.com/anonymousz77/RL_Lab/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/anonymousz77/RL_Lab/releases/tag/v1.0.0

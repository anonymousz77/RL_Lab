# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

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

### Fixed
- Table captions are LaTeX-escaped ("95%" no longer comments out the rest of the line).
- Figures are byte-stable across report runs (no embedded dates, fixed SVG id salt).

### Changed
- The original PPO-only baseline moved unchanged to `legacy/`.
- Shared PPO recipe is the torch-ac / rl-starter-files MiniGrid default (ADR-0011).

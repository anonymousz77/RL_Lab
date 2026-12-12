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

### Changed
- The original PPO-only baseline moved unchanged to `legacy/`.
- Shared PPO recipe is the torch-ac / rl-starter-files MiniGrid default (ADR-0011).

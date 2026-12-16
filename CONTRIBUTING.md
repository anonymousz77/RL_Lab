# Contributing

## Setup
```bash
uv sync            # Python 3.11+, creates .venv with the CPU build of torch
make test          # fast suite (CI also runs make test-perf)
make lint typecheck
```
The committed results were trained with the CUDA build of torch 2.14.1, not the locked CPU
build; to rerun them exactly, follow
[Exact environment and GPU](README.md#exact-environment-and-gpu) in the README, and use
`--replay` for LLM-teacher runs.

## Workflow
- Branch from `main`, open a pull request, keep commits small and use
  [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:` …).
- Before a change to training, the teacher or the gateway, also run `make test-slow` (the
  quick start still learns) and, with Ollama running, `make test-ollama`.
- CI must be green (ruff, mypy strict, pytest, smoke sweep, Docker build, secret scan,
  site build and parity tests) before a squash merge.
- Any change that alters results must not edit numbers by hand: re-run the affected
  sweep, then `make report` regenerates every figure and table.

## Adding a method
1. Implement the plug-in (see `rl_lab.teacher.base.Teacher` or the bonus classes in
   `rl_lab.explore`).
2. Add a config in `configs/methods/` that extends `../base.yaml` and changes only the
   plug-in section.
3. Add it to a sweep file and to `rl_lab.report.figures.METHODS`.
4. Write tests: unit tests for the plug-in and a tiny end-to-end `Trainer` run.

## Design decisions
Significant changes get an ADR in `docs/adr/` (copy `0000-template.md`).

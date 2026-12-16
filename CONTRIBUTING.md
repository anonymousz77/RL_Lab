# Contributing

## Setup
```bash
uv sync            # Python 3.11+, creates .venv (CPU torch; see README for CUDA)
make test          # fast suite (CI also runs make test-perf)
make lint typecheck
```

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

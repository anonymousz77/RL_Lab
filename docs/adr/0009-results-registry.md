# ADR-0009: Results registry as Parquet/CSV + JSON manifests committed to git

- Status: Accepted
- Date: 2026-12-11

## Context
Every reported number must be traceable to a run, its code version and its config,
and reviewable without an account on a third-party service.

## Decision
Each run writes `manifest.json` (git SHA + dirty flag, config hash, seed, hardware,
versions, timings, status), `metrics.parquet`, `eval_final.json` and
`llm_accounting.json`. `rl-lab report --collect` copies these small files into
`results/runs/` and builds `results/registry.parquet` and `results/registry.csv`.
Figures and tables are generated only from these files.

## Alternatives considered
- **MLflow / Weights & Biases.** Rich UIs, but results live outside the repo, need an
  account or a server, and are not diffable in PRs.
- **Commit full run directories.** Includes checkpoints (MBs each × 190 runs); bloats git.
- **CSV only.** Loses dtypes and is slower for the report; CSV is still written for
  people who want to open it in a spreadsheet.

## Consequences
- `results/` is a few MB. Checkpoints are reproducible from configs and kept off-repo.

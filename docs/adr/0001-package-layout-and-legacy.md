# ADR-0001: Installable `src/` package; keep the original baseline under `legacy/`

- Status: Accepted
- Date: 2026-12-11

## Context
The `ppo` branch is a set of scripts that import `algos/`, `env/` and `utils/` (copied
from LLM4Teach) through `sys.path` hacks. It hard-requires CUDA, has no tests, and its
results are the only evidence for the "PPO alone fails" baseline. LLM4Teach is
Apache-2.0, which requires keeping its licence and stating changes.

## Decision
- New code lives in an installable, typed package `src/rl_lab` (uv, hatchling,
  `py.typed`), with mypy `--strict` on the package.
- The original scripts, modules and result folders move unchanged into `legacy/`
  (git mv, history preserved) and stay runnable from there (`cd legacy && python ppo_better_train.py`).
  Their numbers are re-reported as "legacy baseline" next to the new results.
- The environment classes are re-implemented in `rl_lab.envs` from the LLM4Teach
  originals with type hints and the same dynamics; each derived file carries a header
  naming the source file and the change. The repo gains `LICENSE` (Apache-2.0) and
  `NOTICE` crediting LLM4Teach.

## Alternatives considered
- **Edit the scripts in place.** Least churn, but the old results would no longer match
  the code that produced them, and the root stays a flat script folder.
- **Delete the legacy code.** Cleaner tree, but throws away the only reproduction path
  for the committed baseline numbers.
- **Vendor LLM4Teach as a git submodule.** Keeps upstream intact, but upstream mixes
  scripts, globals and `eval`; we would still need typed wrappers, so the submodule adds
  a dependency without removing work.

## Consequences
- Two copies of the env dynamics exist (legacy and package). A test runs both on the
  same seeds and asserts identical observations, so drift is caught.
- Imports are clean (`from rl_lab.envs import make_env`); tests and CI become possible.

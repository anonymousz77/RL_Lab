# ADR-0011: Use the standard MiniGrid PPO recipe (lr 1e-3, 256-sample minibatches)

- Status: Accepted (supersedes the PPO table values in DESIGN.md §4.4 first draft)
- Date: 2026-12-12

## Context
The first full baseline sweep (75 runs, `baselines` sweep) used the legacy branch's PPO
settings: Adam lr 2.5e-4, 4 epochs × 4 minibatches of 512. A pilot with the oracle teacher
under those settings never produced a competent student: the distillation KL stayed near
1.0 nat and teacher-off success was 0.00 after 500k steps, even though the oracle teacher
itself solves SimpleDoorKey 100% of the time when it acts. An offline imitation test showed
the network fits the teacher's actions far better at lr 1e-3 (train accuracy 97% vs 59%
after 3,000 steps).

## Decision
All methods use the torch-ac / rl-starter-files MiniGrid PPO defaults: lr 1e-3, 16 envs ×
128 steps, 4 epochs, minibatches of 256 (8 per update), entropy 0.01, clip 0.2, GAE 0.95.
Measured on SimpleDoorKey seed 1: the oracle-taught student reaches 0.81 teacher-off eval
success at 123k steps and 1.00 at 205k; PPO alone stays below 0.10 over 330k steps.

## Alternatives considered
- **Keep lr 2.5e-4 and tune only the teacher methods.** Gives methods different
  optimisers, so differences could not be attributed to the plug-in.
- **More epochs or a larger distillation weight for teacher methods only.** Same objection.
- **Per-method hyper-parameter search.** Fairer in principle, but multiplies compute by
  the grid size; the chosen values are a published, widely used default rather than a
  value tuned on our results.

## Consequences
- The baseline sweep is re-run under the shared recipe inside the `main` sweep. The
  original lr 2.5e-4 runs are kept and reported as a sensitivity result, not discarded.

# ADR-0006: IQM with stratified bootstrap CIs; steps-to-threshold with censoring

- Status: Accepted
- Date: 2026-12-11

## Context
5 seeds per (method, env). RL outcomes are often bimodal (a seed solves or it does not).
Readers must be able to tell real differences from seed luck.

## Decision
Report the interquartile mean (IQM) of final teacher-off success across seeds, and across
seeds × envs for the aggregate, with 95% percentile intervals from 2,000 stratified
bootstrap resamples (seeds resampled within each env). Sample efficiency is "env steps to
first reach 50% / 80% eval success", censored at the step budget for runs that never get
there, reported with the fraction of seeds that reached it. Implemented in
`rl_lab.report.stats` (NumPy only), validated against a direct reference implementation
in tests.

## Alternatives considered
- **Mean ± standard deviation.** One outlier seed moves the mean a lot with n = 5;
  the std of a bimodal distribution is hard to read.
- **Median.** Robust, but with 5 seeds it is a single seed's value and very noisy.
- **The `rliable` package directly.** Same method; it pulls in `arch`/`seaborn` and has
  lagged NumPy releases. We implement the two functions we need (~60 lines) and test
  them.

## Consequences
- Tables show IQM [low, high]; overlapping intervals are described as "no clear
  difference", not as wins.

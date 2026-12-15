"""Aggregate statistics for few-seed RL results (Agarwal et al., 2021, "rliable" style)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]


def iqm(values: Sequence[float] | FloatArray) -> float:
    """Interquartile mean: drop floor(25%) of samples from each end, average the rest.

    Matches ``scipy.stats.trim_mean(x, 0.25)``, which rliable uses.
    """
    x = np.sort(np.asarray(values, dtype=float).ravel())
    n = x.size
    if n == 0:
        return float("nan")
    cut = int(0.25 * n)
    return float(x[cut : n - cut].mean())


def stratified_bootstrap_ci(
    groups: Mapping[str, Sequence[float]],
    stat: Callable[[FloatArray], float] = iqm,
    reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling runs with replacement within each group.

    ``groups`` maps a stratum (an environment) to its per-seed scores. The statistic is
    computed over all strata pooled, exactly as for the point estimate.
    """
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(v, dtype=float) for v in groups.values() if len(v)]
    if not arrays:
        return float("nan"), float("nan"), float("nan")
    point = stat(np.concatenate(arrays))
    samples = np.empty(reps)
    for r in range(reps):
        draws = [a[rng.integers(0, a.size, a.size)] for a in arrays]
        samples[r] = stat(np.concatenate(draws))
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def _p_greater(x: FloatArray, y: FloatArray) -> float:
    """P(X > Y) for one task: the Mann-Whitney statistic over all run pairs, ties count half."""
    diff = x[:, None] - y[None, :]
    return float(((diff > 0) + 0.5 * (diff == 0)).mean())


def probability_of_improvement(
    x_groups: Mapping[str, Sequence[float]],
    y_groups: Mapping[str, Sequence[float]],
    reps: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Average over tasks of P(X > Y), with a stratified bootstrap percentile CI.

    The probability that a run of X on a task scores higher than a run of Y on the same task
    (Agarwal et al. 2021). Runs of X and Y are resampled independently within each task.
    Only tasks present in both mappings with runs on both sides are used.
    """
    tasks = [t for t in x_groups if t in y_groups and len(x_groups[t]) and len(y_groups[t])]
    if not tasks:
        return float("nan"), float("nan"), float("nan")
    xs = [np.asarray(x_groups[t], dtype=float) for t in tasks]
    ys = [np.asarray(y_groups[t], dtype=float) for t in tasks]
    point = float(np.mean([_p_greater(x, y) for x, y in zip(xs, ys, strict=True)]))
    rng = np.random.default_rng(seed)
    samples = np.empty(reps)
    for r in range(reps):
        samples[r] = np.mean(
            [
                _p_greater(x[rng.integers(0, x.size, x.size)], y[rng.integers(0, y.size, y.size)])
                for x, y in zip(xs, ys, strict=True)
            ]
        )
    lo, hi = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def bootstrap_ci_matrix(
    curves: FloatArray, reps: int = 2000, alpha: float = 0.05, seed: int = 0
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """IQM and CI per column of a (seeds, points) matrix, resampling seeds (vectorised)."""
    rng = np.random.default_rng(seed)
    n = curves.shape[0]
    point = np.array([iqm(curves[:, j]) for j in range(curves.shape[1])])
    idx = rng.integers(0, n, size=(reps, n))
    boot = curves[idx]  # (reps, n, points)
    boot.sort(axis=1)
    cut = int(0.25 * n)
    stats = boot[:, cut : n - cut, :].mean(axis=1)
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=0)
    return point, lo, hi


def steps_to_threshold(metrics: pd.DataFrame, threshold: float) -> float | None:
    """First env step at which teacher-off eval success reached ``threshold`` (None if never)."""
    ev = metrics.dropna(subset=["eval/success"])
    hit = ev[ev["eval/success"] >= threshold]
    if hit.empty:
        return None
    return float(hit["env_steps"].iloc[0])


def format_ci(point: float, lo: float, hi: float, digits: int = 2) -> str:
    if np.isnan(point):
        return "-"
    return f"{point:.{digits}f} [{lo:.{digits}f}, {hi:.{digits}f}]"

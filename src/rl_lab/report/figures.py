"""Static figures (paper + README). Every figure is drawn in a light and a dark theme.

Palette, mark weights and surfaces follow one validated categorical palette; each method
keeps the same colour and marker everywhere, and identity never relies on colour alone
(legend + distinct markers).
"""

from __future__ import annotations

import io
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from rl_lab.report.stats import bootstrap_ci_matrix, iqm, stratified_bootstrap_ci


@dataclass(frozen=True)
class Theme:
    name: str
    surface: str
    text: str
    muted: str
    grid: str
    series: tuple[str, ...]


LIGHT = Theme(
    "light",
    "#fcfcfb",
    "#0b0b0b",
    "#52514e",
    "#e6e5e1",
    ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"),
)
DARK = Theme(
    "dark",
    "#1a1a19",
    "#f0efec",
    "#c3c2b7",
    "#33332f",
    ("#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c"),
)

METHODS: tuple[tuple[str, str], ...] = (
    ("teacher_llm_reflexion", "LLM teacher + Reflexion"),
    ("teacher_llm", "LLM teacher"),
    ("teacher_oracle", "Oracle teacher"),
    ("ppo_rnd", "PPO + RND"),
    ("ppo_count", "PPO + count bonus"),
    ("ppo", "PPO"),
)
MARKERS = ("o", "s", "D", "^", "v", "P")
ENVS: tuple[tuple[str, str], ...] = (
    ("simple", "SimpleDoorKey 5-10"),
    ("lava", "LavaDoorKey 5-10"),
    ("colored", "ColoredDoorKey 5-10"),
    ("8x8", "DoorKey 8x8"),
    ("12-14", "DoorKey 12-14"),
)
METHOD_LABEL = dict(METHODS)
ENV_LABEL = dict(ENVS)


def method_style(method: str, theme: Theme) -> tuple[str, str]:
    i = [m for m, _ in METHODS].index(method)
    return theme.series[i], MARKERS[i]


def _style_axes(ax: Any, theme: Theme) -> None:
    ax.set_facecolor(theme.surface)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.grid)
    ax.tick_params(colors=theme.muted, labelsize=8, length=0)
    ax.grid(True, axis="y", color=theme.grid, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(theme.muted)
    ax.yaxis.label.set_color(theme.muted)
    ax.title.set_color(theme.text)


# Byte-stable output: no creation dates, and SVG element ids from a fixed salt, so the
# figures only change in git when the results do.
matplotlib.rcParams["svg.hashsalt"] = "rl-lab"
STABLE: dict[str, dict[str, Any]] = {
    "png": {"Software": None},
    "svg": {"Date": None},
    "pdf": {"CreationDate": None},
}


def _save(fig: Any, out: Path, stem: str, theme: Theme) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    suffix = "" if theme.name == "light" else "-dark"
    paths = []
    for ext in ("png", "svg") + (("pdf",) if theme.name == "light" else ()):
        p = out / f"{stem}{suffix}.{ext}"
        # Through a byte buffer: saved to a path on Windows, the SVG would get CRLF line endings.
        buf = io.BytesIO()
        fig.savefig(
            buf,
            format=ext,
            dpi=200,
            facecolor=theme.surface,
            bbox_inches="tight",
            metadata=STABLE[ext],
        )
        p.write_bytes(buf.getvalue())
        paths.append(p)
    plt.close(fig)
    return paths


def eval_curves(runs: Path, registry: pd.DataFrame) -> dict[tuple[str, str], pd.DataFrame]:
    """Per (method, env): seeds x eval points matrix of teacher-off success."""
    out: dict[tuple[str, str], pd.DataFrame] = {}
    main = registry[registry["sweep"] == "main"]
    for (method, env), group in main.groupby(["method", "env"]):
        series = []
        for run_id in group["run_id"]:
            m = pd.read_parquet(runs / run_id / "metrics.parquet")
            ev = m.dropna(subset=["eval/success"]).set_index("env_steps")["eval/success"]
            series.append(ev.rename(run_id))
        out[(str(method), str(env))] = pd.concat(series, axis=1).sort_index()
    return out


def plot_learning_curves(
    curves: dict[tuple[str, str], pd.DataFrame],
    out: Path,
    theme: Theme,
    ncols: int | None = None,
    stem: str = "learning_curves",
) -> list[Path]:
    """One panel per env. ``ncols`` wraps the panels into a grid sized for a page (the paper)."""
    envs = [e for e, _ in ENVS if any(k[1] == e for k in curves)]
    cols = ncols or len(envs)
    rows = -(-len(envs) // cols)
    size = (6.5, 2.15 * rows + 0.5) if ncols else (3.1 * len(envs), 2.9)
    fig, axes = plt.subplots(rows, cols, figsize=size, sharey=True, squeeze=False)
    fig.patch.set_facecolor(theme.surface)
    axes_list = axes.ravel()
    for ax in axes_list[len(envs) :]:
        ax.set_visible(False)
    for ax, env in zip(axes_list, envs, strict=False):
        _style_axes(ax, theme)
        for method, label in METHODS:
            frame = curves.get((method, env))
            if frame is None:
                continue
            mat = frame.ffill().to_numpy(dtype=float).T  # (seeds, points)
            point, lo, hi = bootstrap_ci_matrix(mat, reps=1000)
            x = frame.index.to_numpy(dtype=float) / 1e6
            color, marker = method_style(method, theme)
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0)
            ax.plot(x, point, color=color, linewidth=2, label=label)
            ax.plot(
                x[-1],
                point[-1],
                marker=marker,
                color=color,
                markersize=6,
                markeredgecolor=theme.surface,
                markeredgewidth=1.5,
            )
        ax.set_title(ENV_LABEL[env], fontsize=9, loc="left")
        ax.set_xlabel("environment steps (millions)", fontsize=8)
        ax.set_ylim(-0.02, 1.02)
        ax.tick_params(labelsize=7)
    for ax in axes[:, 0]:
        ax.set_ylabel("success, teacher off, sampled (IQM)", fontsize=8)
    handles, labels = axes_list[0].get_legend_handles_labels()
    if ncols and len(envs) < rows * cols:
        # The legend takes the empty last cell of the grid.
        spare = axes_list[-1]
        spare.set_visible(True)
        spare.axis("off")
        leg = spare.legend(handles, labels, loc="center", frameon=False, fontsize=8)
    else:
        leg = fig.legend(
            handles,
            labels,
            loc="lower center",
            ncol=len(labels),
            frameon=False,
            fontsize=8,
            bbox_to_anchor=(0.5, -0.08),
        )
    for text in leg.get_texts():
        text.set_color(theme.text)
    fig.tight_layout()
    return _save(fig, out, stem, theme)


def plot_final(registry: pd.DataFrame, out: Path, theme: Theme) -> list[Path]:
    """Point + 95% CI of final teacher-off success, one row per method, one panel per env."""
    main = registry[registry["sweep"] == "main"]
    envs = [e for e, _ in ENVS if e in set(main["env"])]
    methods = [m for m, _ in METHODS if m in set(main["method"])]
    fig, axes = plt.subplots(
        1,
        len(envs) + 1,
        figsize=(2.3 * (len(envs) + 1), 0.45 * len(methods) + 1.2),
        sharey=True,
        squeeze=False,
    )
    fig.patch.set_facecolor(theme.surface)
    for ax, env in zip(axes[0], [*envs, "all"], strict=True):
        _style_axes(ax, theme)
        ax.grid(True, axis="x", color=theme.grid, linewidth=0.8)
        ax.grid(False, axis="y")
        for row, method in enumerate(methods):
            sub = main[main["method"] == method]
            if env != "all":
                sub = sub[sub["env"] == env]
            groups = {str(e): g["final_success"].tolist() for e, g in sub.groupby("env")}
            point, lo, hi = stratified_bootstrap_ci(groups, iqm, reps=1000)
            color, marker = method_style(method, theme)
            ax.plot([lo, hi], [row, row], color=color, linewidth=2, solid_capstyle="round")
            ax.plot(
                point,
                row,
                marker=marker,
                color=color,
                markersize=7,
                markeredgecolor=theme.surface,
                markeredgewidth=1.5,
            )
        ax.set_xlim(-0.03, 1.03)
        ax.set_title("All envs" if env == "all" else ENV_LABEL[env], fontsize=8, loc="left")
    axes[0, 0].set_yticks(
        range(len(methods)), [METHOD_LABEL[m] for m in methods], color=theme.text, fontsize=8
    )
    axes[0, 0].invert_yaxis()
    fig.supxlabel(
        "final success with the teacher off, actions sampled (IQM, 95% CI)",
        fontsize=8,
        color=theme.muted,
    )
    fig.tight_layout()
    return _save(fig, out, "final_success", theme)


def plot_points(
    rows: Sequence[tuple[str, float, float, float]], out: Path, stem: str, xlabel: str, theme: Theme
) -> list[Path]:
    """Generic labelled point-interval chart (ablations)."""
    fig, ax = plt.subplots(figsize=(6.0, 0.42 * len(rows) + 0.9))
    fig.patch.set_facecolor(theme.surface)
    _style_axes(ax, theme)
    ax.grid(True, axis="x", color=theme.grid, linewidth=0.8)
    ax.grid(False, axis="y")
    color = theme.series[0]
    for i, (_, point, lo, hi) in enumerate(rows):
        ax.plot([lo, hi], [i, i], color=color, linewidth=2, solid_capstyle="round")
        ax.plot(
            point,
            i,
            "o",
            color=color,
            markersize=7,
            markeredgecolor=theme.surface,
            markeredgewidth=1.5,
        )
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], color=theme.text, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel(xlabel, fontsize=8)
    fig.tight_layout()
    return _save(fig, out, stem, theme)

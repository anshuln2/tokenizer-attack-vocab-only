"""Notebook figures for three-source recovery.

Each condition contains paths in (method, seed, update, source) order, with
no initial point. Shares use the unit interval. Each function returns a
matplotlib Figure, ready for display or savefig.
"""

from textwrap import fill

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, NullLocator

from . import METHODS

_INK, _MUTED, _GRID = "#172F43", "#4F6579", "#DBE4EB"
_LAST, _AVERAGE, _LP1 = "#26709F", "#BD5000", "#784996"
_COLORS = (
    "#00759B",
    "#C14A16",
    "#00836D",
    "#B58900",
    "#6359CE",
    "#B33470",
    "#53862E",
    "#4D76B1",
    "#8C6047",
    "#754D80",
)


def _mae(x, truth):
    """Compute MAE in percentage points, retaining the seed axis."""
    return 100 * np.abs(np.asarray(x, float) - np.asarray(truth, float)).mean(axis=-1)


def _running(paths):
    return np.cumsum(paths, axis=2) / np.arange(1, paths.shape[2] + 1)[:, None]


def _frame(results, labels, title, caption, key, *, row_height=2.55, columns=3):
    """Common canvas with a left column for experimental settings."""
    count = len(results)
    if not count or len(labels) != count:
        raise ValueError("Provide one label for each condition.")
    height = 1.98 + count * row_height
    fig = Figure(figsize=(13.2, height), facecolor="white")
    axes = fig.subplots(count, columns, squeeze=False)
    fig.subplots_adjust(
        left=0.18, right=0.978, bottom=0.56 / height, top=1 - 1.67 / height, wspace=0.11, hspace=0.27
    )
    fig.text(0.02, 1 - 0.27 / height, title, va="center", fontsize=17, weight="bold", color=_INK)
    fig.text(0.02, 1 - 0.59 / height, caption, va="center", fontsize=11, color=_MUTED)
    fig.legend(
        handles=key,
        loc="center left",
        bbox_to_anchor=(0.02, 1 - 0.98 / height),
        frameon=False,
        ncol=len(key),
        borderaxespad=0,
        handletextpad=0.52,
        columnspacing=1.45,
        fontsize=10.5,
        labelcolor=_INK,
    )
    for row, condition, label in zip(axes, results, labels):
        n, steps = np.shape(condition["paths"])[1:3]
        y = sum(row[0].get_position().intervaly) / 2
        # Keep the sample size on the same line as its unit when wrapping a label.
        lines = fill(str(label).replace(" · ", " "), 14, break_long_words=False)
        fig.text(0.02, y + 0.045 / height, lines, va="bottom", fontsize=12, weight="bold", color=_INK)
        fig.text(
            0.02,
            y - 0.05 / height,
            f"{n} seed{'s' if n != 1 else ''}\nT = {steps:,}",
            fontsize=10.5,
            linespacing=1.4,
            va="top",
            color=_MUTED,
        )
        for j, ax in enumerate(row):
            ax.set_facecolor("white")
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color(_GRID)
            ax.tick_params(length=0, pad=5, labelleft=j == 0, labelsize=10, colors=_MUTED)
    if columns == 3:
        for ax, method in zip(axes[0], METHODS):
            ax.set_title(method, fontsize=13, color=_INK, weight="bold", pad=10)
    return fig, axes


def _xlabel(fig, label):
    fig.text(0.58, 0.16 / fig.get_figheight(), label, ha="center", va="center", fontsize=11, color=_INK)


def convergence(results, names, truth, labels):
    """Compare the last iterate, running average and known-order estimate."""
    key = [
        Line2D([], [], color=_LAST, lw=1.8, label="Last iterate"),
        Line2D([], [], color=_AVERAGE, lw=2.5, label="Running average"),
        Line2D([], [], color=_LP1, lw=1.8, ls="--", label="LP1 with known order"),
    ]
    if any(len(r["seeds"]) > 1 for r in results):
        key.append(Patch(facecolor=_GRID, label="Middle 50% of seeds"))
    fig, axes = _frame(
        results,
        labels,
        "Mixture error by iteration",
        "Lines show the mean of per-seed errors. Each running average includes updates 1 through t.",
        key,
    )
    max_steps = max(np.shape(r["paths"])[2] for r in results)
    log = max_steps >= 40
    _xlabel(fig, "Iteration t" + ("  (log scale)" if log else ""))
    peak = 0.0
    for row, condition in zip(axes, results):
        x = np.asarray(condition["paths"], float)
        steps = np.arange(1, x.shape[2] + 1)
        baseline = _mae(condition["lp1"], truth)
        peak = max(peak, baseline)
        row[0].set_ylabel("MAE (percentage points)", color=_INK, labelpad=6)
        for ax in row:
            ax.grid(color=_GRID, lw=0.7)
            if log:
                ax.set_xscale("log")
                ticks = [
                    k * 10**j
                    for j in range(len(str(max_steps)))
                    for k in (1, 2, 5)
                    if k * 10**j < max_steps * 0.72
                ]
                # Thin the ticks on long runs and always label the final step.
                ticks = ticks[:: max(1, (len(ticks) + 6) // 7)] + [max_steps]
                ax.set_xticks(ticks, [str(v) for v in ticks])
                ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlim(0.88, max_steps * 1.12)
            else:
                ax.set_xlim(0.65, max_steps + 0.35)
                ticks = np.unique(np.linspace(1, max_steps, min(max_steps, 6)).round().astype(int))
                ax.set_xticks(ticks)
            ax.axhline(baseline, color=_LP1, ls="--", lw=1.65)
        for estimates, color, width in ((x, _LAST, 1.45), (_running(x), _AVERAGE, 2.2)):
            for ax, err in zip(row, _mae(estimates, truth)):
                low, high = np.percentile(err, [25, 75], axis=0)
                mean = err.mean(axis=0)
                peak = max(peak, high.max(), mean.max())
                ax.fill_between(steps, low, high, color=color, alpha=0.14, lw=0)
                ax.plot(steps, mean, color=color, lw=width)
                ax.scatter(steps[-1], mean[-1], s=29, c=color, ec="white", lw=0.8, zorder=4)
    top = max(0.1, peak * 1.08)
    for ax in axes.flat:
        ax.set_ylim(-0.045 * top, top)
        ax.yaxis.set_major_locator(MaxNLocator(5, min_n_ticks=3))
    return fig


def endpoints(results, names, truth, labels):
    """Connect each seed's initial mixture to its time average at the final step."""
    key = [
        Line2D([], [], marker="o", color=_LAST, mfc="white", ls="", label="Start"),
        Line2D([], [], marker="o", color=_LAST, ls="", label="Time average"),
        Line2D([], [], marker="o", color=_INK, mfc="none", ms=11, mew=1.7, ls="", label="Truth"),
        Line2D([], [], marker="+", ms=11, mew=2.2, color=_LP1, ls="", label="LP1"),
    ]
    fig, axes = _frame(
        results,
        labels,
        "Starts and time-averaged estimates",
        f"Each segment connects one seed’s start and time average. The remaining share belongs to {names[2]}.",
        key,
    )
    _xlabel(fig, f"{names[0]} share (%)")
    seeds = sorted({int(seed) for r in results for seed in r["seeds"]})
    palette = {s: _COLORS[i % len(_COLORS)] for i, s in enumerate(seeds)}
    if len(seeds) <= len(_COLORS) and sum(len(str(s)) for s in seeds) <= 56:
        markers = [
            Line2D([], [], marker="o", ls="", ms=5.5, label=str(s), color=c) for s, c in palette.items()
        ]
        fig.legend(
            handles=markers,
            loc="center right",
            bbox_to_anchor=(0.98, 1 - 0.98 / fig.get_figheight()),
            frameon=False,
            ncol=len(markers),
            borderaxespad=0,
            fontsize=9.5,
            labelcolor=_INK,
            columnspacing=1.0,
            handletextpad=0.27,
            handlelength=0.75,
        )
    target = 100 * np.asarray(truth, float)
    points = [target]
    for row, condition in zip(axes, results):
        starts = 100 * np.asarray(condition["starts"], float)
        ends = 100 * np.asarray(condition["paths"], float).mean(axis=2)
        known = 100 * np.asarray(condition["lp1"], float)
        points.extend([starts, ends.reshape(-1, 3), known])
        colors = [palette[int(s)] for s in condition["seeds"]]
        row[0].set_ylabel(f"{names[1]} share (%)", color=_INK, labelpad=6)
        for ax, estimates in zip(row, ends):
            ax.grid(color=_GRID, lw=0.7)
            for start, end, color in zip(starts, estimates, colors):
                ax.plot([start[0], end[0]], [start[1], end[1]], color=color, alpha=0.65, lw=1.18)
            ax.scatter(*starts.T[:2], s=40, fc="white", ec=colors, lw=1.55, zorder=3)
            ax.scatter(*estimates.T[:2], s=36, fc=colors, ec="white", lw=0.7, zorder=4)
            ax.scatter(*target[:2], s=160, fc="none", ec=_INK, lw=1.6, zorder=5)
            ax.scatter(*known[:2], s=112, marker="+", color=_LP1, lw=2.4, zorder=6)
    right, top = np.maximum([60, 40], 5 * np.ceil((np.vstack(points).max(axis=0)[:2] + 3) / 5))
    for ax in axes.flat:
        ax.set(
            xlim=(-2, right),
            ylim=(-2, top),
            xticks=np.arange(0, right + 1, 10 if right <= 80 else 20),
            yticks=np.arange(0, top + 1, 10 if top <= 60 else 20),
        )
        if right + top > 100:
            ax.fill_between([100 - top, right], [top, 100 - right], top, color="#EEF2F6", zorder=1)
    return fig


def accuracy(results, names, truth, labels, checkpoints):
    """Compare LP1 to the mean per-seed MAE of each checkpoint's time average."""
    ts = np.asarray(checkpoints)
    horizon = min(np.shape(r["paths"])[2] for r in results)
    if ts.ndim != 1 or not ts.size or ts.dtype.kind not in "iu" or ts.min() < 1 or ts.max() > horizon:
        raise ValueError(f"Use integer checkpoints between 1 and {horizon}.")
    methods = ("LP1", *METHODS)
    colors = (_LP1, "#63788A", "#137F75", "#2470AD")
    key = [Patch(color=color, label=name) for name, color in zip(methods, colors)]
    fig, axes = _frame(
        results,
        labels,
        "Recovery at matched checkpoints",
        "Bars show mean per-seed MAE in percentage points. LP1 uses the same known-order fit at every checkpoint.",
        key,
        row_height=2.3,
        columns=1,
    )
    for ax in axes.flat:
        ax.grid(axis="y", color=_GRID, lw=0.7)
        ax.set_ylabel("MAE (pp)", color=_INK, labelpad=8)
        ax.set_xticks(np.arange(len(ts)), [f"{n:,}" for n in ts])
        ax.set_xlim(-0.52, len(ts) - 0.48)
    _xlabel(fig, "Updates included in the time average")
    peak = 0.0
    for ax, condition in zip(axes.flat, results):
        estimates = _running(np.asarray(condition["paths"], float))[:, :, ts - 1]
        values = np.vstack(
            [np.full(ts.shape, _mae(condition["lp1"], truth)), _mae(estimates, truth).mean(axis=1)]
        )
        peak = max(peak, values.max())
        width = min(0.19, 0.06 * len(ts))
        for i, (series, color) in enumerate(zip(values, colors)):
            bars = ax.bar(
                np.arange(len(ts)) + (i - 1.5) * width, series, color=color, width=0.87 * width
            )
            if len(ts) <= 5:
                ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=9.5, color=_INK)
    for ax in axes.flat:
        ax.set_ylim(0, max(0.1, peak * 1.24))
        ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))
    return fig

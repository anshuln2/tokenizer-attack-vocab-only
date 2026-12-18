"""Seed-level metrics, CSV exports and notebook tables for both studies."""

import csv
from html import escape
from pathlib import Path

import numpy as np

from . import METHODS


def mae(x, truth):
    """Absolute error per mixture, in percentage points."""
    return 100 * np.abs(np.asarray(x) - truth).mean(axis=-1)


def mixture(x):
    return " / ".join(f"{100 * v:.2f}" for v in x)


def _write(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        w = csv.DictWriter(stream, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def summarize(results, names, truth, labels, checkpoints, folder):
    """Compute MAE on each seed first. Export all averages and final points."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    full, by_seed = [], []
    truth = np.asarray(truth)

    def coords(tag, values):
        return {tag + "_" + name.lower().replace(" ", "_"): float(v) for name, v in zip(names, values)}

    def add(label, method, t, last, avg, seconds=None):
        error = mae(avg, truth)
        full.append(
            dict(
                condition=label,
                method=method,
                T=t,
                runs=len(avg),
                **coords("last", last.mean(axis=0)),
                **coords("average", avg.mean(axis=0)),
                last_mae_pp=mae(last, truth).mean(),
                average_mae_pp=error.mean(),
                sd_average_mae_pp=error.std(ddof=1) if len(error) > 1 else "",
                pooled_average_mae_pp=mae(avg.mean(axis=0), truth),
                mean_run_seconds=seconds if seconds is not None else "",
            )
        )

    for r, label in zip(results, labels, strict=True):
        paths = np.asarray(r["paths"])
        if paths.shape != (3, len(r["seeds"]), max(checkpoints), 3):
            raise ValueError("Expected paths indexed by method, seed, step, and source.")
        for values in (paths, r["starts"], r["lp1"]):
            if not np.isfinite(values).all() or np.min(values) < -1e-10:
                raise ValueError("Invalid mixture.")
            np.testing.assert_allclose(np.sum(values, axis=-1), 1, atol=1e-9, rtol=0)
        lp = np.asarray(r["lp1"])[None, :]
        add(label, "LP1", 0, lp, lp, r.get("lp1_seconds"))
        for t in checkpoints:
            for i, method in enumerate(METHODS):
                last = paths[i, :, t - 1]
                avg = paths[i, :, :t].mean(axis=1)
                seconds = r["seconds"][i, :, :t].sum(axis=1).mean() if "seconds" in r else None
                add(label, method, t, last, avg, seconds)
                for j, seed in enumerate(r["seeds"]):
                    by_seed.append(
                        dict(
                            condition=label,
                            method=method,
                            T=t,
                            seed=seed,
                            **coords("start", r["starts"][j]),
                            **coords("last", last[j]),
                            **coords("average", avg[j]),
                            last_mae_pp=mae(last[j], truth),
                            average_mae_pp=mae(avg[j], truth),
                        )
                    )
    _write(folder / "comparison.csv", full)
    _write(folder / "per_seed.csv", by_seed)
    return full


def table(headers, rows):
    """An HTML table using standard Jupyter and GitHub cell markup."""
    from IPython.display import HTML, display

    def line(row, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in row) + "</tr>"

    display(
        HTML(
            "<table><thead>"
            + line(headers, "th")
            + "</thead><tbody>"
            + "".join(line(r, "td") for r in rows)
            + "</tbody></table>"
        )
    )


def estimates(rows, names):
    """Show the direct LP1 result once per condition and every iterative checkpoint."""
    data = []
    for row in rows:
        lp = row["method"] == "LP1"

        def shares(tag, row=row):
            return mixture([row[tag + "_" + s.lower().replace(" ", "_")] for s in names])

        data.append(
            [
                row["condition"],
                row["method"],
                row["T"] or "—",
                shares("last"),
                f"{row['last_mae_pp']:.2f}",
                "—" if lp else shares("average"),
                "—" if lp else f"{row['average_mae_pp']:.2f}",
            ]
        )
    table(
        ["Setting", "Method", "T", "Last or LP1 (%)", "MAE (pp)", "Time average (%)", "MAE (pp)"], data
    )


def show_figure(figure, path, inline):
    """Keep an image in the notebook as well as a reproducible PNG export."""
    figure.savefig(path, dpi=135, facecolor="white")
    if inline:
        from IPython.display import Image, display

        display(Image(filename=str(path), width=1080))


def chart_set(results, names, truth, labels, checkpoints, folder, *, inline=True):
    """Display and export three complementary views of the experiment."""
    from . import plots

    args = results, names, truth, labels
    for plot in (plots.accuracy, plots.convergence, plots.endpoints):
        figure = plot(*args, checkpoints) if plot == plots.accuracy else plot(*args)
        show_figure(figure, folder / f"{plot.__name__}.png", inline)


def highlights(rows):
    """Best mean seed-level error for each condition and estimator at the last checkpoint."""
    final = max(r["T"] for r in rows)
    output = []
    for label in dict.fromkeys(r["condition"] for r in rows):
        entries = [r for r in rows if r["condition"] == label]
        lp = next(r for r in entries if r["method"] == "LP1")

        def best(kind, entries=entries):
            key = kind + "_mae_pp"
            winner = min((r for r in entries if r["T"] == final), key=lambda r: r[key])
            return f"{winner['method']} · {winner[key]:.2f}"

        output.append([label, final, f"{lp['last_mae_pp']:.2f}", best("last"), best("average")])
    table(["Setting", "T", "LP1 (pp)", "Best last iterate (pp)", "Best time average (pp)"], output)

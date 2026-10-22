"""Collect sigma(f_NL) from the Euclid x BBH f_NL grid.

Runs are grouped by fiducial f_NL (one figure page each) and, within it, into
scenarios (RSD and lensing terms, galaxy shot noise) by their settings; within a scenario ``ell_min_gal`` is the x axis. Writes a long
CSV and a figure with one panel per scenario: the joint sigma(f_NL) and its
ratio to the galaxy-only (AA) one on twin axes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

MATRICES = ("joint", "AA", "BB")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        action="append",
        required=True,
        help="Path to a fnl_summary.json (repeatable).",
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-figure", type=Path, required=True)
    return parser.parse_args()


def n_gal(summary: dict[str, Any]) -> float:
    """Galaxy surface density of a run (arcmin^-2), resolved if left at default."""
    value = summary["settings"]["n_gal_arcmin2"]
    return float(summary["effective"]["n_gal_arcmin2"] if value is None else value)


def collect(summaries: list[Path]) -> pd.DataFrame:
    runs = {path.parent.name: json.loads(path.read_text()) for path in summaries}
    # Shot noise scales as 1/n_gal; the reference is the default (None) density.
    reference = {
        n_gal(s) for s in runs.values() if s["settings"]["n_gal_arcmin2"] is None
    }
    if len(reference) != 1:
        raise SystemExit("Need runs with the default n_gal_arcmin2 as reference")
    (n_ref,) = reference
    rows = []
    for run, summary in sorted(runs.items()):
        settings = summary["settings"]
        for matrix in MATRICES:
            sigma = summary["sigma_fnl"][matrix]
            rows.append(
                {
                    "run": run,
                    "f_nl_fiducial": settings["f_nl_fiducial"],
                    "rsd": settings["include_rsd"],
                    "lensing": settings["include_galaxy_lensing"],
                    "shot_noise_factor": round(n_ref / n_gal(summary), 6),
                    "ell_min_gal": settings["ell_min_gal"],
                    "matrix": matrix,
                    "sigma_fixed": sigma["fixed"],
                    "sigma_marginalized": sigma["marginalized"],
                }
            )
    return pd.DataFrame(rows)


def scenario_label(rsd: bool, lensing: bool, factor: float) -> str:
    terms = "density" + " + RSD" * rsd + " + lensing" * lensing
    return terms if factor == 1 else f"{terms}, galaxy shot noise ×{factor:g}"


def plot(table: pd.DataFrame, f_nl_fiducial: float) -> plt.Figure:
    keys = ["rsd", "lensing", "shot_noise_factor"]
    # Term scenarios at the default shot noise first, then the shot-noise ones.
    scenarios = sorted(
        table[keys].drop_duplicates().itertuples(index=False),
        key=lambda k: (
            k.shot_noise_factor != 1,
            -k.shot_noise_factor,
            k.rsd + k.lensing,
            k.lensing,
        ),
    )
    ncols = min(3, len(scenarios))
    nrows = int(np.ceil(len(scenarios) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.6 * ncols, 3.8 * nrows),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    twins = []
    for ax, scenario in zip(axes.flat, scenarios):
        sub = table[(table[keys] == pd.Series(scenario._asdict())).all(axis=1)]
        wide = sub.pivot(
            index="ell_min_gal", columns="matrix", values="sigma_marginalized"
        )
        ax.plot(
            wide.index,
            wide["joint"],
            "o-",
            color="C0",
            label=r"$\sigma_\mathrm{joint}$",
        )
        twin = ax.twinx()
        twin.plot(
            wide.index,
            wide["joint"] / wide["AA"],
            "s--",
            color="C3",
            label=r"$\sigma_\mathrm{joint}/\sigma_\mathrm{gal}$",
        )
        twin.axhline(1.0, color="0.7", lw=0.8, ls=":")
        twins.append(twin)
        ax.set(
            xscale="log",
            yscale="log",
            title=scenario_label(*scenario),
            xlabel=r"$\ell_\mathrm{min,gal}$",
        )
        ax.set_xticks(wide.index, [str(v) for v in wide.index])
        ax.minorticks_off()
    for ax in axes.flat[len(scenarios) :]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$\sigma(f_\mathrm{NL})$ joint (marginalised)")
    # Share the ratio axis across panels too.
    low = min(t.get_ylim()[0] for t in twins)
    for twin in twins:
        twin.set_ylim(min(low, 0.9), 1.02)
    for twin in twins[::ncols][:0]:
        pass
    handles = [*axes.flat[0].get_lines(), *twins[0].get_lines()[:1]]
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        ncol=2,
        frameon=False,
    )
    fig.text(0.01, 0.99, rf"fiducial $f_\mathrm{{NL}} = {f_nl_fiducial:g}$", va="top")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def main() -> None:
    args = parse_args()
    table = collect(args.summary)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    # One page per fiducial f_NL.
    with PdfPages(args.output_figure) as pdf:
        for f_nl, sub in table.groupby("f_nl_fiducial"):
            fig = plot(sub, float(f_nl))
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


if __name__ == "__main__":
    main()

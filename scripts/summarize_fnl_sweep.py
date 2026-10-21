"""Collect sigma(f_NL) from the Euclid x BBH f_NL sweep.

Each run's varied knob is found by diffing its settings against the baseline's.
Writes a long CSV and a figure with one panel per knob.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

MATRICES = ("joint", "AA", "BB")
# Settings that are ignored when diffing against the baseline.
IGNORED_SETTINGS = {"output_dir"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summary",
        type=Path,
        action="append",
        required=True,
        help="Path to a fnl_summary.json (repeatable).",
    )
    parser.add_argument(
        "--baseline", required=True, help="Name of the baseline run (its directory)."
    )
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-figure", type=Path, required=True)
    return parser.parse_args()


def varied_knobs(settings: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    """Settings of ``settings`` that differ from ``baseline``."""
    return {
        key: value
        for key, value in settings.items()
        if key not in IGNORED_SETTINGS and value != baseline.get(key)
    }


def collect(summaries: list[Path], baseline_name: str) -> pd.DataFrame:
    runs = {path.parent.name: json.loads(path.read_text()) for path in summaries}
    if baseline_name not in runs:
        raise SystemExit(f"No summary for the baseline run {baseline_name!r}")
    baseline = runs[baseline_name]["settings"]
    rows = []
    for run, summary in sorted(runs.items()):
        diff = varied_knobs(summary["settings"], baseline)
        if len(diff) > 1:
            raise SystemExit(f"{run} varies more than one knob: {sorted(diff)}")
        knob, value = next(iter(diff.items()), (None, None))
        for matrix in MATRICES:
            sigma = summary["sigma_fnl"][matrix]
            rows.append(
                {
                    "run": run,
                    "knob": knob,
                    "value": value,
                    "matrix": matrix,
                    "sigma_fixed": sigma["fixed"],
                    "sigma_marginalized": sigma["marginalized"],
                }
            )
    return pd.DataFrame(rows)


def plot(table: pd.DataFrame, baseline_name: str) -> plt.Figure:
    knobs = sorted(table["knob"].dropna().unique())
    baseline = table[table["run"] == baseline_name].set_index("matrix")
    fig, axes = plt.subplots(
        1, len(knobs), figsize=(3.6 * len(knobs), 3.8), sharey=True, squeeze=False
    )
    for ax, knob in zip(axes[0], knobs):
        sub = table[table["knob"] == knob]
        base_value = None
        for matrix in MATRICES:
            curve = sub[sub["matrix"] == matrix]
            values = pd.to_numeric(curve["value"])
            base = baseline.loc[matrix, "sigma_marginalized"]
            x = [*values, _baseline_value(table, knob)]
            y = [*curve["sigma_marginalized"], base]
            order = sorted(range(len(x)), key=x.__getitem__)
            (line,) = ax.plot(
                [x[i] for i in order],
                [y[i] for i in order],
                "o-",
                label=matrix,
            )
            ax.plot(x[-1], base, "o", ms=10, mfc="none", mec="k", zorder=5)
            base_value = x[-1]
        ax.axvline(base_value, color="0.8", lw=0.8, ls="--", zorder=0)
        ax.set(xlabel=knob, yscale="log")
        if knob in ("ell_min_gal", "ell_min_bbh", "n_gal_arcmin2", "photoz_sigma"):
            ax.set_xscale("log")
    axes[0, 0].set_ylabel(r"$\sigma(f_\mathrm{NL})$ (marginalised)")
    axes[0, -1].legend(title="Fisher matrix", frameon=False)
    fig.tight_layout()
    return fig


def _baseline_value(table: pd.DataFrame, knob: str) -> float:
    """Value of ``knob`` in the baseline (the resolved one if it defaults to None)."""
    summary = table.attrs["baseline_summary"]
    value = summary["settings"][knob]
    return float(summary["effective"].get(knob) if value is None else value)


def main() -> None:
    args = parse_args()
    table = collect(args.summary, args.baseline)
    baseline_path = next(p for p in args.summary if p.parent.name == args.baseline)
    table.attrs["baseline_summary"] = json.loads(baseline_path.read_text())
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_csv, index=False)
    fig = plot(table, args.baseline)
    fig.savefig(args.output_figure, bbox_inches="tight")


if __name__ == "__main__":
    main()

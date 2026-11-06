"""Draw the LSST 3x2pt + BBH figures and tables with ``fimx`` using ``config/plotting/lsst_bbh.toml``.

Examples
--------
Correlation heatmap of one stored covariance::

    python plot_lsst_bbh.py correlation matrix.h5 -o correlation.pdf

Corner overlay of several matrices (labels come from the config)::

    python plot_lsst_bbh.py corner lsst.h5 joint.h5 -o corner.pdf

LaTeX table of the marginalized errors of one stored covariance::

    python plot_lsst_bbh.py table matrix.h5 -o errors.tex
"""

import argparse
import re
import shutil
import subprocess
import tomllib
from pathlib import Path

import h5py

DEFAULT_CONFIG = (
    Path(__file__).resolve().parents[2] / "config" / "plotting" / "lsst_bbh.toml"
)


def stored_parameters(path: Path) -> list[str]:
    """Read the parameter names stored in a Fisher/covariance dataset.

    Parameters
    ----------
    path : Path
        HDF5 file with a ``row`` dataset of parameter names.

    Returns
    -------
    list of str
        Parameter names in storage order.
    """
    with h5py.File(path) as handle:
        return [n.decode() if isinstance(n, bytes) else n for n in handle["row"][()]]


def correlation_parameters(path: Path, settings: dict) -> list[str]:
    """Order the parameters of one stored matrix for the correlation heatmap.

    Parameters
    ----------
    path : Path
        HDF5 file holding the matrix.
    settings : dict
        The ``[correlation]`` table: ``parameters`` (listed first, if stored)
        and ``bias_families`` (bias bins follow, sorted by index within each
        family).

    Returns
    -------
    list of str
        Parameter names to plot, in display order.
    """
    stored = stored_parameters(path)
    names = [name for name in settings["parameters"] if name in stored]
    for family in settings["bias_families"]:
        pattern = re.compile(rf"{re.escape(family)}\[(\d+)\]")
        bins = sorted(
            (int(m.group(1)), n) for n in stored if (m := pattern.fullmatch(n))
        )
        names.extend(name for _, name in bins)
    return names


def parameter_flags(names: list[str]) -> list[str]:
    """Expand parameter names into repeated ``--parameters NAME`` CLI tokens."""
    return [token for name in names for token in ("--parameters", name)]


def fimx(command: str, *args: str | Path | int) -> None:
    """Run ``fimx <command>`` with the given arguments, failing if it exits non-zero.

    Parameters
    ----------
    command : str
        Command group and name, e.g. ``"plot corner"`` or ``"table"``.
    *args : str, Path or int
        Remaining command-line tokens.
    """
    executable = shutil.which("fimx")
    if executable is None:
        raise SystemExit("`fimx` not found on PATH; run through `uv run`.")
    subprocess.run([executable, *command.split(), *map(str, args)], check=True)


def main() -> None:
    """Parse the command line and draw the requested figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = parser.add_subparsers(dest="kind", required=True)
    for kind in ("correlation", "corner", "table"):
        p = sub.add_parser(kind)
        p.add_argument("files", nargs="+" if kind == "corner" else 1, type=Path)
        p.add_argument("-o", "--output-file", required=True, type=Path)
    args = parser.parse_args()

    with args.config.open("rb") as handle:
        config = tomllib.load(handle)

    if args.kind == "table":
        table = config["table"]
        (path,) = args.files
        fimx(
            "table",
            path,
            "--output-file",
            args.output_file,
            "--significant-digits",
            table["significant_digits"],
            "--fiducials" if table["fiducials"] else "--no-fiducials",
            *parameter_flags(table["parameters"]),
        )
        return

    common = [
        "--output-file",
        args.output_file,
        "--figure-dpi",
        config["common"]["dpi"],
    ]

    if args.kind == "correlation":
        (path,) = args.files
        names = correlation_parameters(path, config["correlation"])
        fimx("plot matrix", path, *common, *parameter_flags(names))
    else:
        corner = config["corner"]
        labels = [
            flag
            for label in corner["analysis_labels"]
            for flag in ("--analysis-label", label)
        ]
        fimx(
            "plot corner",
            *args.files,
            *labels,
            "--missing-params",
            corner["missing_params"],
            "--inversion-method",
            corner["inversion_method"],
            *common,
            *parameter_flags(corner["parameters"]),
        )


if __name__ == "__main__":
    main()

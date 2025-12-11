#!/usr/bin/env python3
"""Plot angular power spectra, covariance, and SNR from computed results.

This script reads .npz files produced by angular_power_spectra.py and generates
plots for:
- Angular power spectra C_ell
- Covariance (variance) as a function of multipole
- Cumulative signal-to-noise ratio (SNR)

Run as: plot_results path/to/output_dir
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import AngularPowerSpectrum
from corrtracers.utils import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


def get_parser() -> argparse.ArgumentParser:
    """Create argument parser for the script."""
    parser = argparse.ArgumentParser(
        description="Plot angular power spectra, covariance, and SNR from .npz files."
    )
    parser.add_argument(
        "output_dir",
        type=Path,
        help="Directory containing .npz files to plot.",
    )
    parser.add_argument(
        "--format",
        type=str,
        default="png",
        choices=["png", "pdf", "svg"],
        help="Output format for plots (default: png).",
    )
    parser.add_argument(
        "--include-method",
        type=str,
        choices=["fftlog", "limber"],
        help="Only plot results computed with this method.",
    )
    parser.add_argument(
        "--one-plot-per-survey",
        action="store_true",
        help="Plot each survey separately. Default is to aggregate surveys for a tracer pair.",
    )
    return parser


def load_spectra(
    output_dir: Path, one_plot_per_survey: bool = False
) -> dict[tuple, list[AngularPowerSpectrum]]:
    """Load and group spectra from .npz files.

    Parameters
    ----------
    output_dir : Path
        Directory containing .npz files
    one_plot_per_survey : bool, optional
        If True, group by label and survey. If False, group by label only.

    Returns
    -------
    dict
        Spectra grouped by (label, survey) key. If one_plot_per_survey is False,
        survey in key will be None.
    """
    npz_files = list(output_dir.glob("cls_*.npz"))
    if not npz_files:
        logger.warning("No cls_*.npz files found in output directory.")
        return {}

    logger.info(f"Found {len(npz_files)} spectrum files.")

    grouped_spectra: dict[tuple, list[AngularPowerSpectrum]] = {}
    for npz_file in npz_files:
        try:
            spec = AngularPowerSpectrum.from_file(npz_file)
            survey_key = spec.survey if one_plot_per_survey else None
            key = (spec.label, survey_key)
            if key not in grouped_spectra:
                grouped_spectra[key] = []
            grouped_spectra[key].append(spec)
        except Exception as e:
            logger.warning(f"Error reading {npz_file.name}: {e}")
            continue

    return grouped_spectra


def plot_cls(
    specs: list[AngularPowerSpectrum],
    label: str,
    survey: str | None,
    output_path: Path,
) -> None:
    """Plot angular power spectra for a group of spectra.

    Parameters
    ----------
    specs : list[AngularPowerSpectrum]
        List of spectra to plot (different methods for same tracer pair)
    label : str
        Tracer pair label (e.g., "ug", "kk")
    survey : str or None
        Survey name if applicable
    output_path : Path
        Output file path
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    all_positive = all(np.all(spec.cl > 0) for spec in specs)

    for spec in specs:
        linestyle = "--" if spec.method == "limber" else "-"
        ax.plot(spec.ells, spec.cl, label=spec.survey, linestyle=linestyle)

    ax.set_xscale("log")
    if all_positive:
        ax.set_yscale("log")

    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$C_\ell$")

    survey_str = f" ({survey})" if survey else ""
    ax.set_title(f"Angular Power Spectrum: {label}{survey_str}")
    if ax.get_legend_handles_labels()[1]:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_covariance(
    specs: list[AngularPowerSpectrum],
    label: str,
    survey: str | None,
    output_path: Path,
) -> None:
    """Plot covariance for a group of spectra.

    Parameters
    ----------
    specs : list[AngularPowerSpectrum]
        List of spectra with covariance data
    label : str
        Tracer pair label
    survey : str or None
        Survey name if applicable
    output_path : Path
        Output file path
    """
    specs_with_cov = [s for s in specs if s.covariance is not None]
    if not specs_with_cov:
        return

    fig, ax = plt.subplots(figsize=(8, 6))
    all_positive = True

    for spec in specs_with_cov:
        linestyle = "--" if spec.method == "limber" else "-"

        if isinstance(spec.covariance, dict):
            cov_dict = spec.covariance
        else:
            cov_dict = {"default": spec.covariance}

        for key, cov in cov_dict.items():
            survey_label = spec.survey
            plot_label = (
                f"{key} ({survey_label})"
                if key != "default" and survey_label
                else (
                    survey_label if survey_label else key if key != "default" else None
                )
            )
            ax.plot(spec.ells, cov, label=plot_label, linestyle=linestyle)
            if np.any(cov <= 0):
                all_positive = False

    ax.set_xscale("log")
    if all_positive:
        ax.set_yscale("log")

    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"Covariance ($C_\ell$ variance)")

    survey_str = f" ({survey})" if survey else ""
    ax.set_title(f"Covariance: {label}{survey_str}")
    if ax.get_legend_handles_labels()[1]:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_snr(
    specs: list[AngularPowerSpectrum],
    label: str,
    survey: str | None,
    output_path: Path,
) -> None:
    """Plot cumulative signal-to-noise ratio for a group of spectra.

    Parameters
    ----------
    specs : list[AngularPowerSpectrum]
        List of spectra with covariance data
    label : str
        Tracer pair label
    survey : str or None
        Survey name if applicable
    output_path : Path
        Output file path
    """
    specs_with_cov = [s for s in specs if s.covariance is not None]
    if not specs_with_cov:
        return

    fig, ax = plt.subplots(figsize=(8, 6))

    for spec in specs_with_cov:
        linestyle = "--" if spec.method == "limber" else "-"

        if isinstance(spec.covariance, dict):
            cov_dict = spec.covariance
        else:
            cov_dict = {"default": spec.covariance}

        for key, cov in cov_dict.items():
            sigma = np.sqrt(cov)
            mask = sigma > 0
            snr = np.zeros_like(spec.cl)
            snr[mask] = np.abs(spec.cl[mask]) / sigma[mask]
            cumulative_snr = np.sqrt(np.cumsum(snr**2))

            survey_label = spec.survey
            plot_label = (
                f"{key} ({survey_label})"
                if key != "default" and survey_label
                else (
                    survey_label if survey_label else key if key != "default" else None
                )
            )
            ax.plot(spec.ells, cumulative_snr, label=plot_label, linestyle=linestyle)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel("Cumulative SNR")

    survey_str = f" ({survey})" if survey else ""
    ax.set_title(f"Signal-to-Noise Ratio: {label}{survey_str}")
    if ax.get_legend_handles_labels()[1]:
        ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def plot_results(
    output_dir: Path,
    fmt: str = "png",
    include_method: str | None = None,
    one_plot_per_survey: bool = False,
) -> None:
    """Generate all plots from computed spectra.

    Parameters
    ----------
    output_dir : Path
        Directory containing .npz files
    fmt : str
        Output format for plots (png, pdf, svg)
    include_method : str, optional
        Only plot results computed with this method.
    one_plot_per_survey : bool, optional
        If True, plot each survey separately. If False, aggregate surveys.
    """
    if not output_dir.exists():
        logger.error(f"Output directory '{output_dir}' does not exist.")
        return

    # Create subdirectories for plots
    cls_dir = output_dir / "plots" / "cls"
    cov_dir = output_dir / "plots" / "covariance"
    snr_dir = output_dir / "plots" / "snr"

    cls_dir.mkdir(parents=True, exist_ok=True)
    cov_dir.mkdir(parents=True, exist_ok=True)
    snr_dir.mkdir(parents=True, exist_ok=True)

    # Load and group spectra
    grouped_spectra = load_spectra(output_dir, one_plot_per_survey=one_plot_per_survey)
    if not grouped_spectra:
        return

    logger.info(f"Processing {len(grouped_spectra)} tracer pair combinations...")

    for (label, survey), specs in grouped_spectra.items():
        # Filter specs
        filtered_specs = []
        for spec in specs:
            if include_method and spec.method != include_method:
                continue

            if spec.method == "limber" and "u" in spec.label:
                logger.warning(
                    f"Skipping Limber result for {spec.label} ({spec.survey}) as it involves velocity."
                )
                continue

            filtered_specs.append(spec)

        if not filtered_specs:
            continue

        specs = filtered_specs

        survey_str = f" ({survey})" if survey else ""
        filename_base = f"{label}_{survey}" if survey else label

        logger.info(f"  Plotting {label}{survey_str}...")

        # Plot C_ell
        plot_cls(specs, label, survey, cls_dir / f"cls_{filename_base}.{fmt}")

        # Plot covariance
        has_cov = any(s.covariance is not None for s in specs)
        if has_cov:
            plot_covariance(
                specs, label, survey, cov_dir / f"cov_{filename_base}.{fmt}"
            )
            plot_snr(specs, label, survey, snr_dir / f"snr_{filename_base}.{fmt}")

    logger.info(f"Plots saved to {output_dir / 'plots'}")


def main() -> None:
    """CLI entry point."""
    parser = get_parser()
    args = parser.parse_args()
    plot_results(
        args.output_dir,
        fmt=args.format,
        include_method=args.include_method,
        one_plot_per_survey=args.one_plot_per_survey,
    )


if __name__ == "__main__":
    main()

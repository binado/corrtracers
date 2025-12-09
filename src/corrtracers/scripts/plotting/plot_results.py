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
    return parser


def load_spectra(output_dir: Path) -> dict[tuple, list[AngularPowerSpectrum]]:
    """Load and group spectra from .npz files.

    Parameters
    ----------
    output_dir : Path
        Directory containing .npz files

    Returns
    -------
    dict
        Spectra grouped by (label, survey) key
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
            key = (spec.label, spec.survey)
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
    plt.figure(figsize=(8, 6))

    all_positive = all(np.all(spec.cl > 0) for spec in specs)

    for spec in specs:
        linestyle = "--" if spec.method == "limber" else "-"
        plt.plot(spec.ells, spec.cl, label=spec.method, linestyle=linestyle)

    plt.xscale("log")
    if all_positive:
        plt.yscale("log")

    plt.xlabel(r"$\ell$")
    plt.ylabel(r"$C_\ell$")

    survey_str = f" ({survey})" if survey else ""
    plt.title(f"Angular Power Spectrum: {label}{survey_str}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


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

    plt.figure(figsize=(8, 6))
    all_positive = True

    for spec in specs_with_cov:
        linestyle = "--" if spec.method == "limber" else "-"

        if isinstance(spec.covariance, dict):
            cov_dict = spec.covariance
        else:
            cov_dict = {"default": spec.covariance}

        for key, cov in cov_dict.items():
            plot_label = f"{key} ({spec.method})" if key != "default" else spec.method
            plt.plot(spec.ells, cov, label=plot_label, linestyle=linestyle)
            if np.any(cov <= 0):
                all_positive = False

    plt.xscale("log")
    if all_positive:
        plt.yscale("log")

    plt.xlabel(r"$\ell$")
    plt.ylabel(r"Covariance ($C_\ell$ variance)")

    survey_str = f" ({survey})" if survey else ""
    plt.title(f"Covariance: {label}{survey_str}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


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

    plt.figure(figsize=(8, 6))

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

            plot_label = f"{key} ({spec.method})" if key != "default" else spec.method
            plt.plot(spec.ells, cumulative_snr, label=plot_label, linestyle=linestyle)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$\ell$")
    plt.ylabel("Cumulative SNR")

    survey_str = f" ({survey})" if survey else ""
    plt.title(f"Signal-to-Noise Ratio: {label}{survey_str}")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def plot_results(output_dir: Path, fmt: str = "png") -> None:
    """Generate all plots from computed spectra.

    Parameters
    ----------
    output_dir : Path
        Directory containing .npz files
    fmt : str
        Output format for plots (png, pdf, svg)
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
    grouped_spectra = load_spectra(output_dir)
    if not grouped_spectra:
        return

    logger.info(f"Processing {len(grouped_spectra)} tracer pair combinations...")

    for (label, survey), specs in grouped_spectra.items():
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
    plot_results(args.output_dir, fmt=args.format)


if __name__ == "__main__":
    main()

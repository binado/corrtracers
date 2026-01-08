"""Compute angular power spectra for BBH and CMB Lensing with varying f_NL.

This script computes the auto and cross angular power spectra for Binary Black Hole (BBH)
clustering and CMB Lensing observables for different values of the local primordial
non-Gaussianity parameter f_NL.

Run as: python -m corrtracers.scripts.f_nl_analysis path/to/config.toml
"""

import argparse
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tomli

from corrtracers.config import Config
from corrtracers.correlations import compute_angular_cl
from corrtracers.cosmology import CAMBCosmology
from corrtracers.kernel import (
    DensityKernel,
    DensityPNGKernel,
    Kernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
)
from corrtracers.params import CosmologyParams
from corrtracers.surveys import (
    CMBLensingSurvey,
    GWSurvey,
)
from corrtracers.utils import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


def setup_cosmology(config: Config) -> CAMBCosmology:
    """Setup cosmology from configuration."""
    cosmology_params = CosmologyParams.from_config(config)
    integ_config = config.get("integration", {})

    return CAMBCosmology.from_params(
        cosmology_params,
        zmin=integ_config.get("zmin", 0.001),
        zmax=integ_config.get("zmax", 6.0),
        kmax=integ_config.get("kmax", 10.0),
        lmax=integ_config.get("lmax", 2000),
        npoints=integ_config.get("npoints", 256),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Analyze f_NL impact on BBH and CMB Lensing."
    )
    parser.add_argument(
        "config_file", type=Path, help="Path to configuration TOML file."
    )
    args = parser.parse_args()

    # Load configuration
    with open(args.config_file, "rb") as f:
        config_dict = tomli.load(f)
    config = Config(config_dict)

    # Setup core components
    cosmology = setup_cosmology(config)
    input_dir = Path(config.get("input_dir", "inputs"))
    output_dir = Path(config.get("output_dir", "outputs_fnl"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # Integration parameters
    integ_config = config.get("integration", {})
    lmin = integ_config.get("lmin", 2)
    lmax = integ_config.get("lmax", 2000)
    # Use smaller l range for plotting clarity if needed, or full range
    ells = np.arange(lmin, lmax + 1)

    # FFTLog grids
    kmin = integ_config.get("kmin", 1e-4)
    kmax = integ_config.get("kmax", 10.0)
    npoints = integ_config.get("npoints", 512)
    k_arr = np.geomspace(kmin, kmax, npoints)

    # Survey setup
    # BBH Survey
    bbh_config = config.get("tracers", {}).get("bbh", {})
    n_events = bbh_config.get("n_events", 1000)
    # CMB Survey
    cmb_config = config.get("tracers", {}).get("cmb", {})
    cmb_survey_name = cmb_config.get(
        "survey", "PLANCK"
    )  # Default to Planck if not specified

    # Setup CMB Observable (constant across f_NL)
    logger.info("Setting up CMB Lensing Observable")
    try:
        cmb_survey = CMBLensingSurvey.from_noise_file(
            cmb_survey_name, input_dir=input_dir
        )
    except FileNotFoundError:
        # Fallback for testing if file missing, though typically required
        logger.warning(
            f"CMB noise file for {cmb_survey_name} not found, using dummy noise."
        )
        # This part assumes we can proceed or might fail.
        # For now, let's assume standard usage where file exists or Survey class handles it.
        # If strict, we might need a dummy survey, but let's try standard flow.
        raise

    obs_cmb = CMBLensing(cosmology, cmb_survey)

    # f_NL values to iterate
    f_nl_values = [-50, 0, 50]

    results = {"bb": {}, "bk": {}}

    # BBH Bias parameters (base)
    bias_config = bbh_config.get("bias", {})
    bias_type = bias_config.get("type", "constant")
    bias_const = bias_config.get("const", 1.5)
    bias_exponent = bias_config.get("exponent", 1.0)

    # PNG universality relation parameter from cosmology config
    cosmology_config = config.get("cosmology", {})
    universality_relation_p = cosmology_config.get("universality_relation_p", 1.0)

    # Redshift array for kernels
    z_arr = np.linspace(
        integ_config.get("zmin", 0.001), integ_config.get("zmax_bbh", 6.0), npoints
    )

    for f_nl in f_nl_values:
        logger.info(f"Computing for f_NL = {f_nl}")

        # Setup BBH Observable
        gw_survey = GWSurvey.from_gwtc_file(
            cosmology, n_events=n_events, input_dir=input_dir
        )

        # Base bias
        from corrtracers.bias import get_bias

        bias_b = get_bias(z_arr, bias_type, bias_const, bias_exponent)

        kernels: list[Kernel] = [
            DensityKernel.from_survey(cosmology, gw_survey, bias=bias_b, z=z_arr)
        ]

        # Add PNG kernel
        if f_nl != 0:
            kernels.append(
                DensityPNGKernel.from_survey(
                    cosmology,
                    gw_survey,
                    bias=bias_b,
                    z=z_arr,
                    f_NL=f_nl,
                    p=universality_relation_p,
                )
            )

        obs_bbh = BinaryBlackHoleClustering(cosmology, gw_survey, kernels=kernels)

        # Compute spectra
        # Auto BBH
        cl_bb = compute_angular_cl(obs_bbh, obs_bbh, ells, k_arr)
        results["bb"][f_nl] = cl_bb

        # Cross BBH-CMB
        cl_bk = compute_angular_cl(obs_bbh, obs_cmb, ells, k_arr)
        results["bk"][f_nl] = cl_bk

    # Plotting
    logger.info("Generating plots...")
    fig, axes = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

    # Color map
    colors = {-50: "blue", 0: "black", 50: "red"}
    styles = {-50: "--", 0: "-", 50: "-."}

    # BBH Auto
    ax0 = axes[0]
    for f_nl in f_nl_values:
        cl = results["bb"][f_nl]
        ax0.loglog(
            ells,
            cl,
            label=f"$f_{{NL}} = {f_nl}$",
            color=colors.get(f_nl, "k"),
            linestyle=styles.get(f_nl, "-"),
        )

    ax0.set_ylabel(r"$C_\ell^{bb}$", fontsize=12)
    ax0.legend()
    ax0.set_title("BBH Auto-Correlation")
    ax0.grid(True, which="both", linestyle="--", alpha=0.5)

    # BBH-CMB Cross
    ax1 = axes[1]
    for f_nl in f_nl_values:
        cl = results["bk"][f_nl]
        # Use symlog or just loglog (usually cross correlation is positive for large scales but let's check)
        # Assuming positive for this scale range, or use absolute value if needed?
        # Typically Density-Lensing cross correlation is positive.
        ax1.loglog(
            ells,
            cl,
            label=f"$f_{{NL}} = {f_nl}$",
            color=colors.get(f_nl, "k"),
            linestyle=styles.get(f_nl, "-"),
        )

    ax1.set_xlabel(r"Multipole $\ell$", fontsize=12)
    ax1.set_ylabel(r"$C_\ell^{b\kappa}$", fontsize=12)
    ax1.set_title("BBH-CMB Lensing Cross-Correlation")
    ax1.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plot_path = output_dir / "bbh_cmb_fnl_analysis.png"
    plt.savefig(plot_path)
    logger.info(f"Plot saved to {plot_path}")

    # Zoom-in plot (ell <= 100, linear y-axis)
    ell_zoom_max = 100
    zoom_mask = ells <= ell_zoom_max
    ells_zoom = ells[zoom_mask]

    fig_zoom, axes_zoom = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

    # BBH Auto (zoomed)
    ax0_zoom = axes_zoom[0]
    for f_nl in f_nl_values:
        cl = results["bb"][f_nl][zoom_mask]
        ax0_zoom.semilogx(
            ells_zoom,
            cl,
            label=f"$f_{{NL}} = {f_nl}$",
            color=colors.get(f_nl, "k"),
            linestyle=styles.get(f_nl, "-"),
        )

    ax0_zoom.set_ylabel(r"$C_\ell^{bb}$", fontsize=12)
    ax0_zoom.legend()
    ax0_zoom.set_title(r"BBH Auto-Correlation ($\ell \leq 100$)")
    ax0_zoom.grid(True, which="both", linestyle="--", alpha=0.5)

    # BBH-CMB Cross (zoomed)
    ax1_zoom = axes_zoom[1]
    for f_nl in f_nl_values:
        cl = results["bk"][f_nl][zoom_mask]
        ax1_zoom.semilogx(
            ells_zoom,
            cl,
            label=f"$f_{{NL}} = {f_nl}$",
            color=colors.get(f_nl, "k"),
            linestyle=styles.get(f_nl, "-"),
        )

    ax1_zoom.set_xlabel(r"Multipole $\ell$", fontsize=12)
    ax1_zoom.set_ylabel(r"$C_\ell^{b\kappa}$", fontsize=12)
    ax1_zoom.set_title(r"BBH-CMB Lensing Cross-Correlation ($\ell \leq 100$)")
    ax1_zoom.grid(True, which="both", linestyle="--", alpha=0.5)

    plt.tight_layout()
    zoom_plot_path = output_dir / "bbh_cmb_fnl_analysis_zoom.png"
    plt.savefig(zoom_plot_path)
    logger.info(f"Zoom plot saved to {zoom_plot_path}")

    # Also save data
    np.savez(output_dir / "fnl_results.npz", ells=ells, **results)


if __name__ == "__main__":
    main()

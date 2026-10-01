"""Compute angular power spectra for BBH and CMB Lensing with varying f_NL.

This script computes the auto and cross angular power spectra for Binary Black Hole (BBH)
clustering and CMB Lensing observables for different values of the local primordial
non-Gaussianity parameter f_NL.

Run as: python scripts/f_nl_analysis.py path/to/config.toml
"""

import logging

import matplotlib.pyplot as plt
import numpy as np
from corrtracers.config import AppSettings
from corrtracers.correlations import AngularClIntegrator
from corrtracers.kernel import (
    DensityKernel,
    DensityPNGKernel,
    Kernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
)
from corrtracers.surveys import (
    CMBLensingSurvey,
    GWSurvey,
)

from corrtracers.cosmology import CAMBCosmology
from corrtracers.params import CosmologyParams
from corrtracers.utils import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


def setup_cosmology(settings: AppSettings) -> CAMBCosmology:
    """Setup cosmology from settings."""
    cosmology_params = CosmologyParams.from_settings(settings.cosmology)
    integ = settings.integration

    return CAMBCosmology.from_params(
        cosmology_params,
        zmin=integ.zmin,
        zmax=integ.zmax,
        kmax=integ.kmax,
        lmax=integ.lmax,
        npoints=integ.npoints,
    )


def main():
    settings = AppSettings.from_cli(
        description="Analyze f_NL impact on BBH and CMB Lensing."
    )

    cosmology = setup_cosmology(settings)
    settings.output_dir.mkdir(parents=True, exist_ok=True)

    integ = settings.integration
    ells = np.arange(integ.lmin, integ.lmax + 1)
    k_arr = np.geomspace(integ.kmin, integ.kmax, integ.npoints)

    # Survey setup
    bbh_settings = settings.tracers.binary_black_holes
    n_events = bbh_settings.n_events
    cmb_survey_name = settings.tracers.cmb_lensing.survey

    # Setup CMB Observable (constant across f_NL)
    logger.info("Setting up CMB Lensing Observable")
    try:
        cmb_survey = CMBLensingSurvey.from_noise_file(
            cmb_survey_name, input_dir=settings.input_dir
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

    obs_cmb = CMBLensing(cmb_survey)

    # f_NL values to iterate
    f_nl_values = [-50, 0, 50]

    results = {"bb": {}, "bk": {}}

    # BBH Bias parameters (base)
    bias_cfg = bbh_settings.bias
    bias_type = bias_cfg.type
    bias_const = bias_cfg.const
    bias_exponent = bias_cfg.exponent

    # PNG universality relation parameter from cosmology settings
    universality_relation_p = settings.cosmology.universality_relation_p

    # Redshift array for kernels
    z_arr = np.linspace(integ.zmin, integ.zmax_bbh, integ.npoints)

    for f_nl in f_nl_values:
        logger.info(f"Computing for f_NL = {f_nl}")

        # Setup BBH Observable
        gw_survey = GWSurvey.from_gwtc_file(
            cosmology, n_events=n_events, input_dir=settings.input_dir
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

        obs_bbh = BinaryBlackHoleClustering(gw_survey, kernels=kernels)

        # Compute spectra from full matrix
        cl_matrix = AngularClIntegrator(
            [obs_bbh, obs_cmb], ells, k_arr, cosmology, integrator="fftlog"
        ).angular_cl_matrix(include_noise=False)
        results["bb"][f_nl] = cl_matrix[:, 0, 0]
        results["bk"][f_nl] = cl_matrix[:, 0, 1]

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
    plot_path = settings.output_dir / "bbh_cmb_fnl_analysis.png"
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
    zoom_plot_path = settings.output_dir / "bbh_cmb_fnl_analysis_zoom.png"
    plt.savefig(zoom_plot_path)
    logger.info(f"Zoom plot saved to {zoom_plot_path}")

    # Also save data
    np.savez(settings.output_dir / "fnl_results.npz", ells=ells, **results)

    # Dump settings for reproducibility
    settings.dump_json_file(settings.output_dir / "settings.json")


if __name__ == "__main__":
    main()

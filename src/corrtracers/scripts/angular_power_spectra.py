"""Compute angular power spectra using the new Observable API and CAMB backend.

This script implements the calculations from angular_power_spectra_camb.ipynb,
computing C_ell for multi-tracer combinations (peculiar velocity, galaxy clustering,
BBH clustering, CMB lensing) using both Limber and fftlog (non-Limber) integration.

Run as: angular_power_spectra path/to/config.toml

Outputs are saved as individual .npy files to the directory specified in
config['output_dir'], along with a copy of the configuration file.
"""

import logging
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import numpy.typing as npt

from corrtracers.bias import get_bias
from corrtracers.camb import CAMBQuantities
from corrtracers.config import Config
from corrtracers.correlations import (
    AngularPowerSpectrum,
    compute_angular_cl_from_observables,
    compute_angular_cl_limber,
)
from corrtracers.cosmology import CAMBCosmology
from corrtracers.kernel import DensityKernel, PeculiarVelocityKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    Observable,
    PeculiarVelocity,
)
from corrtracers.surveys import (
    CMBLensingSurvey,
    GWSurvey,
    NumberCountsSurvey,
)
from corrtracers.tracers import TracerType
from corrtracers.utils import (
    configure_logging,
    create_array,
    multipole_damping_factor_from_sky_area_uncertainty,
)

configure_logging()
logger = logging.getLogger(__name__)


def setup_observables(
    config: Config,
) -> Tuple[
    CAMBCosmology,
    Dict[str, Dict[str, Observable]],
    BinaryBlackHoleClustering,
    CMBLensing,
]:
    """Initialize cosmology and all observables from configuration.

    Parameters
    ----------
    config : Config
        Configuration object

    Returns
    -------
    tuple
        (cosmology, survey_observables, bbh_observable, cmb_observable)
    """
    # --- 1. Setup Cosmology ---
    logger.info("Setting up Cosmology")
    h = config["cosmology.h"]
    Omega_b_h2 = config["cosmology.Omega_b_h2"]
    Omega_c_h2 = config["cosmology.Omega_c_h2"]
    A_s = config["cosmology.A_s"]
    n_s = config["cosmology.n_s"]
    Neff = config.get("cosmology.Neff", 3.046)
    m_nu = config.get("cosmology.m_nu", 0.0)

    zmin = config["angular_power_spectra.camb.zmin"]
    zmax_bbh = config["angular_power_spectra.camb.zmax_bbh"]
    zmax_surveys = config["angular_power_spectra.camb.zmax_surveys"]
    npoints = config["angular_power_spectra.camb.npoints"]
    nsparse = config.get("angular_power_spectra.camb.nsparse", 256)
    accuracy_boost = config.get("angular_power_spectra.camb.accuracy_boost", 4)
    kmax = config.get("angular_power_spectra.kmax", 100)
    lmax = config["angular_power_spectra.lmax"]

    z_surveys = create_array(zmin, zmax_surveys, npoints)
    z_bbh = create_array(zmin, zmax_bbh, npoints)

    quantities = CAMBQuantities.from_arguments(
        zmin=zmin,
        zmax=zmax_bbh,
        kmax=kmax,
        lmax=lmax,
        npoints=npoints,
        nsparse=nsparse,
        h=h,
        Omega_b_h2=Omega_b_h2,
        Omega_c_h2=Omega_c_h2,
        A_s=A_s,
        n_s=n_s,
        Neff=Neff,
        m_nu=m_nu,
        accuracy_boost=accuracy_boost,
        matter_power_spectrum="linear",
    )
    cosmology = CAMBCosmology(quantities)

    input_dir = Path(config["input_dir"])

    # --- 2. Setup Survey Observables (Galaxy & PV) ---
    survey_observables = {}
    surveys_to_load = config["surveys"]

    # Tracer config
    alpha = config.get("tracers.peculiar_velocity.alpha", 0.2)
    bias_type_g = config["tracers.galaxy_clustering.bias.type"]
    bias_const_g = config["tracers.galaxy_clustering.bias.const"]
    bias_exponent_g = config.get("tracers.galaxy_clustering.bias.exponent", 1)

    for survey_name in surveys_to_load:
        logger.info(f"Setting up observables for {survey_name}")

        # Load survey data
        survey = NumberCountsSurvey.from_file(survey_name, input_dir=input_dir)

        # Peculiar Velocity Observable
        kernel_u = PeculiarVelocityKernel.from_survey(cosmology, survey, z=z_surveys)
        obs_u = PeculiarVelocity(cosmology, survey, kernels=[kernel_u], alpha=alpha)

        # Galaxy Clustering Observable
        # Need to compute bias array matching survey redshifts
        bias_g = get_bias(
            z_surveys,
            bias_type=bias_type_g,
            const=bias_const_g,
            exponent=bias_exponent_g,
        )
        # Create DensityKernel
        kernel_g = DensityKernel.from_survey(
            cosmology, survey, bias=bias_g, z=z_surveys
        )
        obs_g = GalaxyClustering(cosmology, survey, kernels=[kernel_g])

        survey_observables[survey_name] = {"u": obs_u, "g": obs_g}

        logger.info(
            f"  {survey_name}: shot_noise_u={obs_u.shot_noise:.2e}, "
            f"shot_noise_g={obs_g.shot_noise:.2e}"
        )

    # --- 3. Setup BBH Observable ---
    logger.info("Setting up BBH Observable")
    n_events = config.get("tracers.binary_black_holes.n_events", 50)

    # Load GW survey (handles dL -> z conversion)
    gw_survey = GWSurvey.from_gwtc_file(
        cosmology, n_events=n_events, input_dir=input_dir
    )

    # BBH Bias
    bias_type_b = config["tracers.binary_black_holes.bias.type"]
    bias_const_b = config["tracers.binary_black_holes.bias.const"]
    bias_exponent_b = config.get("tracers.binary_black_holes.bias.exponent", 1)

    bias_b = get_bias(
        z_bbh,
        bias_type=bias_type_b,
        const=bias_const_b,
        exponent=bias_exponent_b,
    )

    kernel_b = DensityKernel.from_survey(cosmology, gw_survey, bias=bias_b, z=z_bbh)
    obs_b = BinaryBlackHoleClustering(cosmology, gw_survey, kernels=[kernel_b])
    logger.info(f"  BBH: shot_noise={obs_b.shot_noise:.2e}")

    # --- 4. Setup CMB Lensing Observable ---
    logger.info("Setting up CMB Lensing Observable")
    # Use a default noise curve (e.g. Planck) or configure via config
    # For now, we'll use Planck as default if not specified
    cmb_survey_name = config.get("tracers.cmb_lensing.survey", "PLANCK")
    cmb_survey = CMBLensingSurvey.from_noise_file(cmb_survey_name, input_dir=input_dir)

    obs_k = CMBLensing(cosmology, cmb_survey)
    # Note: CMBLensing automatically creates the kernel if not provided

    return cosmology, survey_observables, obs_b, obs_k


def compute_spectrum_for_pair(
    obs_i: Observable,
    obs_j: Observable,
    config: Config,
    ells: npt.NDArray,
    k_arr: npt.NDArray,
    z_arr: npt.NDArray,
    damping_factor: npt.NDArray | None = None,
    survey_label: str | None = None,
) -> List[AngularPowerSpectrum]:
    """Compute angular power spectra for a pair of observables.

    Computes C_ell using all configured methods (Limber/FFTLog).

    Parameters
    ----------
    obs_i : Observable
        First observable
    obs_j : Observable
        Second observable
    config : Config
        Configuration object
    ells : array_like
        Multipole array
    k_arr : array_like
        k array for FFTLog
    z_arr : array_like
        Array of redshifts for Limber integral
    damping_factor : array_like, optional
        BBH damping factor
    survey_label : str, optional
        Label for the survey (if applicable)

    Returns
    -------
    List[AngularPowerSpectrum]
        List of computed spectra (one for each method)
    """
    methods = config.get("angular_power_spectra.methods", ["fftlog", "limber"])
    if isinstance(methods, str):
        methods = [methods]

    spectra = []

    # Determine tracer types for labeling
    type_i = obs_i.tracer_type
    type_j = obs_j.tracer_type

    # Check if we need to apply BBH damping
    # Damping applies if one of the tracers is BBH
    apply_damping = config.get("angular_power_spectra.apply_bbh_damping", True)
    is_bbh_i = type_i == TracerType.BBH_CLUSTERING
    is_bbh_j = type_j == TracerType.BBH_CLUSTERING

    for method in methods:
        cl = None
        if method == "limber":
            # Limber integration
            # Note: compute_angular_cl_limber expects window_function() method
            # which Observable provides.
            cl = compute_angular_cl_limber(obs_i, obs_j, obs_i.cosmology, ells, z_arr)
        elif method == "fftlog":
            # FFTLog integration
            cl = compute_angular_cl_from_observables(obs_i, obs_j, ells, k_arr)
        else:
            logger.warning(f"Unknown method: {method}")
            continue

        # Apply BBH damping
        if apply_damping and damping_factor is not None:
            if is_bbh_i and is_bbh_j:
                # Auto-correlation: damping squared
                cl = cl * damping_factor**2
            elif is_bbh_i or is_bbh_j:
                # Cross-correlation: damping once
                cl = cl * damping_factor

        spectra.append(
            AngularPowerSpectrum(
                cl=cl,
                ells=ells,
                tracer_type_i=type_i,
                tracer_type_j=type_j,
                method=method,
                survey=survey_label,
            )
        )

    return spectra


def save_outputs(
    output_dir: Path,
    ells: npt.NDArray,
    spectra: List[AngularPowerSpectrum],
    config: Config,
    k_arr: npt.NDArray | None = None,
    chi_arr: npt.NDArray | None = None,
    damping_factor: npt.NDArray | None = None,
    survey_observables: Dict | None = None,
    obs_b: Observable | None = None,
    obs_k: Observable | None = None,
):
    """Save all outputs to .npy files and copy config."""
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Saving outputs to {output_dir}")

    # Save core arrays
    np.save(output_dir / "ells.npy", ells)
    if k_arr is not None:
        np.save(output_dir / "k_array.npy", k_arr)
    if chi_arr is not None:
        np.save(output_dir / "chi_array.npy", chi_arr)
    if damping_factor is not None:
        np.save(output_dir / "bbh_damping_factor.npy", damping_factor)

    # Save spectra
    for spec in spectra:
        spec.to_file(output_dir)
        logger.info(f"  Saved {spec.filename}")

    # Save kernels/windows if requested
    save_kernels = config.get("angular_power_spectra.save_kernels", False)
    save_windows = config.get("angular_power_spectra.save_window_functions", False)

    # Helper to save observable internals
    def save_obs_internals(obs: Observable, label: str, survey: str | None = None):
        suffix = f"_{survey}" if survey else ""

        if save_kernels and hasattr(obs, "kernel"):
            # Observable.kernel returns the total kernel interpolator
            try:
                # We need to evaluate it on the k grid to save it as array
                # Or access the internal cached values if available
                # For now, let's just save the k and kernel from the first kernel component
                # as a proxy, or if compute_kernel was called, we might have it.
                # Actually, Observable.kernel property returns the cached interpolator
                # from the last compute_kernel call.
                k_interp = obs.kernel
                np.save(output_dir / f"kernel_{label}{suffix}_k.npy", k_interp.k)
                np.save(
                    output_dir / f"kernel_{label}{suffix}_kernel.npy", k_interp.kernel
                )
            except ValueError:
                pass  # Kernel not computed yet

        if save_windows:
            # Compute window on chi array
            if chi_arr is not None:
                window = obs.window_function(chi_arr)
                np.save(output_dir / f"window_{label}{suffix}.npy", window)

    if survey_observables:
        for survey, tracers in survey_observables.items():
            save_obs_internals(tracers["u"], "u", survey)
            save_obs_internals(tracers["g"], "g", survey)

    if obs_b:
        save_obs_internals(obs_b, "b")
    if obs_k:
        save_obs_internals(obs_k, "k")

    # Copy config
    if hasattr(config, "config_file") and config.config_file is not None:
        config_source = Path(config.config_file)
        if config_source.exists():
            shutil.copy2(config_source, output_dir / "config.toml")


def compute_angular_power_spectra(config: Config):
    """Main computation function."""
    # Setup
    cosmology, survey_observables, obs_b, obs_k = setup_observables(config)

    # Grids
    lmax = config["angular_power_spectra.lmax"]
    lmin = config.get("angular_power_spectra.lmin", 2)
    ells = np.arange(lmin, lmax + 1)

    kmin = config.get("angular_power_spectra.kmin", 1e-4)
    kmax = config.get("angular_power_spectra.kmax", 100)
    npoints = config.get("angular_power_spectra.camb.npoints", 1024)
    k_arr = np.geomspace(kmin, kmax, npoints)

    # Chi grid for Limber (use survey cosmology as reference)
    zmax = config["angular_power_spectra.camb.zmax_bbh"]  # Use max z
    z_arr = np.linspace(0, zmax, npoints)
    chi_arr = cosmology.comoving_radial_distance(z_arr)

    # BBH Damping
    sky_area_uncertainty = config["tracers.binary_black_holes.sky_area_uncertainty"]
    ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
        sky_area_uncertainty, degrees=True
    )
    damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)
    logger.info(f"BBH damping: ell_dampen = {ell_dampen:.1f}")

    # Pre-compute kernels for FFTLog (optional but good for caching)
    logger.info("Pre-computing kernels...")
    for survey, tracers in survey_observables.items():
        logger.info("Computing kernels for survey %s", survey)
        tracers["u"].compute_kernel(ells, k_arr)
        tracers["g"].compute_kernel(ells, k_arr)
    logger.info("Computing kernels for BBH and CMB Lensing")
    obs_b.compute_kernel(ells, k_arr)
    obs_k.compute_kernel(ells, k_arr)

    # --- Main Loop ---
    spectra_cache = {}
    all_spectra_list = []

    # 1. Survey-dependent pairs
    for survey, tracers in survey_observables.items():
        obs_u = tracers["u"]
        obs_g = tracers["g"]

        pairs = [
            (obs_u, obs_u),
            (obs_u, obs_g),
            (obs_g, obs_g),
            (obs_u, obs_b),
            (obs_g, obs_b),
            (obs_u, obs_k),
            (obs_g, obs_k),
        ]

        for obs_i, obs_j in pairs:
            logger.info(
                f"Computing {obs_i.tracer_type.value}-{obs_j.tracer_type.value} for {survey}"
            )
            specs = compute_spectrum_for_pair(
                obs_i, obs_j, config, ells, k_arr, z_arr, damping_factor, survey
            )
            all_spectra_list.extend(specs)

            # Cache logic (using first method as key for now, or list)
            # Key: (tracer_type_i, tracer_type_j, survey)
            key = (obs_i.tracer_type, obs_j.tracer_type, survey)
            spectra_cache[key] = specs

    # 2. Survey-independent pairs
    independent_pairs = [(obs_b, obs_b), (obs_k, obs_k), (obs_b, obs_k)]

    for obs_i, obs_j in independent_pairs:
        logger.info(
            f"Computing {obs_i.tracer_type.value}-{obs_j.tracer_type.value} (Survey Independent)"
        )
        specs = compute_spectrum_for_pair(
            obs_i, obs_j, config, ells, k_arr, z_arr, damping_factor, None
        )
        all_spectra_list.extend(specs)

        key = (obs_i.tracer_type, obs_j.tracer_type, None)
        spectra_cache[key] = specs

    # Save
    output_dir = Path(config["output_dir"])
    save_outputs(
        output_dir,
        ells,
        all_spectra_list,
        config,
        k_arr,
        chi_arr,
        damping_factor,
        survey_observables,
        obs_b,
        obs_k,
    )
    logger.info("Done!")


def main():
    """CLI entry point."""
    config = Config.from_cli(description=__doc__)
    compute_angular_power_spectra(config)


if __name__ == "__main__":
    main()

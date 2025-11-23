"""Compute angular power spectra using the new tracer API and CAMB backend.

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
from typing import Dict, List

import numpy as np
import numpy.typing as npt

from corrtracers.bias import get_bias
from corrtracers.camb import CAMBQuantities
from corrtracers.config import Config
from corrtracers.correlations import compute_angular_cl, compute_angular_cl_limber
from corrtracers.cosmology import CAMBCosmology
from corrtracers.correlations import AngularPowerSpectrum
from corrtracers.surveys import (
    interpolate_survey_data,
    load_gravitational_wave_data,
    load_survey_data,
)
from corrtracers.tracers import (
    BBHTracer,
    CMBLensingTracer,
    GalaxyClusteringTracer,
    PeculiarVelocityTracer,
)
from corrtracers.utils import (
    configure_logging,
    multipole_damping_factor_from_sky_area_uncertainty,
)

configure_logging()
logger = logging.getLogger(__name__)


def create_survey_tracers(
    cosmology: CAMBCosmology,
    z_arr: npt.NDArray,
    survey_data_dict: Dict,
    sky_areas: Dict[str, float],
    config: Config,
) -> Dict[str, Dict[str, PeculiarVelocityTracer | GalaxyClusteringTracer]]:
    """Create peculiar velocity and galaxy clustering tracers for each survey.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance for computing background quantities
    z_arr : array_like
        Redshift array for evaluating n(z)
    survey_data_dict : dict
        Dictionary mapping survey names to survey data DataFrames
    sky_areas : dict
        Dictionary mapping survey names to sky areas in deg²
    config : Config
        Configuration object

    Returns
    -------
    dict
        Nested dict: {survey: {'u': PeculiarVelocityTracer, 'g': GalaxyClusteringTracer}}
    """
    tracers_per_survey = {}

    # Get tracer configuration
    alpha = config.get("tracers.peculiar_velocity.alpha", 0.2)
    bias_type = config["tracers.galaxy_clustering.bias.type"]
    bias_const = config["tracers.galaxy_clustering.bias.const"]
    bias_exponent = config.get("tracers.galaxy_clustering.bias.exponent", 1)

    for survey, survey_data in survey_data_dict.items():
        logger.info(f"Creating tracers for survey {survey}")

        # Get sky area in steradians
        sky_area_deg2 = sky_areas[survey]
        sky_area_sr = sky_area_deg2 * (np.pi / 180) ** 2

        # Interpolate n(z) onto our redshift grid
        nz = interpolate_survey_data(survey_data, z_arr, bc_type="natural")

        # Create peculiar velocity tracer
        tracer_u = PeculiarVelocityTracer(
            cosmology=cosmology,
            z=z_arr,
            nz=nz,
            sky_area=sky_area_sr,
            alpha=alpha,
        )

        # Get bias for galaxy clustering
        bias = get_bias(
            z_arr,
            bias_type=bias_type,
            const=bias_const,
            exponent=bias_exponent,
        )

        # Create galaxy clustering tracer
        tracer_g = GalaxyClusteringTracer(
            cosmology=cosmology,
            z=z_arr,
            nz=nz,
            sky_area=sky_area_sr,
            bias=bias,
        )

        tracers_per_survey[survey] = {"u": tracer_u, "g": tracer_g}

        # Log shot noise values
        shot_noise_u = np.asarray(tracer_u.shot_noise()).item()
        shot_noise_g = np.asarray(tracer_g.shot_noise()).item()
        logger.info(
            f"  {survey}: sky_area={sky_area_deg2:.0f} deg², "
            f"shot_noise_u={shot_noise_u:.2e}, shot_noise_g={shot_noise_g:.2e}"
        )

    return tracers_per_survey


def create_bbh_tracer(
    cosmology: CAMBCosmology,
    z_arr: npt.NDArray,
    config: Config,
    input_dir: Path,
) -> BBHTracer:
    """Create binary black hole clustering tracer.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance (should use extended redshift range)
    z_arr : array_like
        Redshift array for BBH
    config : Config
        Configuration object
    input_dir : Path
        Directory containing gravitational wave data

    Returns
    -------
    BBHTracer
    """
    logger.info("Creating BBH clustering tracer")

    # Load GW data
    dl_arr, ndl_arr = load_gravitational_wave_data(input_dir)

    # Get bias configuration
    bias_type = config["tracers.binary_black_holes.bias.type"]
    bias_const = config["tracers.binary_black_holes.bias.const"]
    bias_exponent = config.get("tracers.binary_black_holes.bias.exponent", 1)

    bias = get_bias(
        z_arr,
        bias_type=bias_type,
        const=bias_const,
        exponent=bias_exponent,
    )

    # Get n_events
    n_events = config.get("tracers.binary_black_holes.n_events", 50)

    # Create tracer
    tracer_b = BBHTracer(
        cosmology=cosmology,
        z=z_arr,
        dl=dl_arr,
        ndl=ndl_arr,
        bias=bias,
        n_events=n_events,
    )

    shot_noise_b = np.asarray(tracer_b.shot_noise()).item()
    logger.info(f"  BBH: N_events={n_events}, shot_noise={shot_noise_b:.2e}")

    return tracer_b


def create_cmb_tracer(
    cosmology: CAMBCosmology,
    z_arr: npt.NDArray,
    z_star: float,
) -> CMBLensingTracer:
    """Create CMB lensing tracer.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance
    z_arr : array_like
        Redshift array
    z_star : float
        Redshift of last scattering surface

    Returns
    -------
    CMBLensingTracer
    """
    logger.info(f"Creating CMB lensing tracer (z_star={z_star:.2f})")

    tracer_k = CMBLensingTracer(
        cosmology=cosmology,
        z=z_arr,
    )

    shot_noise_k = np.asarray(tracer_k.shot_noise()).item()
    logger.info(f"  CMB lensing: shot_noise={shot_noise_k:.2e}")

    return tracer_k


def save_outputs(
    output_dir: Path,
    ells: npt.NDArray,
    spectra: List[AngularPowerSpectrum],
    config: Config,
    k_arr: npt.NDArray | None = None,
    chi_arr_surveys: npt.NDArray | None = None,
    chi_arr_bbh: npt.NDArray | None = None,
    damping_factor: npt.NDArray | None = None,
    tracers_per_survey: Dict | None = None,
    tracer_b: BBHTracer | None = None,
    tracer_k: CMBLensingTracer | None = None,
):
    """Save all outputs to .npy files and copy config.

    Parameters
    ----------
    output_dir : Path
        Output directory
    ells : array_like
        Multipole array
    spectra : list of AngularPowerSpectrum
        List of computed angular power spectra with metadata
    config : Config
        Configuration object (for copying)
    k_arr : array_like, optional
        k array (if fftlog method used)
    chi_arr_surveys : array_like, optional
        Comoving distance array for surveys
    chi_arr_bbh : array_like, optional
        Comoving distance array for BBH
    damping_factor : array_like, optional
        BBH damping factor array
    tracers_per_survey : dict, optional
        Survey tracers (for saving kernels/windows)
    tracer_b : BBHTracer, optional
        BBH tracer (for saving kernels/windows)
    tracer_k : CMBLensingTracer, optional
        CMB tracer (for saving kernels/windows)
    """
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Saving outputs to {output_dir}")

    # Save core arrays
    np.save(output_dir / "ells.npy", ells)
    if k_arr is not None:
        np.save(output_dir / "k_array.npy", k_arr)
    if chi_arr_surveys is not None:
        np.save(output_dir / "chi_array_surveys.npy", chi_arr_surveys)
    if chi_arr_bbh is not None:
        np.save(output_dir / "chi_array_bbh.npy", chi_arr_bbh)
    if damping_factor is not None:
        np.save(output_dir / "bbh_damping_factor.npy", damping_factor)

    # Save angular power spectra - much simpler with dataclass!
    for spec in spectra:
        spec.to_file(output_dir)
        logger.info(f"  Saved {spec.filename}")

    # Save kernels if requested
    save_kernels = config.get("angular_power_spectra.save_kernels", False)
    if save_kernels and tracers_per_survey is not None:
        logger.info("Saving tracer kernels")
        for survey, tracers in tracers_per_survey.items():
            for tracer_type, tracer in tracers.items():
                if hasattr(tracer, "kernel") and tracer.kernel is not None:
                    np.save(
                        output_dir / f"kernel_{tracer_type}_{survey}_k.npy",
                        tracer.kernel.k,
                    )
                    np.save(
                        output_dir / f"kernel_{tracer_type}_{survey}_kernel.npy",
                        tracer.kernel.kernel,
                    )

        # Save BBH and CMB kernels
        if tracer_b is not None and hasattr(tracer_b, "kernel"):
            np.save(output_dir / "kernel_b_k.npy", tracer_b.kernel.k)
            np.save(output_dir / "kernel_b_kernel.npy", tracer_b.kernel.kernel)

        if tracer_k is not None and hasattr(tracer_k, "kernel"):
            np.save(output_dir / "kernel_k_k.npy", tracer_k.kernel.k)
            np.save(output_dir / "kernel_k_kernel.npy", tracer_k.kernel.kernel)

    # Save window functions if requested
    save_windows = config.get("angular_power_spectra.save_window_functions", False)
    if save_windows and tracers_per_survey is not None:
        logger.info("Saving window functions")
        for survey, tracers in tracers_per_survey.items():
            for tracer_type, tracer in tracers.items():
                window = tracer.window_function()
                np.save(
                    output_dir / f"window_{tracer_type}_survey={survey}.npy",
                    window,
                )

        # Save BBH and CMB windows
        if tracer_b is not None:
            np.save(output_dir / "window_b.npy", tracer_b.window_function())
        if tracer_k is not None:
            np.save(output_dir / "window_k.npy", tracer_k.window_function())

    # Copy config file to output directory
    if hasattr(config, "config_file") and config.config_file is not None:
        config_source = Path(config.config_file)
        if config_source.exists():
            config_dest = output_dir / "config.toml"
            shutil.copy2(config_source, config_dest)
            logger.info(f"Copied config to {config_dest}")
        else:
            logger.warning(f"Config source file not found: {config_source}")
    else:
        logger.warning("Config file path not available")


def compute_angular_power_spectra(config: Config):
    """Main computation function.

    Parameters
    ----------
    config : Config
        Configuration object loaded from TOML file
    """
    # Get configuration parameters
    input_dir = Path(config["input_dir"])
    output_dir = Path(config["output_dir"])
    surveys = config["surveys"]

    # Multipole configuration
    lmax = config["angular_power_spectra.lmax"]
    lmin = config.get("angular_power_spectra.lmin", 2)
    ells = np.arange(lmin, lmax + 1)
    logger.info(f"Computing C_ell for ell = {lmin} to {lmax} ({len(ells)} multipoles)")

    # Integration methods
    methods = config.get("angular_power_spectra.methods", ["fftlog", "limber"])
    if isinstance(methods, str):
        methods = [methods]
    logger.info(f"Using methods: {methods}")

    # CAMB configuration
    zmin = config["angular_power_spectra.camb.zmin"]
    zmax_surveys = config["angular_power_spectra.camb.zmax_surveys"]
    zmax_bbh = config["angular_power_spectra.camb.zmax_bbh"]
    npoints = config["angular_power_spectra.camb.npoints"]
    nsparse = config.get("angular_power_spectra.camb.nsparse", 256)
    accuracy_boost = config.get("angular_power_spectra.camb.accuracy_boost", 4)

    # k grid for fftlog integration
    kmin = config.get("angular_power_spectra.kmin", 1e-4)
    kmax = config.get("angular_power_spectra.kmax", 100)
    npoints_k = config.get("angular_power_spectra.npoints_k", 1024)
    k_arr = np.geomspace(kmin, kmax, npoints_k)

    # Redshift arrays
    z_arr_surveys = np.linspace(zmin, zmax_surveys, npoints)
    z_arr_bbh = np.linspace(zmin, zmax_bbh, npoints)

    # Get cosmology parameters
    h = config["cosmology.h"]
    Omega_b_h2 = config["cosmology.Omega_b_h2"]
    Omega_c_h2 = config["cosmology.Omega_c_h2"]
    A_s = config["cosmology.A_s"]
    n_s = config["cosmology.n_s"]
    Neff = config.get("cosmology.Neff", 3.046)
    m_nu = config.get("cosmology.m_nu", 0.0)

    # Create CAMB quantities for surveys
    logger.info("Setting up CAMB for surveys")
    quantities_surveys = CAMBQuantities.from_arguments(
        zmin=zmin,
        zmax=zmax_surveys,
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
    cosmology_surveys = CAMBCosmology(quantities_surveys)

    # Create CAMB quantities for BBH (extended redshift range)
    logger.info("Setting up CAMB for BBH")
    quantities_bbh = CAMBQuantities.from_arguments(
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
    cosmology_bbh = CAMBCosmology(quantities_bbh)

    # Get z_star for CMB lensing
    z_star = quantities_surveys.derived_params["zstar"]
    logger.info(f"Redshift of last scattering: z_star = {z_star:.2f}")

    # Compute comoving distances
    chi_arr_surveys = cosmology_surveys.comoving_radial_distance(z_arr_surveys)
    chi_arr_bbh = cosmology_bbh.comoving_radial_distance(z_arr_bbh)

    # Load survey data
    logger.info("Loading survey data")
    survey_data_dict = {}
    sky_areas = {}
    for survey in surveys:
        sky_area, survey_data = load_survey_data(survey, input_dir)
        sky_areas[survey] = sky_area
        survey_data_dict[survey] = survey_data

    # Create tracers
    tracers_per_survey = create_survey_tracers(
        cosmology_surveys,
        z_arr_surveys,
        survey_data_dict,
        sky_areas,
        config,
    )

    tracer_b = create_bbh_tracer(
        cosmology_bbh,
        z_arr_bbh,
        config,
        input_dir,
    )

    tracer_k = create_cmb_tracer(
        cosmology_surveys,
        z_arr_surveys,
        z_star,
    )

    # Compute kernels if fftlog method is requested
    if "fftlog" in methods:
        logger.info("Computing tracer kernels for fftlog integration")
        for survey, tracers in tracers_per_survey.items():
            logger.info(f"  Computing kernels for {survey}")
            tracers["u"].compute_kernel(ells)
            tracers["g"].compute_kernel(ells)

        logger.info("  Computing BBH kernel")
        tracer_b.compute_kernel(ells)

        logger.info("  Computing CMB lensing kernel")
        tracer_k.compute_kernel(ells)

    # Compute BBH damping factor
    apply_damping = config.get("angular_power_spectra.apply_bbh_damping", True)
    damping_factor = None
    if apply_damping:
        sky_area_uncertainty = config["tracers.binary_black_holes.sky_area_uncertainty"]
        ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
            sky_area_uncertainty, degrees=True
        )
        damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)
        logger.info(f"BBH damping: ell_dampen = {ell_dampen:.1f}")

    # Compute angular power spectra
    spectra: List[AngularPowerSpectrum] = []

    # Survey-dependent spectra (u, g)
    for survey in surveys:
        logger.info(f"Computing C_ell for {survey}")

        tracer_u = tracers_per_survey[survey]["u"]
        tracer_g = tracers_per_survey[survey]["g"]

        # Define tracer pairs (without string labels - dataclass will generate them)
        tracer_pairs = [
            (tracer_u, tracer_u, cosmology_surveys, chi_arr_surveys),
            (tracer_u, tracer_g, cosmology_surveys, chi_arr_surveys),
            (tracer_g, tracer_g, cosmology_surveys, chi_arr_surveys),
            (tracer_u, tracer_b, cosmology_surveys, chi_arr_surveys),
            (tracer_g, tracer_b, cosmology_surveys, chi_arr_surveys),
            (tracer_u, tracer_k, cosmology_surveys, chi_arr_surveys),
            (tracer_g, tracer_k, cosmology_surveys, chi_arr_surveys),
        ]

        for t1, t2, cosmo, chi_arr in tracer_pairs:
            # Generate label for logging
            label_i = t1.tracer_type.value
            label_j = t2.tracer_type.value
            label = f"{label_i}{label_j}"

            for method in methods:
                if method == "limber":
                    logger.info(f"  Computing C_ell^{label} (Limber)")
                    cl = compute_angular_cl_limber(t1, t2, cosmo, ells, chi_arr)
                elif method == "fftlog":
                    logger.info(f"  Computing C_ell^{label} (fftlog)")
                    cl = compute_angular_cl(t1, t2, cosmo, ells, k_arr)
                else:
                    raise ValueError(f"Unknown method: {method}")

                # Apply BBH damping if needed
                if (
                    apply_damping
                    and damping_factor is not None
                    and ("b" in [label_i, label_j])
                ):
                    cl = cl * damping_factor

                # Create spectrum object
                spectra.append(
                    AngularPowerSpectrum(
                        cl=cl,
                        ells=ells,
                        tracer_type_i=t1.tracer_type,
                        tracer_type_j=t2.tracer_type,
                        method=method,
                        survey=survey,
                    )
                )

    # Survey-independent spectra (b, k)
    logger.info("Computing survey-independent C_ell")
    independent_pairs = [
        (tracer_b, tracer_b, cosmology_bbh, chi_arr_bbh),
        (tracer_k, tracer_k, cosmology_surveys, chi_arr_surveys),
        (tracer_b, tracer_k, cosmology_surveys, chi_arr_surveys),
    ]

    for t1, t2, cosmo, chi_arr in independent_pairs:
        # Generate label for logging
        label_i = t1.tracer_type.value
        label_j = t2.tracer_type.value
        label = f"{label_i}{label_j}"

        for method in methods:
            if method == "limber":
                logger.info(f"  Computing C_ell^{label} (Limber)")
                cl = compute_angular_cl_limber(t1, t2, cosmo, ells, chi_arr)
            elif method == "fftlog":
                logger.info(f"  Computing C_ell^{label} (fftlog)")
                cl = compute_angular_cl(t1, t2, cosmo, ells, k_arr)
            else:
                raise ValueError(f"Unknown method: {method}")

            # Apply BBH damping
            if (
                apply_damping
                and damping_factor is not None
                and ("b" in [label_i, label_j])
            ):
                # Auto-correlation gets damping squared
                if label_i == label_j == "b":
                    cl = cl * damping_factor**2
                else:
                    cl = cl * damping_factor

            # Create spectrum object (no survey for independent spectra)
            spectra.append(
                AngularPowerSpectrum(
                    cl=cl,
                    ells=ells,
                    tracer_type_i=t1.tracer_type,
                    tracer_type_j=t2.tracer_type,
                    method=method,
                    survey=None,
                )
            )

    # Save outputs
    save_outputs(
        output_dir=output_dir,
        ells=ells,
        spectra=spectra,
        config=config,
        k_arr=k_arr if "fftlog" in methods else None,
        chi_arr_surveys=chi_arr_surveys,
        chi_arr_bbh=chi_arr_bbh,
        damping_factor=damping_factor,
        tracers_per_survey=tracers_per_survey,
        tracer_b=tracer_b,
        tracer_k=tracer_k,
    )

    logger.info("Done!")


def main():
    """CLI entry point."""
    config = Config.from_cli(description=__doc__)
    compute_angular_power_spectra(config)


if __name__ == "__main__":
    main()

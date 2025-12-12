"""Compute angular power spectra using the new Observable API and CAMB backend.

This script implements the calculations from angular_power_spectra.ipynb,
computing C_ell for multi-tracer combinations (peculiar velocity, galaxy clustering,
BBH clustering, CMB lensing) using both Limber and fftlog (non-Limber) integration.

Run as: angular_power_spectra path/to/config.toml

Outputs are saved as individual .npy files to the directory specified in
config['output_dir'], along with a copy of the configuration file.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List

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
from corrtracers.covariance import (
    compute_auto_covariance,
    compute_cross_covariance,
)
from corrtracers.kernel import (
    DensityKernel,
    DensityPNGKernel,
    Kernel,
    PeculiarVelocityKernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    Observable,
    PeculiarVelocity,
)
from corrtracers.surveys import (
    CMBLensingNoiseData,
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


# --- Parameter Dataclasses ---


@dataclass
class CosmologyParams:
    """Cosmological parameters for CAMB."""

    h: float
    Omega_b_h2: float
    Omega_c_h2: float
    A_s: float
    n_s: float
    Neff: float = 3.046
    m_nu: float = 0.0


@dataclass
class IntegrationParams:
    """Integration and grid parameters."""

    lmin: int
    lmax: int
    kmin: float
    kmax: float
    npoints: int
    zmin: float
    zmax_surveys: float
    zmax_bbh: float
    nsparse: int
    accuracy_boost: int
    methods: list[str]


@dataclass
class BiasParams:
    """Bias model parameters."""

    type: str
    const: float
    exponent: float = 1.0
    f_NL: float = 0.0
    p: float = 1.0


@dataclass
class SetupResult:
    """Container for setup_observables results."""

    cosmology: CAMBCosmology
    survey_observables: dict[str, dict[str, Observable]]
    bbh_observable: BinaryBlackHoleClustering
    cmb_observable: CMBLensing


# --- Setup Functions ---


def create_cosmology(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
) -> CAMBCosmology:
    """Create CAMB cosmology from explicit parameters.

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmological parameters (h, Omega_b_h2, etc.)
    integration_params : IntegrationParams
        Integration grid parameters

    Returns
    -------
    CAMBCosmology
        Initialized cosmology object
    """
    logger.info("Setting up Cosmology")

    quantities = CAMBQuantities.from_arguments(
        zmin=integration_params.zmin,
        zmax=integration_params.zmax_bbh,
        kmax=integration_params.kmax,
        lmax=integration_params.lmax,
        npoints=integration_params.npoints,
        nsparse=integration_params.nsparse,
        h=cosmology_params.h,
        Omega_b_h2=cosmology_params.Omega_b_h2,
        Omega_c_h2=cosmology_params.Omega_c_h2,
        A_s=cosmology_params.A_s,
        n_s=cosmology_params.n_s,
        Neff=cosmology_params.Neff,
        m_nu=cosmology_params.m_nu,
        accuracy_boost=integration_params.accuracy_boost,
        matter_power_spectrum="linear",
    )
    return CAMBCosmology(quantities)


def create_survey_observables(
    cosmology: CAMBCosmology,
    survey_names: list[str],
    z_arr: npt.NDArray,
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
) -> dict[str, dict[str, Observable]]:
    """Create peculiar velocity and galaxy observables for each survey.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology object
    survey_names : list[str]
        List of survey names to load (e.g., ["DESI", "4HS"])
    z_arr : np.ndarray
        Redshift array for kernel computation
    input_dir : Path
        Directory containing survey data files
    alpha : float
        Velocity uncertainty parameter for peculiar velocity
    galaxy_bias : BiasParams
        Galaxy bias model parameters

    Returns
    -------
    dict[str, dict[str, Observable]]
        Nested dict: {survey_name: {"u": PeculiarVelocity, "g": GalaxyClustering}}
    """
    survey_observables: dict[str, dict[str, Observable]] = {}

    bias_g = get_bias(
        z_arr,
        bias_type=galaxy_bias.type,
        const=galaxy_bias.const,
        exponent=galaxy_bias.exponent,
    )

    for survey_name in survey_names:
        logger.info(f"Setting up observables for {survey_name}")

        survey = NumberCountsSurvey.from_file(survey_name, input_dir=input_dir)

        # Peculiar Velocity
        kernel_u = PeculiarVelocityKernel.from_survey(cosmology, survey, z=z_arr)
        obs_u = PeculiarVelocity(cosmology, survey, kernels=[kernel_u], alpha=alpha)

        # Galaxy Clustering
        galaxy_kernels: List[Kernel] = [
            DensityKernel.from_survey(cosmology, survey, bias=bias_g, z=z_arr)
        ]
        if galaxy_bias.f_NL != 0.0:
            galaxy_kernels.append(
                DensityPNGKernel.from_survey(
                    cosmology,
                    survey,
                    bias=bias_g,
                    z=z_arr,
                    f_NL=galaxy_bias.f_NL,
                    p=galaxy_bias.p,
                )
            )
        obs_g = GalaxyClustering(cosmology, survey, kernels=galaxy_kernels)

        survey_observables[survey_name] = {"u": obs_u, "g": obs_g}

        logger.info(
            f"  {survey_name}: shot_noise_u={obs_u.shot_noise:.2e}, "
            f"shot_noise_g={obs_g.shot_noise:.2e}"
        )

    return survey_observables


def create_bbh_observable(
    cosmology: CAMBCosmology,
    z_arr: npt.NDArray,
    input_dir: Path,
    n_events: int,
    bias: BiasParams,
) -> BinaryBlackHoleClustering:
    """Create BBH clustering observable.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology object
    z_arr : np.ndarray
        Redshift array for kernel computation
    input_dir : Path
        Directory containing GW data files
    n_events : int
        Number of BBH events
    bias : BiasParams
        BBH bias model parameters

    Returns
    -------
    BinaryBlackHoleClustering
        BBH observable
    """
    logger.info("Setting up BBH Observable")

    gw_survey = GWSurvey.from_gwtc_file(
        cosmology, n_events=n_events, input_dir=input_dir
    )

    bias_b = get_bias(
        z_arr,
        bias_type=bias.type,
        const=bias.const,
        exponent=bias.exponent,
    )

    bbh_kernels: List[Kernel] = [
        DensityKernel.from_survey(cosmology, gw_survey, bias=bias_b, z=z_arr)
    ]
    if bias.f_NL != 0.0:
        bbh_kernels.append(
            DensityPNGKernel.from_survey(
                cosmology,
                gw_survey,
                bias=bias_b,
                z=z_arr,
                f_NL=bias.f_NL,
                p=bias.p,
            )
        )
    obs_b = BinaryBlackHoleClustering(cosmology, gw_survey, kernels=bbh_kernels)

    logger.info(f"  BBH: shot_noise={obs_b.shot_noise:.2e}")
    return obs_b


def create_cmb_observable(
    cosmology: CAMBCosmology,
    input_dir: Path,
    survey_name: str,
) -> CMBLensing:
    """Create CMB lensing observable.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology object
    input_dir : Path
        Directory containing CMB noise files
    survey_name : str
        CMB survey name (e.g., "PLANCK", "CMB_S4_REALISTIC")

    Returns
    -------
    CMBLensing
        CMB lensing observable
    """
    logger.info("Setting up CMB Lensing Observable")

    cmb_survey = CMBLensingSurvey.from_noise_file(survey_name, input_dir=input_dir)
    return CMBLensing(cosmology, cmb_survey)


def setup_observables(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: list[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_n_events: int,
    bbh_bias: BiasParams,
    cmb_survey: str,
) -> SetupResult:
    """Initialize cosmology and all observables.

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmological parameters
    integration_params : IntegrationParams
        Integration grid parameters
    survey_names : list[str]
        List of survey names to load
    input_dir : Path
        Directory containing input data files
    alpha : float
        Velocity uncertainty parameter
    galaxy_bias : BiasParams
        Galaxy bias model parameters
    bbh_n_events : int
        Number of BBH events
    bbh_bias : BiasParams
        BBH bias model parameters
    cmb_survey : str
        CMB survey name

    Returns
    -------
    SetupResult
        Container with cosmology and all observables
    """
    cosmology = create_cosmology(cosmology_params, integration_params)

    z_surveys = create_array(
        integration_params.zmin,
        integration_params.zmax_surveys,
        integration_params.npoints,
    )
    z_bbh = create_array(
        integration_params.zmin,
        integration_params.zmax_bbh,
        integration_params.npoints,
    )

    survey_observables = create_survey_observables(
        cosmology=cosmology,
        survey_names=survey_names,
        z_arr=z_surveys,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
    )

    obs_b = create_bbh_observable(
        cosmology=cosmology,
        z_arr=z_bbh,
        input_dir=input_dir,
        n_events=bbh_n_events,
        bias=bbh_bias,
    )

    obs_k = create_cmb_observable(
        cosmology=cosmology,
        input_dir=input_dir,
        survey_name=cmb_survey,
    )

    return SetupResult(
        cosmology=cosmology,
        survey_observables=survey_observables,
        bbh_observable=obs_b,
        cmb_observable=obs_k,
    )


# --- Computation Functions ---


def compute_spectrum_for_pair(
    obs_i: Observable,
    obs_j: Observable,
    ells: npt.NDArray,
    k_arr: npt.NDArray,
    z_arr: npt.NDArray,
    methods: list[str],
    damping_factor: npt.NDArray | None = None,
    apply_damping: bool = True,
    survey_label: str | None = None,
) -> list[AngularPowerSpectrum]:
    """Compute angular power spectra for a pair of observables.

    Computes C_ell using all specified methods (Limber/FFTLog).

    Parameters
    ----------
    obs_i : Observable
        First observable
    obs_j : Observable
        Second observable
    ells : np.ndarray
        Multipole array
    k_arr : np.ndarray
        k array for FFTLog integration
    z_arr : np.ndarray
        Redshift array for Limber integration
    methods : list[str]
        Integration methods to use (e.g., ["fftlog", "limber"])
    damping_factor : np.ndarray, optional
        BBH damping factor array
    apply_damping : bool, default=True
        Whether to apply BBH damping
    survey_label : str, optional
        Survey label for output naming

    Returns
    -------
    list[AngularPowerSpectrum]
        List of computed spectra (one for each method)
    """
    spectra = []

    type_i = obs_i.tracer_type
    type_j = obs_j.tracer_type

    is_bbh_i = type_i == TracerType.BBH_CLUSTERING
    is_bbh_j = type_j == TracerType.BBH_CLUSTERING

    for method in methods:
        cl = None
        if method == "limber":
            cl = compute_angular_cl_limber(obs_i, obs_j, obs_i.cosmology, ells, z_arr)
        elif method == "fftlog":
            cl = compute_angular_cl_from_observables(obs_i, obs_j, ells, k_arr)
        else:
            logger.warning(f"Unknown method: {method}")
            continue

        # Apply BBH damping
        if apply_damping and damping_factor is not None:
            if is_bbh_i and is_bbh_j:
                cl = cl * damping_factor**2
            elif is_bbh_i or is_bbh_j:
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


def compute_covariances(
    spectra: list[AngularPowerSpectrum],
    survey_observables: dict[str, dict[str, Observable]],
    obs_b: Observable,
    obs_k: Observable,
    ells: npt.NDArray,
    input_dir: Path,
) -> None:
    """Compute covariances for all angular power spectra in-place.

    Parameters
    ----------
    spectra : list[AngularPowerSpectrum]
        List of computed angular power spectra to add covariances to
    survey_observables : dict
        Nested dict of observables: {survey: {"u": obs_u, "g": obs_g}}
    obs_b : Observable
        BBH observable
    obs_k : Observable
        CMB lensing observable
    ells : np.ndarray
        Multipole array
    input_dir : Path
        Directory containing input data (for CMB noise files)
    """
    logger.info("Computing covariances")

    # Build noise map: (tracer_type, survey) -> {noise_key: noise_array}
    noise_map: dict[tuple, dict[str, npt.NDArray]] = {}

    # Survey-dependent observables
    for survey, tracers in survey_observables.items():
        for tracer_key, obs in tracers.items():
            noise = obs.noise_spectrum(ells)
            noise_map[(obs.tracer_type, survey)] = {"default": noise}

    # BBH (survey-independent)
    noise_b = obs_b.noise_spectrum(ells)
    noise_map[(obs_b.tracer_type, None)] = {"default": noise_b}

    # CMB lensing - compute noise for all available CMB surveys
    noise_k_dict: dict[str, npt.NDArray] = {}
    for noise_data in CMBLensingNoiseData:
        try:
            cmb_survey = CMBLensingSurvey.from_noise_file(
                noise_data.name, input_dir=input_dir
            )
            noise_k = cmb_survey.noise_spectrum(ells)
            noise_k_dict[noise_data.name] = noise_k
            logger.info(f"  Computed noise for CMB survey: {noise_data.name}")
        except Exception as e:
            logger.warning(
                f"  Could not compute noise for CMB survey {noise_data.name}: {e}"
            )
    noise_map[(obs_k.tracer_type, None)] = noise_k_dict

    # Build C_ell lookup map for retrieving auto-spectra
    cl_map: dict[tuple, npt.NDArray] = {}
    for spec in spectra:
        t1 = spec.tracer_type_i
        t2 = spec.tracer_type_j
        # Sort by value to be consistent with map keys
        if t1.value > t2.value:
            t1, t2 = t2, t1
        key = (t1, t2, spec.survey, spec.method)
        cl_map[key] = spec.cl

    # Build sky area map
    sky_areas: dict[str, float] = {}
    for survey, tracers in survey_observables.items():
        obs = list(tracers.values())[0]
        sky_areas[survey] = obs.survey.sky_area

    # Compute covariance for each spectrum
    for spec in spectra:
        t1 = spec.tracer_type_i
        t2 = spec.tracer_type_j
        survey = spec.survey
        method = spec.method

        # Determine f_sky
        f_sky = 1.0
        if survey is not None:
            sky_area_sr = sky_areas[survey]
            f_sky = sky_area_sr / (4 * np.pi)

        # Helper to get noise key
        def get_noise_key(tracer_type, s):
            if tracer_type.value in ["u", "g"]:
                return (tracer_type, s)
            else:
                return (tracer_type, None)

        noise_1_dict = noise_map.get(get_noise_key(t1, survey))
        noise_2_dict = noise_map.get(get_noise_key(t2, survey))

        if noise_1_dict is None or noise_2_dict is None:
            logger.warning(f"Missing noise for covariance of {spec.label}, skipping.")
            continue

        # Helper to get auto-spectrum key
        def get_cl_key(tracer_type, s, m):
            if tracer_type.value in ["u", "g"]:
                return (tracer_type, tracer_type, s, m)
            else:
                return (tracer_type, tracer_type, None, m)

        cl_11 = cl_map.get(get_cl_key(t1, survey, method))
        cl_22 = cl_map.get(get_cl_key(t2, survey, method))

        if cl_11 is None or cl_22 is None:
            logger.warning(
                f"Missing auto-spectra for covariance of {spec.label}, skipping."
            )
            continue

        # Determine which noise keys to iterate over
        noise_keys = set(noise_1_dict.keys()) | set(noise_2_dict.keys())
        real_keys = [k for k in noise_keys if k != "default"]
        if not real_keys:
            real_keys = ["default"]

        cov_dict: dict[str, npt.NDArray] = {}
        for key in real_keys:
            n1 = noise_1_dict.get(key, noise_1_dict.get("default"))
            n2 = noise_2_dict.get(key, noise_2_dict.get("default"))

            if n1 is None or n2 is None:
                continue

            if spec.is_auto_correlation:
                cov = compute_auto_covariance(ells, spec.cl, n1, f_sky)
            else:
                cov = compute_cross_covariance(
                    ells,
                    cl_11,
                    cl_22,
                    spec.cl,
                    n1,
                    n2,
                    noise_12=None,
                    f_sky=f_sky,
                )
            cov_dict[key] = cov

        if len(cov_dict) == 1 and "default" in cov_dict:
            spec.covariance = cov_dict["default"]
        else:
            spec.covariance = cov_dict


# --- Output Functions ---


def save_outputs(
    output_dir: Path,
    ells: npt.NDArray,
    spectra: list[AngularPowerSpectrum],
    config_file: Path | None = None,
    k_arr: npt.NDArray | None = None,
    chi_arr: npt.NDArray | None = None,
    damping_factor: npt.NDArray | None = None,
    save_kernels: bool = False,
    save_windows: bool = False,
    survey_observables: dict[str, dict[str, Observable]] | None = None,
    obs_b: Observable | None = None,
    obs_k: Observable | None = None,
) -> None:
    """Save all outputs to .npy files and copy config.

    Parameters
    ----------
    output_dir : Path
        Output directory
    ells : np.ndarray
        Multipole array
    spectra : list[AngularPowerSpectrum]
        Computed power spectra
    config_file : Path, optional
        Path to config file to copy
    k_arr : np.ndarray, optional
        k array to save
    chi_arr : np.ndarray, optional
        Comoving distance array to save
    damping_factor : np.ndarray, optional
        BBH damping factor to save
    save_kernels : bool, default=False
        Whether to save kernel arrays
    save_windows : bool, default=False
        Whether to save window function arrays
    survey_observables : dict, optional
        Survey observables for kernel/window saving
    obs_b : Observable, optional
        BBH observable for kernel/window saving
    obs_k : Observable, optional
        CMB lensing observable for kernel/window saving
    """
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

    # Helper to save observable internals
    def save_obs_internals(obs: Observable, label: str, survey: str | None = None):
        suffix = f"_{survey}" if survey else ""

        if save_kernels:
            try:
                k_interp = obs.kernel
                np.save(output_dir / f"kernel_{label}{suffix}_k.npy", k_interp.k)
                np.save(
                    output_dir / f"kernel_{label}{suffix}_kernel.npy", k_interp.kernel
                )
            except ValueError:
                pass

        if save_windows and chi_arr is not None:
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
    if config_file is not None and config_file.exists():
        shutil.copy2(config_file, output_dir / "config.toml")


# --- Main Computation ---


def get_angular_power_spectra(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: list[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    bbh_n_events: int,
    bbh_sky_area_uncertainty: float,
    cmb_survey: str,
    apply_bbh_damping: bool = True,
) -> tuple[
    list[AngularPowerSpectrum],
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    npt.NDArray,
    dict[str, dict[str, Observable]],
    Observable,
    Observable,
]:
    """Compute angular power spectra without saving to disk.

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmological parameters
    integration_params : IntegrationParams
        Integration grid parameters
    survey_names : list[str]
        List of survey names
    input_dir : Path
        Input data directory
    alpha : float
        Velocity uncertainty parameter
    galaxy_bias : BiasParams
        Galaxy bias parameters
    bbh_bias : BiasParams
        BBH bias parameters
    bbh_n_events : int
        Number of BBH events
    bbh_sky_area_uncertainty : float
        BBH sky area uncertainty in deg^2
    cmb_survey : str
        CMB survey name
    apply_bbh_damping : bool, default=True
        Whether to apply BBH damping

    Returns
    -------
    tuple
        (spectra, ells, k_arr, chi_arr, damping_factor, survey_observables, obs_b, obs_k)
    """
    # Setup observables
    result = setup_observables(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
        bbh_n_events=bbh_n_events,
        bbh_bias=bbh_bias,
        cmb_survey=cmb_survey,
    )

    cosmology = result.cosmology
    survey_observables = result.survey_observables
    obs_b = result.bbh_observable
    obs_k = result.cmb_observable

    # Grids
    ells = np.arange(integration_params.lmin, integration_params.lmax + 1)
    k_arr = np.geomspace(
        integration_params.kmin,
        integration_params.kmax,
        integration_params.npoints,
    )
    z_arr = np.linspace(1e-3, integration_params.zmax_bbh, integration_params.npoints)
    chi_arr = cosmology.comoving_radial_distance(z_arr)

    # BBH Damping
    ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
        bbh_sky_area_uncertainty, degrees=True
    )
    damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)
    logger.info(f"BBH damping: ell_dampen = {ell_dampen:.1f}")

    # Pre-compute kernels
    logger.info("Pre-computing kernels...")
    for survey, tracers in survey_observables.items():
        logger.info("Computing kernels for survey %s", survey)
        tracers["u"].compute_kernel(ells, k_arr)
        tracers["g"].compute_kernel(ells, k_arr)
    logger.info("Computing kernels for BBH and CMB Lensing")
    obs_b.compute_kernel(ells, k_arr)
    obs_k.compute_kernel(ells, k_arr)

    # Use geomspace for CMB lensing to properly sample the kernel peak at z ~ 1-2
    # while extending to z_star ~ 1100. Linear spacing is too sparse at low z.
    z_arr_cmb = create_array(
        integration_params.zmin,
        obs_k.cosmology.z_star,
        integration_params.npoints,
        spacing="geometric",
    )

    # Compute spectra
    all_spectra: list[AngularPowerSpectrum] = []
    methods = integration_params.methods

    # Survey-dependent pairs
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
                f"Computing {obs_i.tracer_type.value}-{obs_j.tracer_type.value} "
                f"for {survey}"
            )

            _zarr = z_arr_cmb if obs_j.tracer_type == TracerType.CMB_LENSING else z_arr

            specs = compute_spectrum_for_pair(
                obs_i=obs_i,
                obs_j=obs_j,
                ells=ells,
                k_arr=k_arr,
                z_arr=_zarr,
                methods=methods,
                damping_factor=damping_factor,
                apply_damping=apply_bbh_damping,
                survey_label=survey,
            )
            all_spectra.extend(specs)

    # Survey-independent pairs
    independent_pairs = [(obs_b, obs_b), (obs_k, obs_k), (obs_b, obs_k)]

    for obs_i, obs_j in independent_pairs:
        _zarr = z_arr_cmb if obs_j.tracer_type == TracerType.CMB_LENSING else z_arr
        logger.info(f"Computing {obs_i.tracer_type.value}-{obs_j.tracer_type.value} ")
        specs = compute_spectrum_for_pair(
            obs_i=obs_i,
            obs_j=obs_j,
            ells=ells,
            k_arr=k_arr,
            z_arr=_zarr,
            methods=methods,
            damping_factor=damping_factor,
            apply_damping=apply_bbh_damping,
            survey_label=None,
        )
        all_spectra.extend(specs)

    # Compute covariances
    compute_covariances(
        spectra=all_spectra,
        survey_observables=survey_observables,
        obs_b=obs_b,
        obs_k=obs_k,
        ells=ells,
        input_dir=input_dir,
    )

    return (
        all_spectra,
        ells,
        k_arr,
        chi_arr,
        damping_factor,
        survey_observables,
        obs_b,
        obs_k,
    )


def compute_angular_power_spectra(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: list[str],
    input_dir: Path,
    output_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    bbh_n_events: int,
    bbh_sky_area_uncertainty: float,
    cmb_survey: str,
    apply_bbh_damping: bool = True,
    save_kernels: bool = False,
    save_windows: bool = False,
    config_file: Path | None = None,
) -> None:
    """Main computation function (wrapper for saving).

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmological parameters
    integration_params : IntegrationParams
        Integration grid parameters
    survey_names : list[str]
        List of survey names
    input_dir : Path
        Input data directory
    output_dir : Path
        Output directory
    alpha : float
        Velocity uncertainty parameter
    galaxy_bias : BiasParams
        Galaxy bias parameters
    bbh_bias : BiasParams
        BBH bias parameters
    bbh_n_events : int
        Number of BBH events
    bbh_sky_area_uncertainty : float
        BBH sky area uncertainty in deg^2
    cmb_survey : str
        CMB survey name
    apply_bbh_damping : bool, default=True
        Whether to apply BBH damping
    save_kernels : bool, default=False
        Whether to save kernel arrays
    save_windows : bool, default=False
        Whether to save window function arrays
    config_file : Path, optional
        Config file to copy to output
    """
    (
        all_spectra,
        ells,
        k_arr,
        chi_arr,
        damping_factor,
        survey_observables,
        obs_b,
        obs_k,
    ) = get_angular_power_spectra(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        bbh_n_events=bbh_n_events,
        bbh_sky_area_uncertainty=bbh_sky_area_uncertainty,
        cmb_survey=cmb_survey,
        apply_bbh_damping=apply_bbh_damping,
    )

    # Save outputs
    save_outputs(
        output_dir=output_dir,
        ells=ells,
        spectra=all_spectra,
        config_file=config_file,
        k_arr=k_arr,
        chi_arr=chi_arr,
        damping_factor=damping_factor,
        save_kernels=save_kernels,
        save_windows=save_windows,
        survey_observables=survey_observables,
        obs_b=obs_b,
        obs_k=obs_k,
    )
    logger.info("Done!")


def main():
    """CLI entry point."""
    config = Config.from_cli(description=__doc__)

    # Extract all parameters from config
    cosmology_params = CosmologyParams(
        h=config["cosmology.h"],
        Omega_b_h2=config["cosmology.Omega_b_h2"],
        Omega_c_h2=config["cosmology.Omega_c_h2"],
        A_s=config["cosmology.A_s"],
        n_s=config["cosmology.n_s"],
        Neff=config.get("cosmology.Neff", 3.046),
        m_nu=config.get("cosmology.m_nu", 0.0),
    )

    methods = config.get("angular_power_spectra.methods", ["fftlog", "limber"])
    if isinstance(methods, str):
        methods = [methods]

    integration_params = IntegrationParams(
        lmin=config.get("angular_power_spectra.lmin", 2),
        lmax=config["angular_power_spectra.lmax"],
        kmin=config.get("angular_power_spectra.kmin", 1e-4),
        kmax=config.get("angular_power_spectra.kmax", 100),
        npoints=config.get("angular_power_spectra.npoints", 1024),
        zmin=config["angular_power_spectra.zmin"],
        zmax_surveys=config["angular_power_spectra.zmax_surveys"],
        zmax_bbh=config["angular_power_spectra.zmax_bbh"],
        nsparse=config.get("angular_power_spectra.nsparse", 256),
        accuracy_boost=config.get("angular_power_spectra.accuracy_boost", 4),
        methods=methods,
    )

    galaxy_bias = BiasParams(
        type=config["tracers.galaxy_clustering.bias.type"],
        const=config["tracers.galaxy_clustering.bias.const"],
        exponent=config.get("tracers.galaxy_clustering.bias.exponent", 1.0),
        f_NL=config.get("tracers.galaxy_clustering.bias.f_NL", 0.0),
        p=config.get("tracers.galaxy_clustering.bias.p", 1.0),
    )

    bbh_bias = BiasParams(
        type=config["tracers.binary_black_holes.bias.type"],
        const=config["tracers.binary_black_holes.bias.const"],
        exponent=config.get("tracers.binary_black_holes.bias.exponent", 1.0),
        f_NL=config.get("tracers.binary_black_holes.bias.f_NL", 0.0),
        p=config.get("tracers.binary_black_holes.bias.p", 1.0),
    )

    # Call main computation with explicit parameters
    compute_angular_power_spectra(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=config["surveys"],
        input_dir=Path(config["input_dir"]),
        output_dir=Path(config["output_dir"]),
        alpha=config.get("tracers.peculiar_velocity.alpha", 0.2),
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        bbh_n_events=config.get("tracers.binary_black_holes.n_events", 50),
        bbh_sky_area_uncertainty=config[
            "tracers.binary_black_holes.sky_area_uncertainty"
        ],
        cmb_survey=config.get("tracers.cmb_lensing.survey", "PLANCK"),
        apply_bbh_damping=config.get("angular_power_spectra.apply_bbh_damping", True),
        save_kernels=config.get("angular_power_spectra.save_kernels", False),
        save_windows=config.get("angular_power_spectra.save_window_functions", False),
        config_file=Path(config.config_file) if config.config_file else None,
    )


if __name__ == "__main__":
    main()

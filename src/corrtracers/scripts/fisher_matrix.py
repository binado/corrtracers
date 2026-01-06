"""Compute Fisher Matrix for angular power spectra.

This script calculates the Fisher information matrix for cosmological and
tracer parameters from angular power spectra C_ell. It uses numerical
derivatives via central finite differences.

Usage:
    pixi run -e dev python src/corrtracers/scripts/fisher_matrix.py config.toml

The config file should include a [fisher] section specifying which parameters
to include in the Fisher analysis.
"""

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np

from corrtracers.bias import get_bias
from corrtracers.config import Config
from corrtracers.cosmology import CAMBCosmology
from corrtracers.derivatives import (
    ObservablePairIndex,
    compute_all_derivatives,
    compute_cl_matrix,
)
from corrtracers.fisher import FisherResult, compute_fisher_analysis
from corrtracers.kernel import DensityKernel, DensityPNGKernel, PeculiarVelocityKernel
from corrtracers.observables import (
    CMBLensing,
    GalaxyClustering,
    Observable,
    PeculiarVelocity,
)
from corrtracers.params import CosmologyParams, Parameter, ParameterList
from corrtracers.scripts.angular_power_spectra import (
    BiasParams,
    IntegrationParams,
    create_cosmology,
)
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey
from corrtracers.utils import configure_logging

configure_logging()
logger = logging.getLogger(__name__)


@dataclass
class FisherParams:
    """Fisher matrix computation parameters."""

    cosmology_params: List[str]  # e.g., ["h", "Omega_c"]
    include_f_NL: bool = False
    include_bias: bool = False
    delta: float = 1e-3
    relative: bool = True


def create_observable_updater(
    observables: List[Observable],
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
) -> Callable[[str, float], None]:
    """
    Create a function that updates observables when a parameter changes.

    This factory creates an updater that can modify cosmology and bias
    parameters for all observables.

    Parameters
    ----------
    observables : List[Observable]
        List of observables to update
    cosmology_params : CosmologyParams
        Current cosmology parameters
    integration_params : IntegrationParams
        Integration parameters
    survey_names : List[str]
        Survey names
    input_dir : Path
        Input directory
    alpha : float
        Velocity uncertainty
    galaxy_bias : BiasParams
        Galaxy bias parameters

    Returns
    -------
    Callable[[str, float], None]
        Function that updates observables for a given parameter change
    """
    # Store state that will be mutated
    state = {
        "cosmology": None,
        "cosmology_params": cosmology_params,
    }

    def updater(param_name: str, new_value: float) -> None:
        """Update all observables for parameter change."""
        # Check if cosmology parameter
        cosmo_param_names = [
            "h",
            "Omega_b",
            "Omega_c",
            "A_s",
            "n_s",
            "N_eff",
            "m_nu",
            "Omega_k",
            "w0",
            "wa",
        ]

        if param_name in cosmo_param_names:
            # Create new cosmology with perturbed parameter
            current_value = getattr(state["cosmology_params"], param_name).value
            delta = new_value - current_value
            new_cosmo_params = state["cosmology_params"].with_perturbed_parameter(
                param_name, delta=delta, relative=False
            )
            new_cosmology = create_cosmology(new_cosmo_params, integration_params)

            # Update all observables
            for obs in observables:
                obs.cosmology = new_cosmology
                for kernel in obs.kernels:
                    kernel.cosmology = new_cosmology
                obs.clear_cache()

            state["cosmology"] = new_cosmology

        elif param_name == "f_NL":
            # Update f_NL in PNG kernels
            for obs in observables:
                for kernel in obs.kernels:
                    if isinstance(kernel, DensityPNGKernel):
                        kernel.f_NL = new_value
                obs.clear_cache()

        elif param_name.startswith("bias_"):
            # Update bias (would need more sophisticated handling for per-tracer bias)
            logger.warning(
                f"Bias parameter updates not yet fully implemented: {param_name}"
            )

    return updater


def setup_fisher_observables(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    cmb_survey: str,
    tracers: List[str],
    f_NL: float = 0.0,
) -> tuple[List[Observable], CAMBCosmology, float]:
    """
    Set up observables for Fisher matrix computation.

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmology parameters
    integration_params : IntegrationParams
        Integration parameters
    survey_names : List[str]
        Survey names to include
    input_dir : Path
        Input data directory
    alpha : float
        Velocity uncertainty
    galaxy_bias : BiasParams
        Galaxy bias parameters
    cmb_survey : str
        CMB survey name
    tracers : List[str]
        Tracer types to include: "u", "g", "b", "k"
    f_NL : float
        Primordial non-Gaussianity parameter (from cosmology config)

    Returns
    -------
    tuple[List[Observable], CAMBCosmology, float]
        List of observables, cosmology instance, and minimum f_sky
    """
    cosmology = create_cosmology(cosmology_params, integration_params)

    z_arr = np.linspace(
        integration_params.zmin,
        integration_params.zmax_surveys,
        integration_params.npoints,
    )

    bias_g = get_bias(
        z_arr,
        bias_type=galaxy_bias.type,
        const=galaxy_bias.const,
        exponent=galaxy_bias.exponent,
    )

    observables: List[Observable] = []

    for survey_name in survey_names:
        logger.info(f"Setting up observables for {survey_name}")
        survey = NumberCountsSurvey.from_file(
            survey_name, cosmology, input_dir=input_dir
        )

        if "u" in tracers:
            kernel_u = PeculiarVelocityKernel.from_survey(cosmology, survey, z=z_arr)
            obs_u = PeculiarVelocity(cosmology, survey, kernels=[kernel_u], alpha=alpha)
            observables.append(obs_u)

        if "g" in tracers:
            galaxy_kernels = [
                DensityKernel.from_survey(cosmology, survey, bias=bias_g, z=z_arr)
            ]
            if f_NL != 0.0:
                galaxy_kernels.append(
                    DensityPNGKernel.from_survey(
                        cosmology,
                        survey,
                        bias=bias_g,
                        z=z_arr,
                        f_NL=f_NL,
                        p=galaxy_bias.p,
                    )
                )
            obs_g = GalaxyClustering(cosmology, survey, kernels=galaxy_kernels)
            observables.append(obs_g)

    # BBH clustering
    if "b" in tracers:
        from corrtracers.surveys import GWSurvey
        from corrtracers.observables import BinaryBlackHoleClustering

        gw_survey = GWSurvey.from_gwtc_file(cosmology, n_events=50, input_dir=input_dir)
        z_bbh = np.linspace(
            integration_params.zmin,
            integration_params.zmax_bbh,
            integration_params.npoints,
        )
        bias_b = get_bias(
            z_bbh,
            bias_type=bbh_bias.type,
            const=bbh_bias.const,
            exponent=bbh_bias.exponent,
        )
        bbh_kernels = [
            DensityKernel.from_survey(cosmology, gw_survey, bias=bias_b, z=z_bbh)
        ]
        if f_NL != 0.0:
            bbh_kernels.append(
                DensityPNGKernel.from_survey(
                    cosmology,
                    gw_survey,
                    bias=bias_b,
                    z=z_bbh,
                    f_NL=f_NL,
                    p=bbh_bias.p,
                )
            )
        obs_b = BinaryBlackHoleClustering(cosmology, gw_survey, kernels=bbh_kernels)
        observables.append(obs_b)

    if "k" in tracers:
        cmb_survey_obj = CMBLensingSurvey.from_noise_file(
            cmb_survey, input_dir=input_dir
        )
        obs_k = CMBLensing(cosmology, cmb_survey_obj)
        observables.append(obs_k)

    # Compute minimum f_sky from all observables
    f_sky_values = []
    for obs in observables:
        sky_area = obs.survey.sky_area
        f_sky = sky_area / (4 * np.pi)
        f_sky_values.append(f_sky)

    min_f_sky = min(f_sky_values) if f_sky_values else 1.0
    logger.info(
        f"Using f_sky = {min_f_sky:.4f} (minimum of {len(f_sky_values)} observables)"
    )

    return observables, cosmology, min_f_sky


def compute_fisher(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    fisher_params: FisherParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    cmb_survey: str,
    tracers: List[str],
    f_NL: float = 0.0,
) -> FisherResult:
    """
    Compute Fisher matrix.

    Parameters
    ----------
    cosmology_params : CosmologyParams
        Cosmology parameters
    integration_params : IntegrationParams
        Integration parameters
    fisher_params : FisherParams
        Fisher calculation parameters
    survey_names : List[str]
        Survey names
    input_dir : Path
        Input directory
    alpha : float
        Velocity uncertainty
    galaxy_bias : BiasParams
        Galaxy bias
    cmb_survey : str
        CMB survey name
    tracers : List[str]
        Tracers to include
    f_NL : float
        Primordial non-Gaussianity parameter

    Returns
    -------
    FisherResult
        Fisher matrix result
    """
    logger.info("Setting up observables for Fisher matrix computation")

    observables, cosmology, f_sky = setup_fisher_observables(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        cmb_survey=cmb_survey,
        tracers=tracers,
        f_NL=f_NL,
    )

    # Create pair index
    pair_index = ObservablePairIndex(observables=observables)
    logger.info(f"Fisher matrix will use {pair_index.n_observables} observables")

    # Set up grids
    ells = np.arange(integration_params.lmin, integration_params.lmax + 1)
    k = np.geomspace(
        integration_params.kmin,
        integration_params.kmax,
        integration_params.npoints,
    )

    # Pre-compute kernels
    logger.info("Pre-computing kernels...")
    for obs in observables:
        obs.compute_kernel(ells, k)

    # Compute fiducial C_ell matrix
    logger.info("Computing fiducial C_ell matrix")
    cl_matrix = compute_cl_matrix(pair_index, ells, k, include_noise=True)

    # Build parameter list
    # Map derived parameter names to underlying Parameter fields
    derived_to_base = {
        "H0": "h",  # H0 = 100 * h
        "Omega_m": None,  # Omega_m = Omega_b + Omega_c (needs special handling)
    }

    active_params: List[Parameter] = []
    for param_name in fisher_params.cosmology_params:
        if param_name in derived_to_base:
            base_name = derived_to_base[param_name]
            if base_name is None:
                # Omega_m requires varying both Omega_b and Omega_c together
                # For now, we'll vary Omega_c as proxy for Omega_m
                logger.warning(
                    f"Parameter '{param_name}' is derived. Using 'Omega_c' as proxy."
                )
                param = cosmology_params.Omega_c
            else:
                param = getattr(cosmology_params, base_name)
        else:
            attr = getattr(cosmology_params, param_name, None)
            if not isinstance(attr, Parameter):
                raise ValueError(
                    f"Unknown parameter '{param_name}'. Valid cosmology parameters: "
                    "h, Omega_b, Omega_c, A_s, n_s, N_eff, m_nu, Omega_k, w0, wa"
                )
            param = attr
        param.is_active = True
        active_params.append(param)

    if fisher_params.include_f_NL:
        f_NL_param = Parameter(
            name="f_NL",
            value=f_NL,  # Use f_NL from function parameter (cosmology config)
            latex_label=r"$f_{\mathrm{NL}}$",
            is_active=True,
        )
        active_params.append(f_NL_param)

    parameter_list = ParameterList(
        cosmology_params=cosmology_params,
        tracer_params=[p for p in active_params if p.name == "f_NL"],
    )

    # Create updater
    updater = create_observable_updater(
        observables=observables,
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
    )

    # Compute derivatives
    logger.info(f"Computing derivatives for {len(active_params)} parameters")
    cl_derivatives = compute_all_derivatives(
        parameters=active_params,
        pair_index=pair_index,
        observable_updater=updater,
        ells=ells,
        k=k,
        delta=fisher_params.delta,
        relative=fisher_params.relative,
        include_noise=True,
    )

    # Compute Fisher matrix
    logger.info("Computing Fisher matrix")
    result = compute_fisher_analysis(
        cl_derivatives=cl_derivatives,
        cl_matrix=cl_matrix,
        ells=ells,
        parameters=parameter_list,
        f_sky=f_sky,
    )

    return result


def main():
    """CLI entry point."""
    config = Config.from_cli(description=__doc__)

    # Extract cosmology parameters
    cosmology_params = CosmologyParams.from_config(config)

    methods = config.get("angular_power_spectra.methods", ["fftlog"])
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
        f_NL=0.0,  # f_NL is now read from cosmology section
        p=config.get("tracers.galaxy_clustering.bias.p", 1.0),
    )

    bbh_bias = BiasParams(
        type=config["tracers.binary_black_holes.bias.type"],
        const=config["tracers.binary_black_holes.bias.const"],
        exponent=config.get("tracers.binary_black_holes.bias.exponent", 1.0),
        f_NL=0.0,  # f_NL is now read from cosmology section
        p=config.get("tracers.binary_black_holes.bias.p", 1.0),
    )

    # Read f_NL from cosmology section
    f_NL = config.get("cosmology.f_NL", 0.0)
    logger.info(f"Using f_NL = {f_NL} from cosmology config")

    # Fisher-specific configuration
    fisher_params = FisherParams(
        cosmology_params=config.get("fisher.cosmology_params", ["h", "Omega_c"]),
        include_f_NL=config.get("fisher.include_f_NL", False),
        include_bias=config.get("fisher.include_bias", False),
        delta=config.get("fisher.delta", 1e-3),
        relative=config.get("fisher.relative", True),
    )

    tracers = config.get("fisher.tracers", ["u", "g", "k"])

    # Compute Fisher matrix (f_sky computed automatically from observables)
    result = compute_fisher(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        fisher_params=fisher_params,
        survey_names=config["surveys"],
        input_dir=Path(config["input_dir"]),
        alpha=config.get("tracers.peculiar_velocity.alpha", 0.2),
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        cmb_survey=config.get("tracers.cmb_lensing.survey", "PLANCK"),
        tracers=tracers,
        f_NL=f_NL,
    )

    # Save results
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "fisher_matrix.npz"
    result.to_file(output_file)
    logger.info(f"Saved Fisher matrix to {output_file}")

    # Copy config
    if config.config_file:
        shutil.copy2(config.config_file, output_dir / "config.toml")

    # Print results
    logger.info("Fisher Matrix Results:")
    logger.info(f"  Parameters: {result.parameter_names}")
    logger.info(f"  Fiducial values: {result.parameter_values}")

    marg_errors = result.marginalized_errors()
    cond_errors = result.conditional_errors()

    logger.info("  Marginalized 1-sigma errors:")
    for name, err in marg_errors.items():
        logger.info(f"    {name}: {err:.6e}")

    logger.info("  Conditional 1-sigma errors:")
    for name, err in cond_errors.items():
        logger.info(f"    {name}: {err:.6e}")


if __name__ == "__main__":
    main()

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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import numpy as np
import numpy.typing as npt

from corrtracers.bias import get_bias
from corrtracers.config import AppSettings, IntegrationMethod, LimberZMaxStrategy
from corrtracers.cosmology import CAMBCosmology
from corrtracers.derivatives import compute_cl_derivatives, compute_cl_matrix
from corrtracers.fisher import FisherResult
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


# Allowed base parameters for Fisher analysis
ALLOWED_COSMOLOGY_PARAMS = frozenset(CosmologyParams.param_names())

# Derived parameters that require chain rule (not yet supported)
DERIVED_PARAMS = frozenset({"H0", "Omega_m", "Omega_b_h2", "Omega_c_h2", "Omega_m_h2"})


@dataclass
class FisherParams:
    """Fisher matrix computation parameters."""

    cosmology_params: List[str]
    include_f_NL: bool = False
    include_bias: bool = False
    delta: float = 1e-3
    relative: bool = True
    integration_method: IntegrationMethod = "fftlog"
    zmax_bound_strategy: LimberZMaxStrategy = "min"


def _validate_cosmology_params(param_names: List[str]) -> None:
    """
    Validate that requested cosmology parameters are allowed.

    Raises ValueError for derived parameters or unknown parameters.
    """
    for name in param_names:
        if name in DERIVED_PARAMS:
            raise ValueError(
                f"Derived parameter '{name}' is not supported for Fisher analysis. "
                f"Use base parameters instead. For H0, use 'h'. "
                f"For Omega_m, vary 'Omega_b' and 'Omega_c' separately."
            )
        if name not in ALLOWED_COSMOLOGY_PARAMS:
            raise ValueError(
                f"Unknown cosmology parameter '{name}'. "
                f"Valid parameters: {sorted(ALLOWED_COSMOLOGY_PARAMS)}"
            )


def create_observables(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    bbh_sky_area_uncertainty: float | None,
    cmb_survey: str,
    tracers: List[str],
    f_NL: float = 0.0,
) -> tuple[List[Observable], CAMBCosmology, float]:
    """
    Create observables for a given cosmology.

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
    bbh_sky_area_uncertainty : float | None
        BBH sky area uncertainty in deg^2 (None disables damping)
    cmb_survey : str
        CMB survey name
    tracers : List[str]
        Tracer types to include: "u", "g", "b", "k"
    f_NL : float
        Primordial non-Gaussianity parameter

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
        from corrtracers.observables import BinaryBlackHoleClustering
        from corrtracers.surveys import GWSurvey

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
        obs_b = BinaryBlackHoleClustering(
            cosmology,
            gw_survey,
            kernels=bbh_kernels,
            sky_area_uncertainty=bbh_sky_area_uncertainty,
        )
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

    return observables, cosmology, min_f_sky


def make_cl_evaluator(
    base_cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    bbh_sky_area_uncertainty: float | None,
    cmb_survey: str,
    tracers: List[str],
    ells: npt.NDArray,
    k: npt.NDArray,
    f_NL: float = 0.0,
    integration_method: IntegrationMethod = "fftlog",
    zmax_bound_strategy: LimberZMaxStrategy = "min",
) -> Callable[[str, float], npt.NDArray]:
    """
    Create a C_ell evaluator function for parameter variations.

    This function returns a callable that computes the C_ell matrix
    for a given parameter value, rebuilding cosmology and observables
    as needed.

    Parameters
    ----------
    base_cosmology_params : CosmologyParams
        Fiducial cosmology parameters
    integration_params : IntegrationParams
        Integration parameters
    survey_names : List[str]
        Survey names
    input_dir : Path
        Input directory
    alpha : float
        Velocity uncertainty
    galaxy_bias : BiasParams
        Galaxy bias
    bbh_sky_area_uncertainty : float | None
        BBH sky area uncertainty
    cmb_survey : str
        CMB survey name
    tracers : List[str]
        Tracers to include
    ells : npt.NDArray
        Multipole array
    k : npt.NDArray
        Wavenumber array
    f_NL : float
        Fiducial f_NL value
    integration_method : {"fftlog", "limber"}
        Integration method for C_ell evaluation
    zmax_bound_strategy : {"min", "max"}
        Strategy for Limber z_max bound. "min" uses overlap, "max" uses union.

    Returns
    -------
    Callable[[str, float], npt.NDArray]
        Function that takes (param_name, param_value) and returns C_ell matrix
    """

    def evaluate(param_name: str, param_value: float) -> npt.NDArray:
        # Determine which parameter to vary
        if param_name in CosmologyParams.param_names():
            # Compute delta from fiducial
            fiducial = getattr(base_cosmology_params, param_name).value
            delta = param_value - fiducial
            new_cosmo_params = base_cosmology_params.with_perturbed_parameter(
                param_name, delta=delta, relative=False
            )
            current_f_NL = f_NL
        elif param_name == "f_NL":
            new_cosmo_params = base_cosmology_params
            current_f_NL = param_value
        else:
            raise ValueError(f"Unknown parameter for evaluation: {param_name}")

        # Rebuild observables with new cosmology
        observables, _, _ = create_observables(
            cosmology_params=new_cosmo_params,
            integration_params=integration_params,
            survey_names=survey_names,
            input_dir=input_dir,
            alpha=alpha,
            galaxy_bias=galaxy_bias,
            bbh_bias=bbh_bias,
            bbh_sky_area_uncertainty=bbh_sky_area_uncertainty,
            cmb_survey=cmb_survey,
            tracers=tracers,
            f_NL=current_f_NL,
        )

        # Compute kernels and C_ell matrix
        for obs in observables:
            obs.compute_kernel(ells, k)

        return compute_cl_matrix(
            observables,
            ells,
            k,
            include_noise=True,
            integration_method=integration_method,
            zmax_bound_strategy=zmax_bound_strategy,
        )

    return evaluate


def compute_fisher(
    cosmology_params: CosmologyParams,
    integration_params: IntegrationParams,
    fisher_params: FisherParams,
    survey_names: List[str],
    input_dir: Path,
    alpha: float,
    galaxy_bias: BiasParams,
    bbh_bias: BiasParams,
    bbh_sky_area_uncertainty: float | None,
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
    bbh_sky_area_uncertainty : float | None
        BBH sky area uncertainty in deg^2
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
    # Validate cosmology parameters
    _validate_cosmology_params(fisher_params.cosmology_params)

    logger.info("Setting up observables for Fisher matrix computation")

    # Create fiducial observables to get f_sky and n_observables
    observables, _, f_sky = create_observables(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        bbh_sky_area_uncertainty=bbh_sky_area_uncertainty,
        cmb_survey=cmb_survey,
        tracers=tracers,
        f_NL=f_NL,
    )

    logger.info(f"Fisher matrix will use {len(observables)} observables")
    logger.info(f"Using f_sky = {f_sky:.4f}")

    # Set up grids
    ells = np.arange(integration_params.lmin, integration_params.lmax + 1)
    k = np.geomspace(
        integration_params.kmin,
        integration_params.kmax,
        integration_params.npoints,
    )

    # Pre-compute fiducial kernels and C_ell
    logger.info("Computing fiducial C_ell matrix")
    for obs in observables:
        obs.compute_kernel(ells, k)
    cl_matrix = compute_cl_matrix(
        observables,
        ells,
        k,
        include_noise=True,
        integration_method=fisher_params.integration_method,
        zmax_bound_strategy=fisher_params.zmax_bound_strategy,
    )

    # Build parameter list using functional approach
    active_param_names = list(fisher_params.cosmology_params)
    tracer_params: List[Parameter] = []

    if fisher_params.include_f_NL:
        f_NL_param = Parameter(
            name="f_NL",
            value=f_NL,
            latex_label=r"$f_{\mathrm{NL}}$",
            is_active=True,
        )
        tracer_params.append(f_NL_param)
        active_param_names.append("f_NL")

    # Create parameter list and mark active parameters
    base_param_list = ParameterList(
        cosmology_params=cosmology_params,
        tracer_params=tracer_params,
    )
    parameter_list = base_param_list.with_active(active_param_names)
    active_params = [parameter_list.get_parameter(name) for name in active_param_names]

    # Create evaluator function
    cl_evaluator = make_cl_evaluator(
        base_cosmology_params=cosmology_params,
        integration_params=integration_params,
        survey_names=survey_names,
        input_dir=input_dir,
        alpha=alpha,
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        bbh_sky_area_uncertainty=bbh_sky_area_uncertainty,
        cmb_survey=cmb_survey,
        tracers=tracers,
        ells=ells,
        k=k,
        f_NL=f_NL,
        integration_method=fisher_params.integration_method,
        zmax_bound_strategy=fisher_params.zmax_bound_strategy,
    )

    # Compute derivatives
    logger.info(f"Computing derivatives for {len(active_params)} parameters")
    param_names, cl_derivatives = compute_cl_derivatives(
        parameters=active_params,
        cl_evaluator=cl_evaluator,
        delta=fisher_params.delta,
        relative=fisher_params.relative,
    )

    # Compute Fisher matrix
    logger.info("Computing Fisher matrix")
    param_values = [p.value for p in active_params]
    result = FisherResult.from_derivatives(
        cl_derivatives=cl_derivatives,
        cl_matrix=cl_matrix,
        parameter_names=param_names,
        parameter_values=param_values,
        ells=ells,
        f_sky=f_sky,
    )

    return result


def main():
    """CLI entry point."""
    settings = AppSettings.from_cli(description=__doc__)

    cosmology_params = CosmologyParams.from_settings(settings.cosmology)

    aps = settings.angular_power_spectra
    integration_params = IntegrationParams(
        lmin=aps.lmin,
        lmax=aps.lmax,
        kmin=aps.kmin,
        kmax=aps.kmax,
        npoints=aps.npoints,
        zmin=aps.zmin,
        zmax_surveys=aps.zmax_surveys,
        zmax_bbh=aps.zmax_bbh,
        nsparse=aps.nsparse,
        accuracy_boost=aps.accuracy_boost,
        methods=aps.methods,
    )

    gb = settings.tracers.galaxy_clustering.bias
    galaxy_bias = BiasParams(
        type=gb.type,
        const=gb.const,
        exponent=gb.exponent,
        f_NL=0.0,
        p=gb.p,
    )

    bb = settings.tracers.binary_black_holes.bias
    bbh_bias = BiasParams(
        type=bb.type,
        const=bb.const,
        exponent=bb.exponent,
        f_NL=0.0,
        p=bb.p,
    )

    f_NL = settings.cosmology.f_NL
    logger.info(f"Using f_NL = {f_NL} from cosmology config")

    fisher_cfg = settings.fisher
    fisher_params = FisherParams(
        cosmology_params=fisher_cfg.cosmology_params,
        include_f_NL=fisher_cfg.include_f_NL,
        include_bias=fisher_cfg.include_bias,
        delta=fisher_cfg.delta,
        relative=fisher_cfg.relative,
        integration_method=fisher_cfg.integration_method,
        zmax_bound_strategy=fisher_cfg.zmax_bound_strategy,
    )

    result = compute_fisher(
        cosmology_params=cosmology_params,
        integration_params=integration_params,
        fisher_params=fisher_params,
        survey_names=settings.surveys,
        input_dir=settings.input_dir,
        alpha=settings.tracers.peculiar_velocity.alpha,
        galaxy_bias=galaxy_bias,
        bbh_bias=bbh_bias,
        bbh_sky_area_uncertainty=(
            settings.tracers.binary_black_holes.sky_area_uncertainty
        ),
        cmb_survey=settings.tracers.cmb_lensing.survey,
        tracers=fisher_cfg.tracers,
        f_NL=f_NL,
    )

    settings.output_dir.mkdir(parents=True, exist_ok=True)

    output_file = settings.output_dir / "fisher_matrix.npz"
    result.to_file(output_file)
    logger.info(f"Saved Fisher matrix to {output_file}")

    # Dump settings for reproducibility
    settings.dump_json_file(settings.output_dir / "settings.json")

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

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
from typing import List

import numpy as np

from corrtracers.bias import get_bias
from corrtracers.config import AppSettings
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


class ObservableUpdater:
    """
    Updates observables when parameters change for Fisher matrix computation.

    This class encapsulates the logic for updating cosmology and kernel parameters,
    providing a cleaner interface than a closure with mutable state.

    Parameters
    ----------
    observables : List[Observable]
        List of observables to update
    cosmology_params : CosmologyParams
        Current cosmology parameters
    integration_params : IntegrationParams
        Integration parameters
    """

    def __init__(
        self,
        observables: List[Observable],
        cosmology_params: CosmologyParams,
        integration_params: IntegrationParams,
    ):
        self.observables = observables
        self.cosmology_params = cosmology_params
        self.integration_params = integration_params

    def __call__(self, param_name: str, new_value: float) -> None:
        """Update all observables for parameter change."""
        if param_name in CosmologyParams.param_names():
            self._update_cosmology(param_name, new_value)
        elif param_name == "f_NL":
            self._update_fnl(new_value)
        elif param_name.startswith("bias_"):
            logger.warning(
                f"Bias parameter updates not yet fully implemented: {param_name}"
            )
            raise NotImplementedError(
                f"Fisher derivatives with respect to bias parameters are not "
                f"implemented (parameter: {param_name})."
            )

    def _update_cosmology(self, param_name: str, new_value: float) -> None:
        """Update cosmology parameter and propagate to observables."""
        current_value = getattr(self.cosmology_params, param_name).value
        delta = new_value - current_value
        new_cosmo_params = self.cosmology_params.with_perturbed_parameter(
            param_name, delta=delta, relative=False
        )
        new_cosmology = create_cosmology(new_cosmo_params, self.integration_params)

        for obs in self.observables:
            obs.cosmology = new_cosmology
            for kernel in obs.kernels:
                kernel.cosmology = new_cosmology
            obs.clear_cache()

    def _update_fnl(self, new_value: float) -> None:
        """Update f_NL in PNG kernels."""
        for obs in self.observables:
            for kernel in obs.kernels:
                if isinstance(kernel, DensityPNGKernel):
                    kernel.f_NL = new_value
            obs.clear_cache()


def setup_fisher_observables(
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
    bbh_sky_area_uncertainty : float | None
        BBH sky area uncertainty in deg^2 (None disables damping)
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
        BBH sky area uncertainty in deg^2 (None disables damping)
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
        bbh_sky_area_uncertainty=bbh_sky_area_uncertainty,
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
                    "h, Omega_b, Omega_c, A_s, n_s, Neff, m_nu, Omega_k, w0, wa"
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
    updater = ObservableUpdater(
        observables=observables,
        cosmology_params=cosmology_params,
        integration_params=integration_params,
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
        f_NL=0.0,  # f_NL is read from cosmology section
        p=gb.p,
    )

    bb = settings.tracers.binary_black_holes.bias
    bbh_bias = BiasParams(
        type=bb.type,
        const=bb.const,
        exponent=bb.exponent,
        f_NL=0.0,  # f_NL is read from cosmology section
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

"""Compute CMB and large-scale-structure angular power spectra from a TOML config.

Run this command as ``compute_angular_power_spectra path/to/config.toml``. It
loads the configuration file, builds the requested
tracers, evaluates their auto/cross spectra using ``pyccl.angular_cl``.

The script saves the multipoles plus metadata to the HDF5
file specified in ``angular_power_spectra.output_file``.

Configuration checklist for the ``config.toml`` file:
- ``cosmology`` and ``cosmology.ccl``: cosmological parameters and CCL-specific
  kwargs passed to ``corrtracers.cosmology.get_cosmology``.
- ``input_dir`` / ``output_dir``: where survey inputs live and where results are
  written.
- ``surveys``: list of survey names loadable through
  ``corrtracers.surveys.load_survey_data``; survey-dependent tracers are
  evaluated per entry here.
- ``tracers.cmb_lensing``: set ``include = true`` plus tracer-specific fields
  (e.g. ``zmin``); CAMB background quantities are pulled via
  ``corrtracers.camb.get_camb_quantities_from_config``.
- ``tracers.binary_black_holes``: toggles BBH clustering support and defines the
  redshift grid (``zmin``, ``zmax``, ``npoints``, ``z_spacing``), bias model
  (``bias.type``, ``bias.const``, optional ``exponent``), and sky-area
  uncertainty (``sky_area_uncertainty``) used for the Gaussian damping factor.
- ``tracers.peculiar_velocity`` / ``tracers.galaxy_clustering``: independent
  ``include`` switches, redshift sampling controls, matching bias configuration,
  and ``has_rsd`` for number-count tracers.
- ``angular_power_spectra``: master settings including ``backend`` (currently
  ``ccl``), multipole range (``lmin``, ``lmax``, optional ``delta_l``), and the
  output filename.
- ``angular_power_spectra.ccl``: integration tuning for CCL—``l_limber`` (or
  ``"auto"``), sampling parameters (``chi_min``, ``npoints``), Limber error
  bounds (``limber_max_error`` / ``limber_integration_method``), and optional
  ``print_integration_results`` to echo numerical diagnostics.
"""

import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import numpy.typing as npt
import pyccl as ccl

from corrtracers.bias import get_bias
from corrtracers.camb import get_camb_quantities_from_config
from corrtracers.config import Config
from corrtracers.cosmology import CAMBCosmology, CCLCosmology
from corrtracers.io import save_dict_to_hdf5
from corrtracers.surveys import (
    load_gravitational_wave_data,
    load_survey_data,
)
from corrtracers.tracers import (
    NumberCountsTracer,
    TracerType,
    create_binary_black_hole_tracer,
    create_cmb_lensing_tracer,
    create_galaxy_tracer,
    create_peculiar_velocity_tracer,
)
from corrtracers.utils import (
    configure_logging,
    create_array,
    multipole_damping_factor_from_sky_area_uncertainty,
)

configure_logging()
logger = logging.getLogger(__name__)


def _angular_cl_ccl(
    cosmology: ccl.Cosmology,
    tracer_1: ccl.Tracer,
    tracer_2: ccl.Tracer,
    ell: npt.NDArray,
    p_of_k_a: ccl.Pk2D,
    p_of_k_a_lin: ccl.Pk2D,
    l_limber: Union[int, str],
    limber_max_error: float = 0.01,
    limber_integration_method: str = "qag_quad",
    fkem_chi_min: float = 1e-2,
    fkem_Nchi: int = 4096,
    return_meta: bool = False,
) -> npt.NDArray:
    result = ccl.angular_cl(
        cosmology,
        tracer_1,
        tracer_2,
        ell,
        p_of_k_a=p_of_k_a,
        p_of_k_a_lin=p_of_k_a_lin,
        l_limber=l_limber,
        limber_max_error=limber_max_error,
        limber_integration_method=limber_integration_method,
        non_limber_integration_method="FKEM",
        fkem_chi_min=fkem_chi_min,
        fkem_Nchi=fkem_Nchi,
        return_meta=return_meta,
    )
    if return_meta:
        cl_arr: npt.NDArray = result[0]
        meta_dict: Dict[str, Any] = result[1]
        for k, v in meta_dict.items():
            logger.info("%s: %s", k, v)
    else:
        cl_arr: npt.NDArray = result
    return cl_arr


def compute_angular_power_spectra_camb(config: Config):
    input_dir = Path(config["input_dir"])

    # Get survey data
    surveys = config["surveys"]
    quantities = get_camb_quantities_from_config(config)
    cosmology = CAMBCosmology(quantities)

    lmin = config.get("angular_power_spectra.lmin", 2)
    lmax = config["angular_power_spectra.lmax"]
    delta_l = config.get("angular_power_spectra.delta_l", 1)

    ells = np.arange(lmin, lmax + 1, delta_l)
    n_ells = ells.shape[0]
    logger.info("Using %s multipoles from l = %s to l = %s", n_ells, lmin, lmax)

    windows = []
    include_bbh = config.get("tracers.binary_black_holes.include", True)
    if include_bbh:
        logger.info("Including binary black hole clustering in the analysis")
        zmin = config["tracers.binary_black_holes.zmin"]
        zmax = config["tracers.binary_black_holes.zmax"]
        npoints = config["tracers.binary_black_holes.npoints"]
        redshift_bbh_spacing = config["tracers.binary_black_holes.z_spacing"]
        redshift_bbh_array = create_array(
            zmin, zmax, npoints, spacing=redshift_bbh_spacing
        )
        bias_type_bbh = config["tracers.binary_black_holes.bias.type"]
        bias_const_bbh = config["tracers.binary_black_holes.bias.const"]
        bias_exponent_bbh = config.get("tracers.binary_black_holes.exponent", 1)
        dl_arr, ndl_arr = load_gravitational_wave_data(input_dir)
        bias_bbh = get_bias(
            redshift_bbh_array,
            bias_type_bbh,
            bias_const_bbh,
            exponent=bias_exponent_bbh,
        )
        source_window_bbh = create_binary_black_hole_tracer(
            cosmology, redshift_bbh_array, dl_arr, ndl_arr, bias_bbh
        ).as_camb_source_window()
        windows.append(source_window_bbh)

    output = {}
    include_galaxy_clustering_tracers = config["tracers.galaxy_clustering.include"]
    for survey in surveys:
        _, survey_data = load_survey_data(survey, input_dir)
        z = survey_data["z"].to_numpy()
        nz = survey_data["cz_hist"].to_numpy()
        if include_galaxy_clustering_tracers:
            bias_type_galaxy_clustering = config["tracers.galaxy_clustering.bias.type"]
            bias_const_galaxy_clustering = config[
                "tracers.galaxy_clustering.bias.const"
            ]
            bias_exponent_galaxy_clustering = config.get(
                "tracers.galaxy_clustering.exponent", 1
            )
            bias = get_bias(
                z,
                bias_type=bias_type_galaxy_clustering,
                const=bias_const_galaxy_clustering,
                exponent=bias_exponent_galaxy_clustering,
            )
            logger.info("Computing angular power spectra for survey %s", survey)
            quantities = get_camb_quantities_from_config(
                config,
                windows=[
                    *windows,
                    NumberCountsTracer(z, nz, bias).as_camb_source_window(),
                ],
            )
            source_cls = quantities.get_source_cls()
            output[survey] = source_cls

    sky_area_uncertainty = config["tracers.binary_black_holes.sky_area_uncertainty"]
    ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
        sky_area_uncertainty, degrees=True
    )

    cls_bbh_damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)
    output_dir = config["output_dir"]
    output_file = config["angular_power_spectra.output_file"]
    output_filepath = Path(output_dir) / output_file
    logger.info("Writing power spectra to %s", output_filepath)
    output_dict = {
        "ells": ells,
        "angular_power_spectra": output,
        "binary_black_hole_gaussian_beam_damping_factor": {
            "ell": ell_dampen,
            "damping_factor": cls_bbh_damping_factor,
        },
    }
    save_dict_to_hdf5(
        output_dict,
        output_filepath.with_suffix(".hdf5"),
        root="/",
        config=config,
    )


def compute_angular_power_spectra_ccl(config: Config):
    cosmology_kwargs = {**config["cosmology"], **config["cosmology.ccl"]}
    cosmology = CCLCosmology(**cosmology_kwargs)

    logger.info("Computing matter power spectrum")
    p_of_k_a_linear = cosmology.ccl_instance.get_linear_power()
    p_of_k_a = cosmology.ccl_instance.get_nonlin_power()

    input_dir = Path(config["input_dir"])

    # Get survey data
    surveys = config["surveys"]

    include_cmb_lensing = config["tracers.cmb_lensing.include"]
    tracers = {}
    if include_cmb_lensing:
        logger.info("Including CMB lensing in the analysis")
        quantities = get_camb_quantities_from_config(config)
        z_source = quantities.derived_params["zstar"]
        tracers[TracerType.CMB_LENSING.value] = create_cmb_lensing_tracer(
            cosmology.ccl_instance, z_source=z_source
        )

    include_bbh = config.get("tracers.binary_black_holes.include", True)
    if include_bbh:
        logger.info("Including binary black hole clustering in the analysis")
        zmin = config["tracers.binary_black_holes.zmin"]
        zmax = config["tracers.binary_black_holes.zmax"]
        npoints = config["tracers.binary_black_holes.npoints"]
        redshift_bbh_spacing = config["tracers.binary_black_holes.z_spacing"]
        redshift_bbh_array = create_array(
            zmin, zmax, npoints, spacing=redshift_bbh_spacing
        )
        bias_type_bbh = config["tracers.binary_black_holes.bias.type"]
        bias_const_bbh = config["tracers.binary_black_holes.bias.const"]
        bias_exponent_bbh = config.get("tracers.binary_black_holes.exponent", 1)
        dl_arr, ndl_arr = load_gravitational_wave_data()
        bias_bbh = get_bias(
            redshift_bbh_array,
            bias_type_bbh,
            bias_const_bbh,
            exponent=bias_exponent_bbh,
        )
        tracers[TracerType.BBH_CLUSTERING.value] = create_binary_black_hole_tracer(
            cosmology, redshift_bbh_array, dl_arr, ndl_arr, bias_bbh
        ).as_ccl_tracer(cosmology.ccl_instance)

    # Cl computation parameters
    lmin = config.get("angular_power_spectra.lmin", 2)
    lmax = config["angular_power_spectra.lmax"]
    delta_l = config.get("angular_power_spectra.delta_l", 1)
    l_limber = config["angular_power_spectra.ccl.l_limber"]
    return_meta = config.get(
        "angular_power_spectra.ccl.print_integration_results", default=True
    )

    ells = np.arange(lmin, lmax + 1, delta_l)
    n_ells = ells.shape[0]
    logger.info("Using %s multipoles from l = %s to l = %s", n_ells, lmin, lmax)

    include_peculiar_velocity_tracers = config["tracers.peculiar_velocity.include"]
    include_galaxy_clustering_tracers = config["tracers.galaxy_clustering.include"]

    fkem_chi_min = config["angular_power_spectra.ccl.chi_min"]
    fkem_Nchi = config["angular_power_spectra.ccl.npoints"]
    cls_dict: Dict[str, Union[np.ndarray, Dict[str, np.ndarray]]] = {}
    survey_dependent_indices = "ug"
    for survey in surveys:
        _, survey_data = load_survey_data(survey, input_dir)
        z = survey_data["z"].to_numpy()
        nz = survey_data["cz_hist"].to_numpy()
        if include_peculiar_velocity_tracers:
            tracers[TracerType.PECULIAR_VELOCITY.value] = (
                create_peculiar_velocity_tracer(cosmology.ccl_instance, z, nz)
            )
        if include_galaxy_clustering_tracers:
            bias_type_galaxy_clustering = config["tracers.galaxy_clustering.bias.type"]
            bias_const_galaxy_clustering = config[
                "tracers.galaxy_clustering.bias.const"
            ]
            bias_exponent_galaxy_clustering = config.get(
                "tracers.galaxy_clustering.exponent", 1
            )
            bias = get_bias(
                z,
                bias_type=bias_type_galaxy_clustering,
                const=bias_const_galaxy_clustering,
                exponent=bias_exponent_galaxy_clustering,
            )
            has_rsd = config["tracers.galaxy_clustering.has_rsd"]
            tracers[TracerType.GALAXY_CLUSTERING.value] = create_galaxy_tracer(
                cosmology.ccl_instance, z, nz, bias, has_rsd=has_rsd
            )
        for i in tracers:
            for j in tracers:
                label = f"{i}{j}"
                survey_dependent = (
                    i in survey_dependent_indices or j in survey_dependent_indices
                )
                if survey_dependent and survey not in cls_dict:
                    cls_dict[survey] = {}
                store = cls_dict[survey] if survey_dependent else cls_dict

                # Check if the cls have already been computed for this pair of tracers
                if label in store or label[::-1] in store:
                    continue

                if survey_dependent:
                    logger.info(
                        "Computing %s angular power spectra for survey %s",
                        label,
                        survey,
                    )
                else:
                    logger.info("Computing %s angular power spectra", label)

                store[label] = _angular_cl_ccl(
                    cosmology.ccl_instance,
                    tracers[i],
                    tracers[j],
                    ells,
                    p_of_k_a=p_of_k_a,
                    p_of_k_a_lin=p_of_k_a_linear,
                    l_limber=l_limber,
                    fkem_chi_min=fkem_chi_min,
                    fkem_Nchi=fkem_Nchi,
                    return_meta=return_meta,
                )
        del tracers["u"]
        del tracers["g"]

    sky_area_uncertainty = config["tracers.binary_black_holes.sky_area_uncertainty"]
    ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
        sky_area_uncertainty, degrees=True
    )
    cls_bbh_damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)

    output_dir = config["output_dir"]
    output_file = config["angular_power_spectra.output_file"]
    output_filepath = Path(output_dir) / output_file
    logger.info("Writing power spectra to %s", output_filepath)
    output_dict = {
        "ells": ells,
        "angular_power_spectra": cls_dict,
        "binary_black_hole_gaussian_beam_damping_factor": {
            "ell": ell_dampen,
            "damping_factor": cls_bbh_damping_factor,
        },
    }
    save_dict_to_hdf5(
        output_dict,
        output_filepath.with_suffix(".hdf5"),
        root="/",
        config=config,
    )


def main():
    config = Config.from_cli(description=__doc__)
    backend = config.get("angular_power_spectra.backend", "ccl")
    if backend == "ccl":
        logger.info("Using CCL to compute angular power spectra")
        compute_angular_power_spectra_ccl(config)
    else:
        logger.info("Using CAMB to compute angular power spectra")
        logger.info("TODO: Peculiar velocities not implemented with CAMB")
        compute_angular_power_spectra_camb(config)


if __name__ == "__main__":
    main()

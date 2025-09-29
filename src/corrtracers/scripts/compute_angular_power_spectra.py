import logging
import numbers
import sys
from pathlib import Path
from typing import Any, Dict, Union
from warnings import warn

import numpy as np
import numpy.typing as npt
import pyccl as ccl

from corrtracers.bias import get_bias
from corrtracers.camb import CAMBQuantities
from corrtracers.config import Config
from corrtracers.cosmology import get_cosmology
from corrtracers.io import save_dict_to_hdf5
from corrtracers.surveys import (
    load_gravitational_wave_data,
    load_survey_data,
)
from corrtracers.tracers import (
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


def get_camb_quantities_from_config(config: Config, **kwargs) -> CAMBQuantities:
    cosmology_config = config["cosmology"]
    cosmology_kwargs = {
        k: v for k, v in cosmology_config.items() if isinstance(v, numbers.Number)
    }
    defaults = {
        "zmin": config["angular_power_spectra.camb.zmin"],
        "zmax": config["angular_power_spectra.camb.zmax"],
        "kmax": config["angular_power_spectra.camb.kmax"],
        "lmax": config["angular_power_spectra.lmax"],
        "npoints": config["angular_power_spectra.camb.npoints"],
        "nsparse": config["angular_power_spectra.camb.nsparse"],
        "neutrino_hierarchy": config["cosmology.camb.neutrino_hierarchy"],
        "matter_power_spectrum": config["cosmology.camb.matter_power_spectrum"],
        "redshift_spacing": config["angular_power_spectra.camb.z_spacing"],
        "accuracy_boost": config["cosmology.camb.accuracy_boost"],
        **cosmology_kwargs,
    }
    merged = {**defaults, **kwargs}
    return CAMBQuantities(**merged)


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


def compute_angular_power_spectra_ccl(config: Config):
    cosmology_kwargs = {**config["cosmology"], **config["cosmology.ccl"]}
    cosmology = get_cosmology(**cosmology_kwargs)

    logger.info("Computing matter power spectrum")
    p_of_k_a_linear = cosmology.get_linear_power()
    p_of_k_a = cosmology.get_nonlin_power()

    input_dir = Path(config["input_dir"])

    # Get survey data
    surveys = config["surveys"]

    include_cmb_lensing = config["tracers.cmb_lensing.include"]
    tracers = {}
    if include_cmb_lensing:
        logger.info("Including CMB lensing in the analysis")
        quantities = get_camb_quantities_from_config(config)
        z_source = quantities.derived_params["zstar"]
        tracers["k"] = create_cmb_lensing_tracer(cosmology, z_source=z_source)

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
        tracers["b"] = create_binary_black_hole_tracer(
            cosmology, redshift_bbh_array, dl_arr, ndl_arr, bias_bbh
        )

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
            tracers["u"] = create_peculiar_velocity_tracer(cosmology, z, nz)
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
            tracers["g"] = create_galaxy_tracer(cosmology, z, nz, bias, has_rsd=has_rsd)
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
                    cosmology,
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
    config = Config.from_cli()
    backend = config.get("angular_power_spectra.backend", "ccl")
    if backend == "ccl":
        logger.info("Using CCL to compute angular power spectra")
        compute_angular_power_spectra_ccl(config)
    else:
        warn("CAMB backend not yet implemented, exiting")
        sys.exit(1)


if __name__ == "__main__":
    main()

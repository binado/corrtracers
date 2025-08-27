import logging
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyccl as ccl

from corrtracers.cosmology import get_cosmology
from corrtracers.surveys import load_survey_data
from corrtracers.tracers import (
    create_cmb_lensing_tracer,
    create_galaxy_tracer,
    create_peculiar_velocity_tracer,
)
from corrtracers.utils import configure_logging, get_config

configure_logging()
logger = logging.getLogger(__name__)


def compute_angular_power_spectra(
    cosmology: ccl.Cosmology,
    tracer_1: ccl.Tracer,
    tracer_2: ccl.Tracer,
    ell: npt.NDArray,
    p_of_k_a: ccl.Pk2D,
    p_of_k_a_lin: ccl.Pk2D,
    l_limber: Union[int, str],
    limber_max_error: float = 0.01,
    limber_integration_method: str = "qag_quad",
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


def main():
    config = get_config()
    cosmology = get_cosmology(**config["cosmology"])

    logger.info("Computing matter power spectrum")
    p_of_k_a_linear = cosmology.get_linear_power()
    p_of_k_a = cosmology.get_nonlin_power()

    input_dir = Path(config["input_dir"])

    # Get survey data
    surveys = config["surveys"]
    survey_data_dict = {}
    for survey in surveys:
        survey_data_dict[survey] = load_survey_data(survey, input_dir)

    cmb_lensing_tracer = None
    if config["tracers"]["cmb_lensing"]["include"]:
        z_source = config["tracers"]["cmb_lensing"]["z_source"]
        cmb_lensing_tracer = create_cmb_lensing_tracer(cosmology, z_source=z_source)

    # Cl computation parameters
    l_min = config["angular_power_spectra"]["l_min"]
    l_max = config["angular_power_spectra"]["l_max"] + 1  # Include l_max in array
    delta_l = config["angular_power_spectra"].get("delta_l", 1)
    l_limber = config["angular_power_spectra"]["l_limber"]
    return_meta = config["angular_power_spectra"]["print_integration_results"]

    ells = np.arange(l_min, l_max, delta_l)
    n_ells = ells.shape[0]
    logger.info("Using %s multipoles from l = %s to l = %s", n_ells, l_min, l_max)

    results = {}
    if cmb_lensing_tracer is not None:
        logger.info("Computing kk angular power spectra")
        cl_kk = compute_angular_power_spectra(
            cosmology,
            cmb_lensing_tracer,
            cmb_lensing_tracer,
            ells,
            p_of_k_a=p_of_k_a,
            p_of_k_a_lin=p_of_k_a_linear,
            l_limber=l_limber,
            return_meta=return_meta,
        )
        results["Cl_kk"] = cl_kk
    include_peculiar_velocity_tracers = config["tracers"]["peculiar_velocity"][
        "include"
    ]
    include_galaxy_clustering_tracers = config["tracers"]["galaxy_clustering"][
        "include"
    ]
    for survey in surveys:
        _, survey_data = load_survey_data(survey, input_dir)
        z = survey_data["z"].to_numpy()
        nz = survey_data["cz_hist"].to_numpy()
        survey_pv_tracer = None
        if include_peculiar_velocity_tracers:
            survey_pv_tracer = create_peculiar_velocity_tracer(cosmology, z, nz)
            logger.info("Computing uu angular power spectra for survey %s", survey)
            cl_uu = compute_angular_power_spectra(
                cosmology,
                survey_pv_tracer,
                survey_pv_tracer,
                ells,
                p_of_k_a=p_of_k_a,
                p_of_k_a_lin=p_of_k_a_linear,
                l_limber=l_limber,
                return_meta=return_meta,
            )
            results[f"Cl_uu_{survey}"] = cl_uu
            logger.info("Computing uk angular power spectra for survey %s", survey)
            if cmb_lensing_tracer is not None:
                cl_uk = compute_angular_power_spectra(
                    cosmology,
                    survey_pv_tracer,
                    cmb_lensing_tracer,
                    ells,
                    p_of_k_a=p_of_k_a,
                    p_of_k_a_lin=p_of_k_a_linear,
                    l_limber=l_limber,
                    return_meta=return_meta,
                )
                results[f"Cl_uk_{survey}"] = cl_uk

        if include_galaxy_clustering_tracers:
            bias = config["tracers"]["galaxy_clustering"]["bias"]
            has_rsd = config["tracers"]["galaxy_clustering"]["has_rsd"]
            survey_gc_tracer = create_galaxy_tracer(
                cosmology, z, nz, bias, has_rsd=has_rsd
            )
            logger.info("Computing gg angular power spectra for survey %s", survey)
            cl_gg = compute_angular_power_spectra(
                cosmology,
                survey_gc_tracer,
                survey_gc_tracer,
                ells,
                p_of_k_a=p_of_k_a,
                p_of_k_a_lin=p_of_k_a_linear,
                l_limber=l_limber,
                return_meta=return_meta,
            )
            results[f"Cl_gg_{survey}"] = cl_gg
            if cmb_lensing_tracer is not None:
                logger.info("Computing gk angular power spectra for survey %s", survey)
                cl_gk = compute_angular_power_spectra(
                    cosmology,
                    survey_gc_tracer,
                    cmb_lensing_tracer,
                    ells,
                    p_of_k_a=p_of_k_a,
                    p_of_k_a_lin=p_of_k_a_linear,
                    l_limber=l_limber,
                    return_meta=return_meta,
                )
                results[f"Cl_gk_{survey}"] = cl_gk
            if survey_pv_tracer is not None:
                logger.info("Computing gu angular power spectra for survey %s", survey)
                cl_gu = compute_angular_power_spectra(
                    cosmology,
                    survey_gc_tracer,
                    survey_pv_tracer,
                    ells,
                    p_of_k_a=p_of_k_a,
                    p_of_k_a_lin=p_of_k_a_linear,
                    l_limber=l_limber,
                    return_meta=return_meta,
                )
                results[f"Cl_gu_{survey}"] = cl_gu

    index = pd.Index(ells, name="ell")
    cl_df = pd.DataFrame(results, index=index)
    output_dir = config["output_dir"]
    output_file = config["angular_power_spectra"]["output_file"]
    output_filepath = Path(output_dir) / output_file
    logger.info("Writing power spectra to %s", output_filepath)
    cl_df.to_csv(output_filepath)


if __name__ == "__main__":
    main()

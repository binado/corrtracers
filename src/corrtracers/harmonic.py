import multiprocessing
from functools import partial
from typing import Dict, Optional, Union

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyccl as ccl

from .tracers import (
    create_cmb_lensing_tracer,
    create_galaxy_tracer,
    create_peculiar_velocity_tracer,
)


def compute_angular_power_spectra(
    cosmo: ccl.Cosmology,
    tracer_1: ccl.Tracer,
    tracer_2: ccl.Tracer,
    ells: npt.NDArray,
    p_of_k_a: ccl.Pk2D,
    p_of_k_a_lin: ccl.Pk2D,
    l_limber: Union[int, str] = "auto",
    num_workers: Optional[int] = None,
    return_meta: bool = False,
    **kwargs,
) -> npt.NDArray:
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()

    if isinstance(num_workers, int) and num_workers > 1:
        ells_per_worker = np.array_split(ells, num_workers)
        with multiprocessing.Pool(processes=num_workers) as p:
            fn = partial(
                ccl.angular_cl,
                cosmo,
                tracer_1,
                tracer_2,
                p_of_k_a=p_of_k_a,
                p_of_k_a_lin=p_of_k_a_lin,
                l_limber=l_limber,
                non_limber_integration_method="FKEM",
                return_meta=return_meta,
                **kwargs,
            )
            c_ells_per_worker = p.map(fn, ells_per_worker)
            if return_meta:
                c_ells_per_worker = [c_ells for c_ells, _ in c_ells_per_worker]
            c_ells = np.concatenate(c_ells_per_worker)
    else:
        c_ells = ccl.angular_cl(
            cosmo,
            tracer_1,
            tracer_2,
            ells,
            p_of_k_a=p_of_k_a,
            p_of_k_a_lin=p_of_k_a_lin,
            l_limber=l_limber,
            non_limber_integration_method="FKEM",
            return_meta=return_meta,
            **kwargs,
        )
        if isinstance(c_ells, tuple):
            c_ells = c_ells[0]

    return np.asarray(c_ells)


def compute_all_cls(
    cosmo: ccl.Cosmology,
    survey_data: pd.DataFrame,
    ell_array: npt.NDArray[np.integer],
    alpha: float = 0.2,
    include_galaxy_clustering: bool = False,
) -> Dict[str, npt.NDArray[np.floating]]:
    """
    Compute all relevant angular power spectra.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        Cosmology object
    survey_data : pd.DataFrame
        Survey data with columns ['z', 'cz_hist'] at minimum
    ell_array : array_like
        Array of multipole values
    alpha : float, optional
        Velocity uncertainty parameter, by default 0.2
    include_galaxy_clustering : bool, optional
        Whether to compute galaxy clustering spectra, by default False

    Returns
    -------
    dict
        Dictionary containing power spectra:
        - 'C_uu': Peculiar velocity auto-power
        - 'C_uk': Peculiar velocity × CMB lensing cross-power
        - 'C_kk': CMB lensing auto-power
        - 'C_gg': Galaxy clustering auto-power (if include_galaxy_clustering=True)
        - 'C_gk': Galaxy clustering × CMB lensing cross-power (if include_galaxy_clustering=True)
    """
    # Create tracers
    velocity_tracer = create_peculiar_velocity_tracer(
        cosmo, survey_data["z"].values, survey_data["cz_hist"].values, alpha=alpha
    )
    cmb_tracer = create_cmb_lensing_tracer(cosmo)

    results = {}

    # Compute peculiar velocity auto-power
    results["C_uu"] = ccl.angular_cl(
        cosmo,
        velocity_tracer,
        velocity_tracer,
        ell_array,
        use_limber=False,
        limber_threshold=100,
    )

    # Compute peculiar velocity × CMB lensing cross-power
    results["C_uk"] = ccl.angular_cl(
        cosmo,
        velocity_tracer,
        cmb_tracer,
        ell_array,
        use_limber=False,
        limber_threshold=100,
    )

    # Compute CMB lensing auto-power
    results["C_kk"] = ccl.angular_cl(
        cosmo, cmb_tracer, cmb_tracer, ell_array, use_limber=True
    )

    # Optional galaxy clustering
    if include_galaxy_clustering:
        galaxy_tracer = create_galaxy_tracer(
            cosmo, survey_data["z"].values, survey_data["cz_hist"].values
        )

        results["C_gg"] = ccl.angular_cl(cosmo, galaxy_tracer, galaxy_tracer, ell_array)

        results["C_gk"] = ccl.angular_cl(cosmo, galaxy_tracer, cmb_tracer, ell_array)

    return results

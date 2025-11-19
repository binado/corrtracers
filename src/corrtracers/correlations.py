"""Angular power spectra computation utilities."""

import numpy as np
import scipy.interpolate
from typing import Dict, List, Tuple, Set, Any

TWO_OVER_PI = 2 / np.pi


def compute_cls_limber(
    source_functions: Dict[str, np.ndarray],
    ells: np.ndarray,
    chi_arr: np.ndarray,
    pk_interp: Any,
    results: Any,
) -> Dict[str, np.ndarray]:
    """
    Compute angular power spectra using the Limber approximation.
    
    The Limber approximation gives:
    C^{ij}_ℓ = ∫ dχ W^i(χ) W^j(χ) P_m(z(χ), k=(ℓ+0.5)/χ)
    
    Parameters
    ----------
    source_functions : dict[str, np.ndarray]
        Dictionary mapping tracer labels to their source functions W(χ).
        Each source function should be sampled at chi_arr.
    ells : np.ndarray
        Array of multipole moments.
    chi_arr : np.ndarray
        Array of comoving distances in Mpc.
    pk_interp : callable
        Matter power spectrum interpolator. Should accept (z, k) and return P_m(z, k).
    results : camb.CAMBdata
        CAMB results object to convert comoving distance to redshift.
        
    Returns
    -------
    dict
        Dictionary mapping tracer pairs (e.g., "uu", "ug") to arrays of C_ℓ values.
    """
    cls_dict: Dict[str, List[float]] = {}
    
    # Get redshift array from chi array using CAMB results
    z_arr = np.array([results.redshift_at_comoving_radial_distance(chi) for chi in chi_arr])
    
    # Get list of tracer labels
    tracer_labels = list(source_functions.keys())
    
    # Loop over ells
    for i_ell, ell in enumerate(ells):
        computed_cls: Set[str] = set()
        
        # Compute k(χ) = (ℓ + 0.5) / χ for this ell
        k_limber = (ell + 0.5) / chi_arr
        
        # Get P_m(z, k) at each chi point
        pk_arr = np.array([pk_interp.P(z, k_limber[i]) for i, z in enumerate(z_arr)])
        
        # Loop over tracer pairs
        for i, tracer_label_i in enumerate(tracer_labels):
            w_i = source_functions[tracer_label_i]
            
            for j, tracer_label_j in enumerate(tracer_labels):
                if j < i:
                    # Avoid repeated combinations
                    continue
                
                w_j = source_functions[tracer_label_j]
                
                # Check if already computed
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue
                
                # Compute C_ℓ using Limber approximation
                integrand = w_i * w_j * pk_arr / chi_arr**2
                cls_ij = np.trapezoid(integrand, x=chi_arr)
                
                cls_dict.setdefault(cl_key, []).append(cls_ij)
                computed_cls.add(cl_key)
    
    return {k: np.asarray(v) for k, v in cls_dict.items()}


def compute_cls(
    tracers: List[Tuple[str, np.ndarray, np.ndarray]],
    ells: np.ndarray,
    k: np.ndarray,
    pk_lin: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute angular power spectra using the exact integration.

    Parameters
    ----------
    tracers : list[tuple[str, np.ndarray, np.ndarray]]
        List of tracers. Each tracer is a tuple of (label, k, kernel).
    ells : np.ndarray
        Array of multipole moments.
    k : np.ndarray
        Array of wavenumbers k.
    pk_lin : np.ndarray
        Linear matter power spectrum P(k) at z=0.

    Returns
    -------
    dict
        Dictionary mapping tracer pairs (e.g., "uu", "ug") to arrays of C_ℓ values.
    """
    cls_dict: Dict[str, List[float]] = {}
    # We have to do some 1D interpolation, so we loop over ells. This is still quite fast
    for i_ell, _ in enumerate(ells):
        computed_cls: Set[str] = set()
        for i, tracer_i in enumerate(tracers):
            tracer_label_i, k_i, kernel_i = tracer_i
            # In FFTLog, each k array is different for a given ell, so we must interpolate separately
            interp_i = scipy.interpolate.CubicSpline(
                k_i[i_ell, ...], kernel_i[i_ell, ...], extrapolate=False
            )
            kernel_i_ell = interp_i(k)
            kernel_i_ell = np.nan_to_num(kernel_i_ell)
            for j, tracer_j in enumerate(tracers):
                if j < i:
                    # Avoid repeated combinations
                    continue

                tracer_label_j, k_j, kernel_j = tracer_j
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue
                interp_j = scipy.interpolate.CubicSpline(
                    k_j[i_ell, ...], kernel_j[i_ell, ...], extrapolate=False
                )
                kernel_j_ell = interp_j(k)
                kernel_j_ell = np.nan_to_num(kernel_j_ell)

                cls_ij = TWO_OVER_PI * np.trapezoid(
                    kernel_i_ell * kernel_j_ell * pk_lin * k**2, x=k, axis=-1
                )

                cls_dict.setdefault(f"{tracer_label_i}{tracer_label_j}", []).append(
                    cls_ij
                )
                computed_cls.add(cl_key)

    return {k: np.asarray(v) for k, v in cls_dict.items()}

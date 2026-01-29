"""Numerical derivatives of angular power spectra for Fisher matrix calculation."""

import logging
from typing import Callable, List, Literal, Tuple

import numpy as np
import numpy.typing as npt

from corrtracers.correlations import compute_angular_cl, compute_angular_cl_limber
from corrtracers.observables import Observable
from corrtracers.params import Parameter
from corrtracers.utils import create_array

logger = logging.getLogger(__name__)


def _get_observable_z_bounds(observable: Observable) -> tuple[float, float]:
    """Return (zmin, zmax) bounds inferred from observable kernels."""
    if not observable.kernels:
        raise ValueError(
            f"Observable {observable.__class__.__name__} has no kernels. "
            "Limber integration requires kernels with defined redshift grids."
        )

    zmins = []
    zmaxs = []
    for kernel in observable.kernels:
        z = np.asarray(kernel.z)
        if z.size == 0:
            continue
        zmins.append(np.nanmin(z))
        zmaxs.append(np.nanmax(z))

    if not zmins or not zmaxs:
        raise ValueError(
            f"Observable {observable.__class__.__name__} has empty kernel z grids."
        )

    return float(np.min(zmins)), float(np.max(zmaxs))


def _get_limber_z_array(
    obs_i: Observable,
    obs_j: Observable,
    npoints: int,
    zmax_bound_strategy: Literal["min", "max"],
) -> npt.NDArray:
    """Build a redshift array for Limber integration based on observable support."""
    zmin_i, zmax_i = _get_observable_z_bounds(obs_i)
    zmin_j, zmax_j = _get_observable_z_bounds(obs_j)

    if zmax_bound_strategy == "min":
        zmin_pair = max(zmin_i, zmin_j)
        zmax_pair = min(zmax_i, zmax_j)
    elif zmax_bound_strategy == "max":
        zmin_pair = min(zmin_i, zmin_j)
        zmax_pair = max(zmax_i, zmax_j)
    else:
        raise ValueError(
            f"zmax_bound_strategy must be 'min' or 'max', got '{zmax_bound_strategy}'."
        )

    if not np.isfinite([zmin_pair, zmax_pair]).all() or zmax_pair <= zmin_pair:
        raise ValueError(
            f"Invalid Limber z bounds: zmin={zmin_pair}, zmax={zmax_pair}."
        )

    # TODO: refine z-grid heuristic for limber integration.
    spacing = "geometric" if zmax_pair > 100.0 else "linear"
    if spacing == "geometric" and zmin_pair <= 0.0:
        zmin_pair = 1e-6

    return create_array(zmin_pair, zmax_pair, npoints, spacing=spacing)


def compute_cl_matrix(
    observables: List[Observable],
    ells: npt.NDArray,
    k: npt.NDArray,
    include_noise: bool = True,
    integration_method: Literal["fftlog", "limber"] = "fftlog",
    zmax_bound_strategy: Literal["min", "max"] = "min",
) -> npt.NDArray:
    """
    Compute the C_ell matrix at each multipole.

    Parameters
    ----------
    observables : List[Observable]
        Ordered list of observables
    ells : npt.NDArray
        Multipole array
    k : npt.NDArray
        Wavenumber array for FFTLog integration
    include_noise : bool
        If True, add noise to diagonal (auto-spectra)
    integration_method : {"fftlog", "limber"}
        Integration method to compute C_ell
    zmax_bound_strategy : {"min", "max"}
        Strategy for Limber z_max bound. "min" uses overlap, "max" uses union.

    Returns
    -------
    npt.NDArray
        Shape (n_ell, n_obs, n_obs) symmetric C_ell matrix
    """
    n_obs = len(observables)
    n_ell = len(ells)
    cl_matrix = np.zeros((n_ell, n_obs, n_obs))

    for i in range(n_obs):
        for j in range(i, n_obs):
            obs_i = observables[i]
            obs_j = observables[j]

            # Compute C_ell
            if integration_method == "limber":
                z_arr = _get_limber_z_array(
                    obs_i,
                    obs_j,
                    npoints=len(k),
                    zmax_bound_strategy=zmax_bound_strategy,
                )
                cl = compute_angular_cl_limber(
                    obs_i, obs_j, obs_i.cosmology, ells, z_arr
                )
            elif integration_method == "fftlog":
                cl = compute_angular_cl(obs_i, obs_j, ells, k)
            else:
                raise ValueError(
                    "integration_method must be 'fftlog' or 'limber', "
                    f"got '{integration_method}'."
                )
            cl_matrix[:, i, j] = cl

            # Add noise for auto-spectra
            if include_noise and i == j:
                noise = obs_i.noise_spectrum(ells)
                cl_matrix[:, i, j] += noise

            # Symmetric
            if i != j:
                cl_matrix[:, j, i] = cl_matrix[:, i, j]

    return cl_matrix


def _compute_step(parameter: Parameter, delta: float, relative: bool) -> float:
    """Compute finite difference step size for a parameter."""
    fiducial_value = parameter.value

    if relative and fiducial_value != 0:
        return fiducial_value * delta

    if relative and fiducial_value == 0:
        logger.warning(
            f"Parameter '{parameter.name}' has fiducial value 0. "
            f"Using absolute step size {delta} instead of relative."
        )
    return delta


def compute_cl_derivatives(
    parameters: List[Parameter],
    cl_evaluator: Callable[[str, float], npt.NDArray],
    delta: float = 1e-3,
    relative: bool = True,
) -> Tuple[List[str], npt.NDArray]:
    """
    Compute derivatives of C_ell matrix w.r.t. all parameters.

    Uses central finite differences:

    .. math::

        \\partial_i C_\\ell \\approx \\frac{C(\\theta_i + \\delta) - C(\\theta_i - \\delta)}{2\\delta}

    Parameters
    ----------
    parameters : List[Parameter]
        List of parameters to differentiate
    cl_evaluator : Callable[[str, float], npt.NDArray]
        Function that evaluates C_ell matrix for a given parameter value.
        Signature: evaluator(param_name, param_value) -> cl_matrix
        Should return shape (n_ell, n_obs, n_obs).
    delta : float
        Step size for finite differences
    relative : bool
        If True, delta is fractional; if False, absolute

    Returns
    -------
    Tuple[List[str], npt.NDArray]
        - List of parameter names in order
        - Derivative array with shape (n_params, n_ell, n_obs, n_obs)
    """
    if not parameters:
        raise ValueError("At least one parameter required for derivative computation")

    names = [p.name for p in parameters]
    derivatives_list = []

    for param in parameters:
        step = _compute_step(param, delta, relative)
        fiducial = param.value

        # Central difference: (C(θ+δ) - C(θ-δ)) / 2δ
        cl_plus = cl_evaluator(param.name, fiducial + step)
        cl_minus = cl_evaluator(param.name, fiducial - step)
        dcl = (cl_plus - cl_minus) / (2 * step)

        derivatives_list.append(dcl)

    # Stack: (n_params, n_ell, n_obs, n_obs)
    derivatives = np.stack(derivatives_list, axis=0)

    return names, derivatives

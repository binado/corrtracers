"""Numerical derivatives of angular power spectra for Fisher matrix calculation."""

import logging
from typing import List, Mapping, Protocol, Tuple

import numpy as np
import numpy.typing as npt

from corrtracers.correlations import compute_angular_cl
from corrtracers.observables import Observable
from corrtracers.params import Parameter

logger = logging.getLogger(__name__)


class CLEvaluator(Protocol):
    def __call__(self, params: Mapping[str, float]) -> npt.NDArray: ...


def compute_cl_matrix(
    observables: List[Observable],
    ells: npt.NDArray,
    k: npt.NDArray,
    include_noise: bool = True,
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
            cl = compute_angular_cl(obs_i, obs_j, ells, k)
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
    cl_evaluator: CLEvaluator,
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
    cl_evaluator : CLEvaluator
        Function that evaluates C_ell matrix for a given set of parameters.
        Signature: evaluator(params: Mapping[str, float]) -> cl_matrix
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
    base_params = {p.name: p.value for p in parameters}

    for param in parameters:
        step = _compute_step(param, delta, relative)
        fiducial = param.value

        # Central difference: (C(θ+δ) - C(θ-δ)) / 2δ
        params_plus = dict(base_params)
        params_plus[param.name] = fiducial + step
        params_minus = dict(base_params)
        params_minus[param.name] = fiducial - step
        cl_plus = cl_evaluator(params_plus)
        cl_minus = cl_evaluator(params_minus)
        dcl = (cl_plus - cl_minus) / (2 * step)

        derivatives_list.append(dcl)

    # Stack: (n_params, n_ell, n_obs, n_obs)
    derivatives = np.stack(derivatives_list, axis=0)

    return names, derivatives

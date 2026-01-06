"""Numerical derivatives of angular power spectra for Fisher matrix calculation."""

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List

import numpy as np
import numpy.typing as npt

from corrtracers.correlations import compute_angular_cl
from corrtracers.observables import Observable
from corrtracers.params import Parameter

logger = logging.getLogger(__name__)


@dataclass
class ObservablePairIndex:
    """
    Maps observable pairs to C_ell matrix indices.

    For n observables, the C_ell matrix is (n, n) symmetric.
    This class provides the mapping between observable pairs and matrix indices.

    Parameters
    ----------
    observables : list[Observable]
        Ordered list of observables to include in the C_ell matrix.
    """

    observables: list[Observable] = field(default_factory=list)
    _pair_to_idx: dict[tuple[int, int], tuple[int, int]] = field(
        init=False, repr=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        n = len(self.observables)
        for i in range(n):
            for j in range(i, n):
                # Store (i, j) as matrix coordinates
                self._pair_to_idx[(i, j)] = (i, j)
                if i != j:
                    self._pair_to_idx[(j, i)] = (i, j)

    @property
    def n_observables(self) -> int:
        """Number of observables."""
        return len(self.observables)

    def get_matrix_indices(
        self, obs_i: Observable, obs_j: Observable
    ) -> tuple[int, int]:
        """
        Get matrix indices (row, col) for an observable pair.

        Parameters
        ----------
        obs_i : Observable
            First observable
        obs_j : Observable
            Second observable

        Returns
        -------
        tuple[int, int]
            Matrix indices (i, j)
        """
        i = self.observables.index(obs_i)
        j = self.observables.index(obs_j)
        return self._pair_to_idx[(i, j)]


def compute_cl_matrix(
    pair_index: ObservablePairIndex,
    ells: npt.NDArray,
    k: npt.NDArray,
    include_noise: bool = True,
) -> npt.NDArray:
    """
    Compute the C_ell matrix at each multipole.

    Parameters
    ----------
    pair_index : ObservablePairIndex
        Observable pair indexing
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
    n_obs = pair_index.n_observables
    n_ell = len(ells)
    cl_matrix = np.zeros((n_ell, n_obs, n_obs))

    observables = pair_index.observables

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


def compute_dcl_dtheta(
    parameter: Parameter,
    pair_index: ObservablePairIndex,
    observable_updater: Callable[[str, float], None],
    ells: npt.NDArray,
    k: npt.NDArray,
    delta: float = 1e-3,
    relative: bool = True,
    include_noise: bool = True,
) -> npt.NDArray:
    """
    Compute partial derivative of C_ell matrix w.r.t. parameter.

    Uses central finite differences:

    .. math::

        \\partial_i C_\\ell \\approx \\frac{C(\\theta_i + \\delta) - C(\\theta_i - \\delta)}{2\\delta}

    Parameters
    ----------
    parameter : Parameter
        The parameter to differentiate with respect to
    pair_index : ObservablePairIndex
        Observable pair indexing
    observable_updater : Callable[[str, float], None]
        Function that updates observables when parameter value changes.
        Signature: updater(param_name, new_value) -> None
    ells : npt.NDArray
        Multipole array
    k : npt.NDArray
        Wavenumber array
    delta : float
        Step size for finite differences
    relative : bool
        If True, delta is fractional; if False, absolute
    include_noise : bool
        If True, include noise in C_ell matrix

    Returns
    -------
    npt.NDArray
        Shape (n_ell, n_obs, n_obs) derivative matrix
    """
    fiducial_value = parameter.value

    # Compute step
    # If relative and fiducial is zero, fall back to absolute step to avoid division by zero
    if relative and fiducial_value != 0:
        step = fiducial_value * delta
    else:
        step = delta
        if relative and fiducial_value == 0:
            logger.warning(
                f"Parameter '{parameter.name}' has fiducial value 0. "
                f"Using absolute step size {delta} instead of relative."
            )

    try:
        # Forward step: theta + delta
        observable_updater(parameter.name, fiducial_value + step)
        cl_plus = compute_cl_matrix(pair_index, ells, k, include_noise=include_noise)

        # Backward step: theta - delta
        observable_updater(parameter.name, fiducial_value - step)
        cl_minus = compute_cl_matrix(pair_index, ells, k, include_noise=include_noise)
    finally:
        # Always restore fiducial, even if an exception occurred
        observable_updater(parameter.name, fiducial_value)

    # Central difference
    dcl_dtheta = (cl_plus - cl_minus) / (2 * step)

    return dcl_dtheta


def compute_all_derivatives(
    parameters: List[Parameter],
    pair_index: ObservablePairIndex,
    observable_updater: Callable[[str, float], None],
    ells: npt.NDArray,
    k: npt.NDArray,
    delta: float = 1e-3,
    relative: bool = True,
    include_noise: bool = True,
) -> Dict[str, npt.NDArray]:
    """
    Compute derivatives for all parameters.

    Parameters
    ----------
    parameters : List[Parameter]
        List of parameters to differentiate
    pair_index : ObservablePairIndex
        Observable pair indexing
    observable_updater : Callable[[str, float], None]
        Function that updates observables when parameter value changes
    ells : npt.NDArray
        Multipole array
    k : npt.NDArray
        Wavenumber array
    delta : float
        Step size for finite differences
    relative : bool
        If True, delta is fractional
    include_noise : bool
        If True, include noise in C_ell matrix

    Returns
    -------
    Dict[str, npt.NDArray]
        Dictionary mapping parameter names to derivative matrices
    """
    derivatives: Dict[str, npt.NDArray] = {}

    for param in parameters:
        derivatives[param.name] = compute_dcl_dtheta(
            parameter=param,
            pair_index=pair_index,
            observable_updater=observable_updater,
            ells=ells,
            k=k,
            delta=delta,
            relative=relative,
            include_noise=include_noise,
        )

    return derivatives

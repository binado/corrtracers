"""Fisher Matrix computation for angular power spectra."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import h5py
import numpy as np
import numpy.typing as npt

from corrtracers.core import fisher_matrix as _fisher_matrix_core
from corrtracers.params import Parameter, ParameterList

if TYPE_CHECKING:
    from corrtracers.observables import Observable


def _ell_limits_from_observables(
    ells: npt.NDArray,
    n_obs: int,
    observables: Sequence["Observable"] | None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build per-observable ell limits with defaults from the global ell range."""
    global_ell_min = float(ells[0])
    global_ell_max = float(ells[-1])
    ell_min_per_obs = np.full(n_obs, global_ell_min, dtype=np.float64)
    ell_max_per_obs = np.full(n_obs, global_ell_max, dtype=np.float64)

    if observables is None:
        return ell_min_per_obs, ell_max_per_obs

    if len(observables) != n_obs:
        raise ValueError(
            "observables must have length matching cl_matrix shape[-1]. "
            f"Expected {n_obs}, got {len(observables)}."
        )

    for iobs, obs in enumerate(observables):
        obs_ell_min = global_ell_min if obs.ell_min is None else float(obs.ell_min)
        obs_ell_max = global_ell_max if obs.ell_max is None else float(obs.ell_max)
        if obs_ell_min > obs_ell_max:
            raise ValueError(
                f"Observable index {iobs} has ell_min={obs_ell_min} greater than "
                f"ell_max={obs_ell_max}."
            )
        ell_min_per_obs[iobs] = obs_ell_min
        ell_max_per_obs[iobs] = obs_ell_max

    return ell_min_per_obs, ell_max_per_obs


@dataclass
class FisherResult:
    """
    Container for Fisher Matrix computation results.

    Attributes
    ----------
    matrix : npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    parameters : Sequence[Parameter]
        Parameters in derivative/Fisher-matrix order
    ells : npt.NDArray
        Multipole array used in calculation
    f_sky : float
        Sky fraction used in calculation
    """

    matrix: npt.NDArray
    parameters: Sequence[Parameter]
    ells: npt.NDArray
    f_sky: float

    def __post_init__(self) -> None:
        self.parameters = tuple(self.parameters)
        if self.matrix.shape != (self.n_params, self.n_params):
            raise ValueError(
                "matrix must have shape (n_params, n_params); got "
                f"{self.matrix.shape} for n_params={self.n_params}."
            )

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        return len(self.parameters)

    def covariance(self) -> npt.NDArray:
        """
        Compute parameter covariance matrix.

        Returns
        -------
        npt.NDArray
            Inverse of Fisher matrix (covariance matrix)
        """
        return np.linalg.inv(self.matrix)

    def marginalized_errors(self) -> dict[str, float]:
        """
        Compute 1-sigma marginalized errors.

        Marginalized errors are the square root of the diagonal of the
        inverse Fisher matrix (covariance matrix).

        Returns
        -------
        dict[str, float]
            Parameter name to marginalized 1-sigma error
        """
        cov = self.covariance()
        return {
            parameter.name: float(np.sqrt(cov[i, i]))
            for i, parameter in enumerate(self.parameters)
        }

    def conditional_errors(self) -> dict[str, float]:
        """
        Compute 1-sigma conditional (fixed) errors.

        Conditional errors assume all other parameters are fixed,
        computed as 1/sqrt(F_ii).

        Returns
        -------
        dict[str, float]
            Parameter name to conditional 1-sigma error
        """
        return {
            parameter.name: float(1.0 / np.sqrt(self.matrix[i, i]))
            for i, parameter in enumerate(self.parameters)
        }

    @staticmethod
    def _parameter_to_dict(parameter: Parameter) -> dict[str, object]:
        return {
            "name": parameter.name,
            "value": parameter.value,
            "parameter_type": parameter.parameter_type,
            "latex_label": parameter.latex_label,
            "bounds": parameter.bounds,
            "is_active": parameter.is_active,
            "finite_differencing_step": parameter.finite_differencing_step,
            "finite_differencing_is_relative": parameter.finite_differencing_is_relative,
        }

    def to_file(self, path: Path) -> None:
        """
        Save Fisher result to HDF5.

        Parameters
        ----------
        path : Path
            Output file path (typically .h5)
        """
        parameters_json = json.dumps(
            [self._parameter_to_dict(parameter) for parameter in self.parameters]
        )
        with h5py.File(path, "w") as f:
            f.create_dataset("matrix", data=self.matrix)
            f.create_dataset("ells", data=self.ells)
            f.attrs["f_sky"] = self.f_sky
            f.attrs["parameters_json"] = parameters_json

    def _marginalize_over_indices(
        self, marginalized_indices: Sequence[int]
    ) -> tuple[npt.NDArray[np.float64], tuple[int, ...]]:
        marginalized = tuple(sorted(set(marginalized_indices)))
        if not marginalized:
            return np.array(self.matrix, copy=True), tuple(range(self.n_params))

        keep = tuple(i for i in range(self.n_params) if i not in marginalized)
        if not keep:
            raise ValueError("Cannot marginalize over all parameters.")

        fisher_kk = self.matrix[np.ix_(keep, keep)]
        fisher_km = self.matrix[np.ix_(keep, marginalized)]
        fisher_mk = self.matrix[np.ix_(marginalized, keep)]
        fisher_mm = self.matrix[np.ix_(marginalized, marginalized)]
        reduced = fisher_kk - fisher_km @ np.linalg.inv(fisher_mm) @ fisher_mk
        return reduced, keep

    def marginalize_bias_parameters(self) -> "FisherResult":
        """
        Marginalize over parameters with ``parameter_type='bias'``.

        Returns
        -------
        FisherResult
            Fisher result for non-bias parameters only.
        """
        bias_indices = [
            i
            for i, parameter in enumerate(self.parameters)
            if parameter.is_bias_parameter
        ]
        if not bias_indices:
            return FisherResult(
                matrix=np.array(self.matrix, copy=True),
                parameters=self.parameters,
                ells=np.array(self.ells, copy=True),
                f_sky=self.f_sky,
            )

        reduced_matrix, keep_indices = self._marginalize_over_indices(bias_indices)
        return FisherResult(
            matrix=reduced_matrix,
            parameters=tuple(self.parameters[i] for i in keep_indices),
            ells=np.array(self.ells, copy=True),
            f_sky=self.f_sky,
        )

    @classmethod
    def from_derivatives(
        cls,
        cl_derivatives: npt.NDArray,
        cl_matrix: npt.NDArray,
        parameters: Sequence[Parameter],
        ells: npt.NDArray,
        observables: Sequence["Observable"] | None = None,
        f_sky: float = 1.0,
    ) -> "FisherResult":
        """
        Compute Fisher result from C_ell derivatives.

        Parameters
        ----------
        cl_derivatives : npt.NDArray
            Derivative array with shape (n_params, n_ell, n_obs, n_obs)
        cl_matrix : npt.NDArray
            C_ell matrix with shape (n_ell, n_obs, n_obs)
        parameters : Sequence[Parameter]
            Parameters in order, matching ``cl_derivatives``
        ells : npt.NDArray
            Multipole array
        observables : Sequence[Observable] | None, optional
            Observables in the same order as ``cl_matrix``. If provided,
            per-observable ``ell_min``/``ell_max`` values are used to gate
            multipole ranges in the Fisher sum. If None, all observables use
            the global range from ``ells``.
        f_sky : float
            Sky fraction

        Returns
        -------
        FisherResult
            Complete Fisher result
        """
        n_params_expected = len(parameters)
        n_params_provided = cl_derivatives.shape[0]
        if n_params_provided != n_params_expected:
            raise ValueError(
                f"Shape mismatch: cl_derivatives has {n_params_provided} parameters "
                f"in first dimension, but {n_params_expected} parameters were provided."
            )

        matrix = fisher_matrix(
            cl_matrix=cl_matrix,
            cl_derivatives=cl_derivatives,
            ells=ells,
            observables=observables,
            f_sky=f_sky,
        )
        return cls(
            matrix=matrix,
            parameters=parameters,
            ells=ells,
            f_sky=f_sky,
        )


def fisher_matrix(
    cl_matrix: npt.NDArray,
    cl_derivatives: npt.NDArray,
    ells: npt.NDArray,
    observables: Sequence["Observable"] | None = None,
    f_sky: float = 1.0,
) -> npt.NDArray:
    """
    Compute Fisher Matrix from C_ell derivatives.

    Wrapper around low-level implementation for easier import.

    Parameters
    ----------
    cl_matrix : npt.NDArray
        C_ell matrix with shape (n_ell, n_obs, n_obs)
    cl_derivatives : npt.NDArray
        Derivative array with shape (n_params, n_ell, n_obs, n_obs)
    ells : npt.NDArray
        Multipole array
    observables : Sequence[Observable] | None, optional
        Observables in the same order as ``cl_matrix``. If provided, their
        ``ell_min``/``ell_max`` values define per-observable multipole masks.
        If None, all observables use the full ``ells`` range.
    f_sky : float
        Sky fraction of the overlap between all observables

    Returns
    -------
    npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    """
    n_params = cl_derivatives.shape[0]
    n_obs = cl_matrix.shape[-1]
    ell_min_per_obs, ell_max_per_obs = _ell_limits_from_observables(
        ells=ells, n_obs=n_obs, observables=observables
    )
    out = np.empty((n_params, n_params), dtype=np.float64)
    _fisher_matrix_core(
        cl_matrix, cl_derivatives, ells, ell_min_per_obs, ell_max_per_obs, f_sky, out
    )
    return out


def compute_fisher_matrix(
    cl_derivatives: npt.NDArray,
    cl_matrix: npt.NDArray,
    ells: npt.NDArray,
    f_sky: float = 1.0,
) -> npt.NDArray:
    """
    Compute Fisher Matrix from C_ell derivatives.

    Fully vectorized computation using batched Cholesky decomposition
    and einsum contraction.

    The Fisher matrix is computed as:

    .. math::

        F_{ij} = f_{\\textrm{sky}} \\sum_\\ell \\frac{2\\ell + 1}{2}
        \\textrm{Tr}\\left[C^{-1}_\\ell \\partial_i C_\\ell
        C^{-1}_\\ell \\partial_j C_\\ell\\right]

    Parameters
    ----------
    cl_derivatives : npt.NDArray
        Derivative array with shape (n_params, n_ell, n_obs, n_obs)
    cl_matrix : npt.NDArray
        C_ell matrix with shape (n_ell, n_obs, n_obs).
        Should include noise on the diagonal.
    ells : npt.NDArray
        Multipole array
    f_sky : float
        Sky fraction (default 1.0 for full sky)

    Returns
    -------
    npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    """
    n_ell, n_obs, _ = cl_matrix.shape

    # cl_derivatives already stacked: (n_params, n_ell, n_obs, n_obs)
    dC = cl_derivatives

    # Batched Cholesky decomposition
    L = np.linalg.cholesky(cl_matrix)  # (n_ell, n_obs, n_obs)

    # Batched inverse: C^{-1} = (L L^T)^{-1} via two triangular solves
    identity = np.broadcast_to(np.eye(n_obs), (n_ell, n_obs, n_obs))
    tmp = np.linalg.solve(L, identity)
    C_inv = np.linalg.solve(L.swapaxes(-1, -2), tmp)

    # C_inv @ dC for all params: (n_params, n_ell, n_obs, n_obs)
    A = np.einsum("lij,pljk->plik", C_inv, dC)

    # Prefactor: (n_ell,)
    prefactor = f_sky * (2 * ells + 1) / 2

    # Full contraction: F_ij = sum_l prefactor[l] * Tr[A_i[l] @ A_j[l]]
    fisher = np.einsum("l,plik,qlki->pq", prefactor, A, A)

    return fisher


def compute_fisher_analysis(
    cl_derivatives: npt.NDArray,
    cl_matrix: npt.NDArray,
    ells: npt.NDArray,
    parameters: ParameterList,
    observables: Sequence["Observable"] | None = None,
    f_sky: float = 1.0,
) -> FisherResult:
    """
    Compute complete Fisher analysis from ParameterList.

    Convenience function that computes the Fisher matrix and packages
    results into a FisherResult object.

    Parameters
    ----------
    cl_derivatives : npt.NDArray
        Derivative array with shape (n_params, n_ell, n_obs, n_obs)
    cl_matrix : npt.NDArray
        C_ell matrix with shape (n_ell, n_obs, n_obs)
    ells : npt.NDArray
        Multipole array
    parameters : ParameterList
        Parameter list with cosmology and tracer parameters
    observables : Sequence[Observable] | None, optional
        Observables in the same order as ``cl_matrix``. If provided, their
        ``ell_min``/``ell_max`` values define per-observable multipole masks.
        If None, all observables use the full ``ells`` range.
    f_sky : float
        Sky fraction

    Returns
    -------
    FisherResult
        Complete Fisher analysis result

    Raises
    ------
    ValueError
        If the first dimension of cl_derivatives does not match the number
        of active parameters
    """
    active_params = parameters.active_params()
    names = [p.name for p in active_params]

    # Validate that cl_derivatives shape matches active parameters
    n_params_expected = len(active_params)
    n_params_provided = cl_derivatives.shape[0]

    if n_params_provided != n_params_expected:
        raise ValueError(
            f"Shape mismatch: cl_derivatives has {n_params_provided} parameters "
            f"in first dimension, but {n_params_expected} active parameters "
            f"provided in ParameterList. Active parameters: {names}"
        )

    return FisherResult.from_derivatives(
        cl_derivatives=cl_derivatives,
        cl_matrix=cl_matrix,
        parameters=active_params,
        ells=ells,
        observables=observables,
        f_sky=f_sky,
    )

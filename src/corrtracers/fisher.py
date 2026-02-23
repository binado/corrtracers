"""Fisher Matrix computation for angular power spectra."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import numpy.typing as npt

from corrtracers.core import fisher_matrix as _fisher_matrix_core
from corrtracers.params import ParameterList


@dataclass
class FisherResult:
    """
    Container for Fisher Matrix computation results.

    Attributes
    ----------
    matrix : npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    parameter_names : List[str]
        Names of parameters in order
    parameter_values : List[float]
        Fiducial values of parameters in order
    ells : npt.NDArray
        Multipole array used in calculation
    f_sky : float
        Sky fraction used in calculation
    """

    matrix: npt.NDArray
    parameter_names: List[str]
    parameter_values: List[float]
    ells: npt.NDArray
    f_sky: float

    @property
    def n_params(self) -> int:
        """Number of parameters."""
        return len(self.parameter_names)

    def covariance(self) -> npt.NDArray:
        """
        Compute parameter covariance matrix.

        Returns
        -------
        npt.NDArray
            Inverse of Fisher matrix (covariance matrix)
        """
        return np.linalg.inv(self.matrix)

    def marginalized_errors(self) -> Dict[str, float]:
        """
        Compute 1-sigma marginalized errors.

        Marginalized errors are the square root of the diagonal of the
        inverse Fisher matrix (covariance matrix).

        Returns
        -------
        Dict[str, float]
            Parameter name to marginalized 1-sigma error
        """
        cov = self.covariance()
        return {
            name: float(np.sqrt(cov[i, i]))
            for i, name in enumerate(self.parameter_names)
        }

    def conditional_errors(self) -> Dict[str, float]:
        """
        Compute 1-sigma conditional (fixed) errors.

        Conditional errors assume all other parameters are fixed,
        computed as 1/sqrt(F_ii).

        Returns
        -------
        Dict[str, float]
            Parameter name to conditional 1-sigma error
        """
        return {
            name: float(1.0 / np.sqrt(self.matrix[i, i]))
            for i, name in enumerate(self.parameter_names)
        }

    def to_file(self, path: Path) -> None:
        """
        Save Fisher result to .npz file.

        Parameters
        ----------
        path : Path
            Output file path (should end in .npz)
        """
        np.savez(
            path,
            matrix=self.matrix,
            ells=self.ells,
            f_sky=self.f_sky,
            parameter_names=self.parameter_names,
            parameter_values=self.parameter_values,
        )

    @classmethod
    def from_file(cls, path: Path) -> "FisherResult":
        """
        Load Fisher result from .npz file.

        Parameters
        ----------
        path : Path
            Input file path

        Returns
        -------
        FisherResult
            Loaded Fisher result
        """
        data = np.load(path)
        return cls(
            matrix=data["matrix"],
            parameter_names=list(data["parameter_names"]),
            parameter_values=list(data["parameter_values"]),
            ells=data["ells"],
            f_sky=float(data["f_sky"]),
        )

    @classmethod
    def from_derivatives(
        cls,
        cl_derivatives: npt.NDArray,
        cl_matrix: npt.NDArray,
        parameter_names: List[str],
        parameter_values: List[float],
        ells: npt.NDArray,
        ell_min_per_obs: npt.NDArray | None = None,
        ell_max_per_obs: npt.NDArray | None = None,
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
        parameter_names : List[str]
            Parameter names in order
        parameter_values : List[float]
            Fiducial parameter values in order
        ells : npt.NDArray
            Multipole array
        ell_min_per_obs : npt.NDArray, optional
            Minimum multipole for each observable. If None, all observables use
            the global minimum from ``ells``.
        ell_max_per_obs : npt.NDArray, optional
            Maximum multipole for each observable. If None, all observables use
            the global maximum from ``ells``.
        f_sky : float
            Sky fraction

        Returns
        -------
        FisherResult
            Complete Fisher result
        """
        n_obs = cl_matrix.shape[-1]
        if (ell_min_per_obs is None) != (ell_max_per_obs is None):
            raise ValueError(
                "ell_min_per_obs and ell_max_per_obs must be provided together."
            )

        if ell_min_per_obs is None:
            ell_min_per_obs = np.full(n_obs, ells[0], dtype=np.float64)
            ell_max_per_obs = np.full(n_obs, ells[-1], dtype=np.float64)
        else:
            ell_min_per_obs = np.asarray(ell_min_per_obs, dtype=np.float64)
            ell_max_per_obs = np.asarray(ell_max_per_obs, dtype=np.float64)

            if ell_min_per_obs.shape != (n_obs,) or ell_max_per_obs.shape != (n_obs,):
                raise ValueError(
                    "ell_min_per_obs and ell_max_per_obs must both have shape "
                    f"({n_obs},), got {ell_min_per_obs.shape} and "
                    f"{ell_max_per_obs.shape}."
                )

        matrix = fisher_matrix(
            cl_matrix=cl_matrix,
            cl_derivatives=cl_derivatives,
            ells=ells,
            ell_min_per_obs=ell_min_per_obs,
            ell_max_per_obs=ell_max_per_obs,
            f_sky=f_sky,
        )
        return cls(
            matrix=matrix,
            parameter_names=parameter_names,
            parameter_values=parameter_values,
            ells=ells,
            f_sky=f_sky,
        )


def fisher_matrix(
    cl_matrix: npt.NDArray,
    cl_derivatives: npt.NDArray,
    ells: npt.NDArray,
    ell_min_per_obs: npt.NDArray,
    ell_max_per_obs: npt.NDArray,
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
    f_sky : float
        Sky fraction of the overlap between all observables

    Returns
    -------
    npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    """
    n_params = cl_derivatives.shape[0]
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
    ell_min_per_obs: npt.NDArray | None = None,
    ell_max_per_obs: npt.NDArray | None = None,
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
    ell_min_per_obs : npt.NDArray, optional
        Minimum multipole for each observable. If None, all observables use
        the global minimum from ``ells``.
    ell_max_per_obs : npt.NDArray, optional
        Maximum multipole for each observable. If None, all observables use
        the global maximum from ``ells``.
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
    values = [p.value for p in active_params]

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
        parameter_names=names,
        parameter_values=values,
        ells=ells,
        ell_min_per_obs=ell_min_per_obs,
        ell_max_per_obs=ell_max_per_obs,
        f_sky=f_sky,
    )

"""Fisher Matrix computation for angular power spectra."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import numpy.typing as npt

from corrtracers.params import ParameterList


@dataclass
class FisherResult:
    """
    Container for Fisher Matrix computation results.

    Attributes
    ----------
    matrix : npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    parameters : ParameterList
        Parameter list containing names, values, and metadata
    ells : npt.NDArray
        Multipole array used in calculation
    f_sky : float
        Sky fraction used in calculation
    """

    matrix: npt.NDArray
    parameters: ParameterList
    ells: npt.NDArray
    f_sky: float

    @property
    def n_params(self) -> int:
        """Number of active parameters."""
        return len(self.parameters.active_params())

    @property
    def parameter_names(self) -> List[str]:
        """Names of active parameters."""
        return [p.name for p in self.parameters.active_params()]

    @property
    def parameter_values(self) -> List[float]:
        """Fiducial values of active parameters."""
        return [p.value for p in self.parameters.active_params()]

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
            p.name: float(np.sqrt(cov[i, i]))
            for i, p in enumerate(self.parameters.active_params())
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
            p.name: float(1.0 / np.sqrt(self.matrix[i, i]))
            for i, p in enumerate(self.parameters.active_params())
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
    def from_file(cls, path: Path, parameters: ParameterList) -> "FisherResult":
        """
        Load Fisher result from .npz file.

        Parameters
        ----------
        path : Path
            Input file path
        parameters : ParameterList
            Parameter list (must match saved parameters)

        Returns
        -------
        FisherResult
            Loaded Fisher result
        """
        data = np.load(path)
        return cls(
            matrix=data["matrix"],
            parameters=parameters,
            ells=data["ells"],
            f_sky=float(data["f_sky"]),
        )


def compute_fisher_matrix(
    cl_derivatives: Dict[str, npt.NDArray],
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
    cl_derivatives : Dict[str, npt.NDArray]
        Dictionary mapping parameter names to derivative matrices.
        Each derivative has shape (n_ell, n_obs, n_obs).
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
    param_names = list(cl_derivatives.keys())

    # Stack derivatives: (n_params, n_ell, n_obs, n_obs)
    dC = np.stack([cl_derivatives[name] for name in param_names], axis=0)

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
    cl_derivatives: Dict[str, npt.NDArray],
    cl_matrix: npt.NDArray,
    ells: npt.NDArray,
    parameters: ParameterList,
    f_sky: float = 1.0,
) -> FisherResult:
    """
    Compute complete Fisher analysis.

    Convenience function that computes the Fisher matrix and packages
    results into a FisherResult object.

    Parameters
    ----------
    cl_derivatives : Dict[str, npt.NDArray]
        Dictionary mapping parameter names to derivative matrices
    cl_matrix : npt.NDArray
        C_ell matrix with shape (n_ell, n_obs, n_obs)
    ells : npt.NDArray
        Multipole array
    parameters : ParameterList
        Parameter list with cosmology and tracer parameters
    f_sky : float
        Sky fraction

    Returns
    -------
    FisherResult
        Complete Fisher analysis result

    Raises
    ------
    ValueError
        If cl_derivatives keys do not match active parameter names
    """
    # Get active parameter names in canonical order
    active_params = parameters.active_params()
    active_names = {p.name for p in active_params}
    derivative_names = set(cl_derivatives.keys())

    # Validate that derivative keys match active parameters exactly
    if derivative_names != active_names:
        missing = active_names - derivative_names
        extra = derivative_names - active_names
        msg_parts = []
        if missing:
            msg_parts.append(f"missing parameters: {sorted(missing)}")
        if extra:
            msg_parts.append(f"extra parameters: {sorted(extra)}")
        raise ValueError(
            f"cl_derivatives keys do not match active parameters. "
            f"{'; '.join(msg_parts)}"
        )

    # Reorder cl_derivatives to match parameters.active_params() ordering
    ordered_derivatives = {p.name: cl_derivatives[p.name] for p in active_params}

    fisher_matrix = compute_fisher_matrix(ordered_derivatives, cl_matrix, ells, f_sky)

    return FisherResult(
        matrix=fisher_matrix,
        parameters=parameters,
        ells=ells,
        f_sky=f_sky,
    )

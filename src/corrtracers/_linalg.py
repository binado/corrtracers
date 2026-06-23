"""Private linear-algebra helpers for Fisher matrix conditioning and C_ell inversion."""

import warnings
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt
from numba import njit, prange

MatrixInversionMethod = Literal["cholesky", "inv", "pinv"]


@dataclass(frozen=True)
class MatrixInverseResult:
    """Matrix inverse with diagnostic metadata."""

    inverse: npt.NDArray[np.float64]
    condition_number: float
    residual: float


def _symmetrize_matrix(matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the symmetric part of a square matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (matrix + matrix.T)


def _diagonal_equilibrate(
    matrix: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Diagonally equilibrate a square matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    diag_abs = np.abs(np.diag(matrix))
    diag_scale_floor = np.finfo(np.float64).eps * max(
        float(np.max(diag_abs, initial=0.0)),
        1.0,
    )
    scales = np.sqrt(np.maximum(diag_abs, diag_scale_floor))
    inv_scales = 1.0 / scales
    scaled = matrix * inv_scales[:, None] * inv_scales[None, :]
    return matrix, scaled, scales


def _diagonal_equilibrate_symmetric(
    matrix: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Symmetrize and diagonally equilibrate a Fisher-like matrix."""
    symmetric, scaled, scales = _diagonal_equilibrate(_symmetrize_matrix(matrix))
    return symmetric, _symmetrize_matrix(scaled), scales


def _map_scaled_covariance_to_original(
    covariance_scaled: npt.NDArray[np.floating],
    scales: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Map covariance from diagonally scaled space back to original coordinates."""
    inv_scales = 1.0 / np.asarray(scales, dtype=np.float64)
    covariance = np.asarray(covariance_scaled, dtype=np.float64)
    return covariance * inv_scales[:, None] * inv_scales[None, :]


def invert_matrix(
    matrix: npt.NDArray[np.floating],
    *,
    method: MatrixInversionMethod = "inv",
    symmetrize: bool = True,
    normalize: bool = True,
    rcond: float | None = None,
) -> MatrixInverseResult:
    """Invert a matrix and return diagnostic metadata."""
    original = np.asarray(matrix, dtype=np.float64)
    if original.ndim != 2 or original.shape[0] != original.shape[1]:
        raise ValueError(f"matrix must be square; got shape {original.shape}.")

    if rcond is None:
        rcond = np.finfo(np.float64).eps * max(original.shape)

    processed = _symmetrize_matrix(original) if symmetrize else np.array(original)
    if normalize:
        _, matrix_to_invert, scales = _diagonal_equilibrate(processed)
        if symmetrize:
            matrix_to_invert = _symmetrize_matrix(matrix_to_invert)
    else:
        matrix_to_invert = processed
        scales = None

    identity = np.eye(original.shape[0], dtype=np.float64)
    condition_number = float(np.linalg.cond(matrix_to_invert))

    if method == "cholesky":
        cho = np.linalg.cholesky(matrix_to_invert)
        cho_inv = np.linalg.solve(cho, identity)
        inverse_processed = cho_inv.T @ cho_inv
    elif method == "inv":
        inverse_processed = np.linalg.solve(matrix_to_invert, identity)
    elif method == "pinv":
        inverse_processed = np.linalg.pinv(
            matrix_to_invert,
            rcond=rcond,
            hermitian=symmetrize,
        )
    else:
        raise ValueError(
            f"Unknown matrix inversion method '{method}'. "
            "Expected one of: 'cholesky', 'inv', 'pinv'."
        )

    if scales is None:
        inverse = np.asarray(inverse_processed, dtype=np.float64)
    else:
        inverse = _map_scaled_covariance_to_original(inverse_processed, scales)
    if symmetrize:
        inverse = _symmetrize_matrix(inverse)

    residual = float(np.linalg.norm(original @ inverse - identity, ord=np.inf))
    return MatrixInverseResult(
        inverse=inverse,
        condition_number=condition_number,
        residual=residual,
    )


def invert_cl_matrix(cl_matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Invert C_ell matrix for each ell using Cholesky decomposition."""
    try:
        n = cl_matrix.shape[-1]
        cho = np.linalg.cholesky(cl_matrix)
        cho_inv = np.linalg.solve(cho, np.eye(n, dtype=np.float64))
        return np.swapaxes(cho_inv, -1, -2) @ cho_inv
    except np.linalg.LinAlgError as e:
        warnings.warn(
            f"Cholesky decomposition failed for C_ell matrix: {e}"
            "Falling back to pseudo-inverse",
        )
        return np.linalg.pinv(cl_matrix)


@njit(cache=True, parallel=True, fastmath=False)
def _invert_cl_matrix_masked_numba(
    cl_matrix: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    """Invert per-ell active observable block and scatter into full matrix."""
    n_ell = cl_matrix.shape[0]
    n_obs = cl_matrix.shape[1]

    for iell in prange(n_ell):  # type: ignore[misc]
        ell = ells[iell]

        active_idx = np.empty(n_obs, dtype=np.int64)
        n_active = 0
        for obs_idx in range(n_obs):
            if ell_min_per_obs[obs_idx] <= ell <= ell_max_per_obs[obs_idx]:
                active_idx[n_active] = obs_idx
                n_active += 1

        out[iell] = 0.0
        if n_active == 0:
            continue

        cl_active = np.empty((n_active, n_active), dtype=cl_matrix.dtype)
        for i in range(n_active):
            oi = active_idx[i]
            for j in range(n_active):
                oj = active_idx[j]
                cl_active[i, j] = cl_matrix[iell, oi, oj]

        cl_active_inv = np.linalg.inv(cl_active)
        for i in range(n_active):
            oi = active_idx[i]
            for j in range(n_active):
                oj = active_idx[j]
                out[iell, oi, oj] = cl_active_inv[i, j]


def invert_cl_matrix_masked(
    cl_matrix: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Invert per-ell active observable covariance blocks."""
    out = np.empty_like(cl_matrix, dtype=np.float64)
    try:
        _invert_cl_matrix_masked_numba(
            cl_matrix, ells, ell_min_per_obs, ell_max_per_obs, out
        )
    except (np.linalg.LinAlgError, SystemError) as e:
        warnings.warn(
            f"Masked C_ell inversion failed: {e}. Falling back to pseudo-inverse."
        )
        n_ell = cl_matrix.shape[0]
        out[:] = 0.0
        for iell in range(n_ell):
            ell = ells[iell]
            active_idx = np.where((ell_min_per_obs <= ell) & (ell <= ell_max_per_obs))[
                0
            ]
            if active_idx.size == 0:
                continue
            active_block = cl_matrix[iell][np.ix_(active_idx, active_idx)]
            active_inv = np.linalg.pinv(active_block)
            out[iell][np.ix_(active_idx, active_idx)] = active_inv
    return out

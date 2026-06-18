"""Private linear-algebra helpers for Fisher matrix conditioning and C_ell inversion."""

import warnings

import numpy as np
import numpy.typing as npt
from numba import njit, prange


def _symmetrize_matrix(matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
    """Return the symmetric part of a square matrix."""
    matrix = np.asarray(matrix, dtype=np.float64)
    return 0.5 * (matrix + matrix.T)


def _diagonal_equilibrate_symmetric(
    matrix: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Symmetrize and diagonally equilibrate a Fisher-like matrix."""
    symmetric = _symmetrize_matrix(matrix)
    diag_abs = np.abs(np.diag(symmetric))
    diag_scale_floor = np.finfo(np.float64).eps * max(
        float(np.max(diag_abs, initial=0.0)),
        1.0,
    )
    scales = np.sqrt(np.maximum(diag_abs, diag_scale_floor))
    inv_scales = 1.0 / scales
    scaled = symmetric * inv_scales[:, None] * inv_scales[None, :]
    return symmetric, _symmetrize_matrix(scaled), scales


def _map_scaled_covariance_to_original(
    covariance_scaled: npt.NDArray[np.floating],
    scales: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Map covariance from diagonally scaled space back to original coordinates."""
    inv_scales = 1.0 / np.asarray(scales, dtype=np.float64)
    covariance = np.asarray(covariance_scaled, dtype=np.float64)
    return _symmetrize_matrix(covariance * inv_scales[:, None] * inv_scales[None, :])


def _invert_symmetric_matrix_stabilized(
    matrix: npt.NDArray[np.floating],
    *,
    condition_threshold: float,
    rcond: float,
    inverse_residual_threshold: float,
    ill_conditioned_warning: str,
    unstable_warning: str,
    failed_warning: str,
) -> npt.NDArray[np.float64]:
    """Invert a symmetric matrix using equilibration, solve, and scaled pinv fallback."""
    symmetric, scaled, scales = _diagonal_equilibrate_symmetric(matrix)
    cond = float(np.linalg.cond(symmetric))
    scaled_cond = float(np.linalg.cond(scaled))
    identity = np.eye(symmetric.shape[0], dtype=np.float64)

    try:
        inverse_scaled = np.linalg.solve(scaled, identity)
        inverse = _map_scaled_covariance_to_original(inverse_scaled, scales)
        residual = float(np.linalg.norm(symmetric @ inverse - identity, ord=np.inf))

        if np.isfinite(residual) and residual <= inverse_residual_threshold:
            if (
                not np.isfinite(cond)
                or cond > condition_threshold
                or not np.isfinite(scaled_cond)
                or scaled_cond > condition_threshold
            ):
                warnings.warn(
                    ill_conditioned_warning.format(
                        cond=cond,
                        scaled_cond=scaled_cond,
                        residual=residual,
                        condition_threshold=condition_threshold,
                    ),
                    RuntimeWarning,
                )
            return inverse

        warnings.warn(
            unstable_warning.format(
                residual=residual,
                inverse_residual_threshold=inverse_residual_threshold,
                rcond=rcond,
            ),
            RuntimeWarning,
        )
    except np.linalg.LinAlgError as e:
        warnings.warn(failed_warning.format(error=e, rcond=rcond), RuntimeWarning)

    inverse_scaled = np.linalg.pinv(scaled, rcond=rcond, hermitian=True)
    return _map_scaled_covariance_to_original(inverse_scaled, scales)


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

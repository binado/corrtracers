"""Fisher Matrix computation for angular power spectra."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Sequence

import h5py
import numpy as np
import numpy.typing as npt
from numba import njit, prange

from corrtracers.covariance import (
    _pair_lookup_matrix,
    cl_matrix_to_vector,
    cl_pair_indices,
    cl_pairs_from_mask,
)
from corrtracers.params import Parameter, ParameterList

if TYPE_CHECKING:
    from corrtracers.observables import Observable


@dataclass(frozen=True)
class MultitracerFisherMatrices:
    """Fisher matrices for AA, AB, BB, AA+AB, and fully joint spectrum blocks."""

    aa: np.ndarray
    cross: np.ndarray
    aa_cross: np.ndarray
    bb: np.ndarray
    joint: np.ndarray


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


@njit(cache=True, parallel=True, fastmath=False)
def _fisher_matrix_trace(
    cl_inv: npt.NDArray[np.floating],
    cl_derivatives: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
    f_sky_per_obs: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    n_params = cl_derivatives.shape[0]
    n_ells = ells.shape[0]
    n_obs = cl_inv.shape[-1]

    fisher_per_ell = np.zeros((n_ells, n_params, n_params), dtype=out.dtype)

    for iell in prange(n_ells):  # type: ignore[misc]
        ell = ells[iell]

        active_idx = np.empty(n_obs, dtype=np.int64)
        n_active = 0
        for r in range(n_obs):
            if ell_min_per_obs[r] <= ell <= ell_max_per_obs[r]:
                active_idx[n_active] = r
                n_active += 1

        if n_active == 0:
            continue

        Cinv = cl_inv[iell]
        weight = ells[iell] + 0.5
        M = np.empty((n_params, n_obs, n_obs), dtype=out.dtype)

        for i in range(n_params):
            dCi = cl_derivatives[i, iell]
            np.dot(Cinv, dCi, out=M[i])

        for i in range(n_params):
            for j in range(i, n_params):
                tr = 0.0
                for ar in range(n_active):
                    r = active_idx[ar]
                    for ac in range(n_active):
                        c = active_idx[ac]
                        if f_sky_per_obs[r] < f_sky_per_obs[c]:
                            f_sky_rc = f_sky_per_obs[r]
                        else:
                            f_sky_rc = f_sky_per_obs[c]
                        tr += f_sky_rc * M[i, r, c] * M[j, c, r]

                val = tr * weight
                fisher_per_ell[iell, i, j] += val
                if j != i:
                    fisher_per_ell[iell, j, i] += val

    out[:] = 0.0
    for iell in range(n_ells):
        out += fisher_per_ell[iell]


def _fisher_matrix_core(
    cl_matrix: npt.NDArray[np.floating],
    cl_derivatives: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
    f_sky_per_obs: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    if np.all(ell_min_per_obs <= ells[0]) and np.all(ell_max_per_obs >= ells[-1]):
        cl_inv = invert_cl_matrix(cl_matrix)
    else:
        cl_inv = invert_cl_matrix_masked(
            cl_matrix, ells, ell_min_per_obs, ell_max_per_obs
        )
    _fisher_matrix_trace(
        cl_inv,
        cl_derivatives,
        ells,
        ell_min_per_obs,
        ell_max_per_obs,
        f_sky_per_obs,
        out,
    )


def _ell_limits_from_observables(
    ells: npt.NDArray,
    n_obs: int,
    observables: Sequence["Observable"],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build per-observable ell limits with defaults from the global ell range."""
    global_ell_min = float(ells[0])
    global_ell_max = float(ells[-1])
    ell_min_per_obs = np.full(n_obs, global_ell_min, dtype=np.float64)
    ell_max_per_obs = np.full(n_obs, global_ell_max, dtype=np.float64)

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


def _f_sky_per_obs_from_observables(
    observables: Sequence["Observable"],
    n_obs: int,
) -> npt.NDArray[np.float64]:
    """Build per-observable sky fractions from observable survey metadata."""
    if len(observables) != n_obs:
        raise ValueError(
            "observables must have length matching cl_matrix shape[-1]. "
            f"Expected {n_obs}, got {len(observables)}."
        )

    f_sky_per_obs = np.empty(n_obs, dtype=np.float64)
    for iobs, obs in enumerate(observables):
        f_sky = float(obs.f_sky)
        if not np.isfinite(f_sky):
            raise ValueError(f"Observable index {iobs} has non-finite f_sky={f_sky}.")
        if not (0.0 < f_sky <= 1.0):
            raise ValueError(
                f"Observable index {iobs} has invalid f_sky={f_sky}; expected "
                "0 < f_sky <= 1."
            )
        f_sky_per_obs[iobs] = f_sky

    return f_sky_per_obs


@njit(cache=True)
def _cholesky_solve_fisher_block(
    covariance: npt.NDArray[np.float64],
    jacobian: npt.NDArray[np.float64],
    out: npt.NDArray[np.float64],
) -> bool:
    """Accumulate J.T Cov^-1 J, returning False if Cholesky fails."""
    n_cls = covariance.shape[0]
    n_params = jacobian.shape[1]
    lower = np.zeros((n_cls, n_cls), dtype=np.float64)

    for i in range(n_cls):
        for j in range(i + 1):
            value = covariance[i, j]
            for k in range(j):
                value -= lower[i, k] * lower[j, k]
            if i == j:
                if not np.isfinite(value) or value <= 0.0:
                    return False
                lower[i, j] = np.sqrt(value)
            else:
                lower[i, j] = value / lower[j, j]

    solved = np.empty((n_cls, n_params), dtype=np.float64)
    work = np.empty(n_cls, dtype=np.float64)
    for p in range(n_params):
        for i in range(n_cls):
            value = jacobian[i, p]
            for k in range(i):
                value -= lower[i, k] * work[k]
            work[i] = value / lower[i, i]

        for i in range(n_cls - 1, -1, -1):
            value = work[i]
            for k in range(i + 1, n_cls):
                value -= lower[k, i] * solved[k, p]
            solved[i, p] = value / lower[i, i]

    for p in range(n_params):
        for q in range(p, n_params):
            value = 0.0
            for i in range(n_cls):
                value += jacobian[i, p] * solved[i, q]
            out[p, q] = value
            out[q, p] = value
    return True


@njit(cache=True, parallel=True, fastmath=False)
def _multitracer_selected_fisher_per_ell_numba(
    cl_matrix: npt.NDArray[np.float64],
    cl_derivatives: npt.NDArray[np.float64],
    ells: npt.NDArray[np.float64],
    selected_i: npt.NDArray[np.int64],
    selected_j: npt.NDArray[np.int64],
    ell_min_per_obs: npt.NDArray[np.float64],
    ell_max_per_obs: npt.NDArray[np.float64],
    f_sky_per_obs: npt.NDArray[np.float64],
    fisher_per_ell: npt.NDArray[np.float64],
    failed: npt.NDArray[np.bool_],
) -> None:
    """Compute selected-spectrum Fisher blocks without constructing full covariance."""
    n_ell = cl_matrix.shape[0]
    n_selected = selected_i.size
    n_params = cl_derivatives.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        ell = ells[ell_idx]
        active_i = np.empty(n_selected, dtype=np.int64)
        active_j = np.empty(n_selected, dtype=np.int64)
        n_active = 0
        for selected_idx in range(n_selected):
            i = selected_i[selected_idx]
            j = selected_j[selected_idx]
            if (
                ell_min_per_obs[i] <= ell <= ell_max_per_obs[i]
                and ell_min_per_obs[j] <= ell <= ell_max_per_obs[j]
            ):
                active_i[n_active] = i
                active_j[n_active] = j
                n_active += 1

        fisher_per_ell[ell_idx] = 0.0
        failed[ell_idx] = False
        if n_active == 0:
            continue

        covariance = np.empty((n_active, n_active), dtype=np.float64)
        jacobian = np.empty((n_active, n_params), dtype=np.float64)
        gamma = cl_matrix[ell_idx]
        prefactor = 1.0 / (2.0 * ell + 1.0)

        for i in range(n_active):
            a = active_i[i]
            b = active_j[i]
            for p in range(n_params):
                jacobian[i, p] = cl_derivatives[p, ell_idx, a, b]
            for j in range(i, n_active):
                ap = active_i[j]
                bp = active_j[j]
                f_sky_min = min(
                    f_sky_per_obs[a],
                    f_sky_per_obs[b],
                    f_sky_per_obs[ap],
                    f_sky_per_obs[bp],
                )
                value = (prefactor / f_sky_min) * (
                    gamma[a, ap] * gamma[b, bp] + gamma[a, bp] * gamma[ap, b]
                )
                covariance[i, j] = value
                covariance[j, i] = value

        if not _cholesky_solve_fisher_block(
            covariance, jacobian, fisher_per_ell[ell_idx]
        ):
            failed[ell_idx] = True


def _failed_multitracer_selected_fisher_block(
    cl_matrix: npt.NDArray[np.float64],
    cl_derivatives: npt.NDArray[np.float64],
    ell_idx: int,
    ell: float,
    selected_i: npt.NDArray[np.int64],
    selected_j: npt.NDArray[np.int64],
    ell_min_per_obs: npt.NDArray[np.float64],
    ell_max_per_obs: npt.NDArray[np.float64],
    f_sky_per_obs: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute a failed selected-spectrum block with a covariance pseudo-inverse."""
    active_pairs = [
        (int(i), int(j))
        for i, j in zip(selected_i, selected_j, strict=True)
        if ell_min_per_obs[i] <= ell <= ell_max_per_obs[i]
        and ell_min_per_obs[j] <= ell <= ell_max_per_obs[j]
    ]
    covariance = np.empty((len(active_pairs), len(active_pairs)), dtype=np.float64)
    gamma = cl_matrix[ell_idx]
    for i, (a, b) in enumerate(active_pairs):
        for j, (ap, bp) in enumerate(active_pairs):
            f_sky_min = min(
                f_sky_per_obs[a],
                f_sky_per_obs[b],
                f_sky_per_obs[ap],
                f_sky_per_obs[bp],
            )
            covariance[i, j] = (
                gamma[a, ap] * gamma[b, bp] + gamma[a, bp] * gamma[ap, b]
            ) / ((2.0 * ell + 1.0) * f_sky_min)
    jacobian = np.asarray(
        [
            [cl_derivatives[p, ell_idx, a, b] for p in range(cl_derivatives.shape[0])]
            for a, b in active_pairs
        ],
        dtype=np.float64,
    )
    return jacobian.T @ np.linalg.pinv(covariance, hermitian=True) @ jacobian


def _multitracer_selected_fisher(
    cl_matrix: npt.NDArray[np.float64],
    cl_derivatives: npt.NDArray[np.float64],
    ells: npt.NDArray[np.float64],
    selected_i: npt.NDArray[np.int64],
    selected_j: npt.NDArray[np.int64],
    ell_min_per_obs: npt.NDArray[np.float64],
    ell_max_per_obs: npt.NDArray[np.float64],
    f_sky_per_obs: npt.NDArray[np.float64],
    *,
    selection_name: str,
    singular: Literal["raise", "pinv"],
) -> npt.NDArray[np.float64]:
    """Compute a correlated Fisher matrix for selected multitracer spectra."""
    fisher_per_ell = np.empty(
        (ells.size, cl_derivatives.shape[0], cl_derivatives.shape[0]),
        dtype=np.float64,
    )
    failed = np.empty(ells.size, dtype=np.bool_)
    _multitracer_selected_fisher_per_ell_numba(
        cl_matrix,
        cl_derivatives,
        ells,
        selected_i,
        selected_j,
        ell_min_per_obs,
        ell_max_per_obs,
        f_sky_per_obs,
        fisher_per_ell,
        failed,
    )
    failed_indices = np.flatnonzero(failed)
    if failed_indices.size and singular == "raise":
        ell_idx = int(failed_indices[0])
        active_pairs = tuple(
            (int(i), int(j))
            for i, j in zip(selected_i, selected_j, strict=True)
            if ell_min_per_obs[i] <= ells[ell_idx] <= ell_max_per_obs[i]
            and ell_min_per_obs[j] <= ells[ell_idx] <= ell_max_per_obs[j]
        )
        raise np.linalg.LinAlgError(
            f"Selected {selection_name} C_ell covariance is not positive definite at "
            f"ell={ells[ell_idx]} for active pairs {active_pairs}."
        )
    for ell_idx in failed_indices:
        fisher_per_ell[ell_idx] = _failed_multitracer_selected_fisher_block(
            cl_matrix,
            cl_derivatives,
            int(ell_idx),
            float(ells[ell_idx]),
            selected_i,
            selected_j,
            ell_min_per_obs,
            ell_max_per_obs,
            f_sky_per_obs,
        )
    return np.sum(fisher_per_ell, axis=0)


@njit(cache=True, parallel=True, fastmath=False)
def _fisher_cl_covariance_per_ell_numba(
    full_cl_vector: npt.NDArray[np.float64],
    full_cl_derivatives: npt.NDArray[np.float64],
    ells: npt.NDArray[np.float64],
    pair_i: npt.NDArray[np.int64],
    pair_j: npt.NDArray[np.int64],
    pair_lookup: npt.NDArray[np.int64],
    selected_indices: npt.NDArray[np.int64],
    ell_min_per_selected_cl: npt.NDArray[np.float64],
    ell_max_per_selected_cl: npt.NDArray[np.float64],
    fisher_per_ell: npt.NDArray[np.float64],
    failed: npt.NDArray[np.bool_],
) -> None:
    n_ell = full_cl_vector.shape[0]
    n_selected = selected_indices.shape[0]
    n_params = full_cl_derivatives.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        ell = ells[ell_idx]
        active = np.empty(n_selected, dtype=np.int64)
        n_active = 0
        for selected_pos in range(n_selected):
            if (
                ell_min_per_selected_cl[selected_pos]
                <= ell
                <= ell_max_per_selected_cl[selected_pos]
            ):
                active[n_active] = selected_indices[selected_pos]
                n_active += 1

        fisher_per_ell[ell_idx] = 0.0
        failed[ell_idx] = False
        if n_active == 0:
            continue

        covariance = np.empty((n_active, n_active), dtype=np.float64)
        jacobian = np.empty((n_active, n_params), dtype=np.float64)
        cl = full_cl_vector[ell_idx]
        prefactor = 1.0 / (2.0 * ell + 1.0)

        for a in range(n_active):
            cl_a = active[a]
            i = pair_i[cl_a]
            j = pair_j[cl_a]
            for p in range(n_params):
                jacobian[a, p] = full_cl_derivatives[p, ell_idx, cl_a]
            for b in range(a, n_active):
                cl_b = active[b]
                ip = pair_i[cl_b]
                jp = pair_j[cl_b]
                value = prefactor * (
                    cl[pair_lookup[i, ip]] * cl[pair_lookup[j, jp]]
                    + cl[pair_lookup[i, jp]] * cl[pair_lookup[j, ip]]
                )
                covariance[a, b] = value
                covariance[b, a] = value

        if not _cholesky_solve_fisher_block(
            covariance, jacobian, fisher_per_ell[ell_idx]
        ):
            failed[ell_idx] = True


def _prepare_cl_covariance_selection(
    full_cl_vector: npt.NDArray,
    ells: npt.NDArray,
    cl_mask: npt.NDArray[np.bool_] | None,
    ell_min_per_obs: npt.NDArray | None,
    ell_max_per_obs: npt.NDArray | None,
    ell_cut_mode: Literal["per_spectrum", "common"],
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    n_cls = full_cl_vector.shape[1]
    n_obs = int((np.sqrt(8 * n_cls + 1) - 1) / 2)
    pair_i, pair_j = cl_pair_indices(n_obs)
    if pair_i.size != n_cls:
        raise ValueError(f"full_cl_vector has non-triangular last axis {n_cls}.")

    if cl_mask is None:
        mask = np.ones(n_cls, dtype=np.bool_)
    else:
        mask = np.asarray(cl_mask, dtype=np.bool_)
        if mask.shape != (n_cls,):
            raise ValueError(f"cl_mask must have shape {(n_cls,)}, got {mask.shape}.")
    selected_indices = np.flatnonzero(mask).astype(np.int64)
    if selected_indices.size == 0:
        raise ValueError("cl_mask must select at least one spectrum.")

    if ell_min_per_obs is None:
        obs_min = np.full(n_obs, float(ells[0]), dtype=np.float64)
    else:
        obs_min = np.asarray(ell_min_per_obs, dtype=np.float64)
    if ell_max_per_obs is None:
        obs_max = np.full(n_obs, float(ells[-1]), dtype=np.float64)
    else:
        obs_max = np.asarray(ell_max_per_obs, dtype=np.float64)
    if obs_min.shape != (n_obs,) or obs_max.shape != (n_obs,):
        raise ValueError("Per-observable ell limits must have shape (n_obs,).")

    selected_i = pair_i[selected_indices]
    selected_j = pair_j[selected_indices]
    selected_min = np.maximum(obs_min[selected_i], obs_min[selected_j])
    selected_max = np.minimum(obs_max[selected_i], obs_max[selected_j])

    if ell_cut_mode == "common":
        common_min = float(np.max(selected_min))
        common_max = float(np.min(selected_max))
        if common_min > common_max:
            raise ValueError("Selected spectra have no common ell range.")
        selected_min[:] = common_min
        selected_max[:] = common_max
    elif ell_cut_mode != "per_spectrum":
        raise ValueError(
            f"ell_cut_mode must be 'per_spectrum' or 'common', got {ell_cut_mode!r}."
        )

    return pair_i, pair_j, selected_indices, selected_min, selected_max


def _failed_cl_covariance_fisher_block(
    full_cl_vector: npt.NDArray[np.float64],
    full_cl_derivatives: npt.NDArray[np.float64],
    ell_idx: int,
    ell: float,
    pair_i: npt.NDArray[np.int64],
    pair_j: npt.NDArray[np.int64],
    pair_lookup: npt.NDArray[np.int64],
    selected_indices: npt.NDArray[np.int64],
    selected_min: npt.NDArray[np.float64],
    selected_max: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    active_mask = (selected_min <= ell) & (ell <= selected_max)
    active = selected_indices[active_mask]
    covariance = np.empty((active.size, active.size), dtype=np.float64)
    for a, cl_a in enumerate(active):
        i, j = pair_i[cl_a], pair_j[cl_a]
        for b, cl_b in enumerate(active):
            ip, jp = pair_i[cl_b], pair_j[cl_b]
            covariance[a, b] = (
                full_cl_vector[ell_idx, pair_lookup[i, ip]]
                * full_cl_vector[ell_idx, pair_lookup[j, jp]]
                + full_cl_vector[ell_idx, pair_lookup[i, jp]]
                * full_cl_vector[ell_idx, pair_lookup[j, ip]]
            ) / (2.0 * ell + 1.0)
    jacobian = full_cl_derivatives[:, ell_idx, active].T
    return jacobian.T @ np.linalg.pinv(covariance, hermitian=True) @ jacobian


def compute_fisher_matrix_cl_covariance_per_ell(
    full_cl_vector: npt.NDArray,
    full_cl_derivatives: npt.NDArray,
    ells: npt.NDArray,
    *,
    cl_mask: npt.NDArray[np.bool_] | None = None,
    ell_min_per_obs: npt.NDArray | None = None,
    ell_max_per_obs: npt.NDArray | None = None,
    ell_cut_mode: Literal["per_spectrum", "common"] = "per_spectrum",
    singular: Literal["raise", "pinv"] = "raise",
) -> npt.NDArray[np.float64]:
    """Compute full-sky per-ell Fisher contributions in spectrum space."""
    if singular not in {"raise", "pinv"}:
        raise ValueError("singular must be 'raise' or 'pinv'.")
    if full_cl_vector.ndim != 2 or full_cl_derivatives.ndim != 3:
        raise ValueError(
            "Expected vector shapes (n_ell, n_cls) and (n_param, n_ell, n_cls)."
        )
    if full_cl_derivatives.shape[1:] != full_cl_vector.shape:
        raise ValueError("full_cl_derivatives axes must match full_cl_vector.")

    cl_vector = np.asarray(full_cl_vector, dtype=np.float64)
    derivatives = np.asarray(full_cl_derivatives, dtype=np.float64)
    ell_array = np.asarray(ells, dtype=np.float64)
    if ell_array.ndim != 1 or ell_array.size != cl_vector.shape[0]:
        raise ValueError("ells must be 1D and match the full_cl_vector ell axis.")
    pair_i, pair_j, selected, selected_min, selected_max = (
        _prepare_cl_covariance_selection(
            cl_vector,
            ell_array,
            cl_mask,
            ell_min_per_obs,
            ell_max_per_obs,
            ell_cut_mode,
        )
    )
    pair_lookup = _pair_lookup_matrix(pair_i[-1] + 1)
    fisher_per_ell = np.empty(
        (ell_array.size, derivatives.shape[0], derivatives.shape[0]),
        dtype=np.float64,
    )
    failed = np.empty(ell_array.size, dtype=np.bool_)
    _fisher_cl_covariance_per_ell_numba(
        cl_vector,
        derivatives,
        ell_array,
        pair_i,
        pair_j,
        pair_lookup,
        selected,
        selected_min,
        selected_max,
        fisher_per_ell,
        failed,
    )

    failed_indices = np.flatnonzero(failed)
    if failed_indices.size and singular == "raise":
        ell_idx = int(failed_indices[0])
        active_mask = (selected_min <= ell_array[ell_idx]) & (
            ell_array[ell_idx] <= selected_max
        )
        pairs = cl_pairs_from_mask(
            pair_i[-1] + 1,
            np.isin(np.arange(pair_i.size), selected[active_mask]),
        )
        raise np.linalg.LinAlgError(
            "Selected C_ell covariance is not positive definite at "
            f"ell={ell_array[ell_idx]} for active pairs {pairs}."
        )
    for ell_idx in failed_indices:
        fisher_per_ell[ell_idx] = _failed_cl_covariance_fisher_block(
            cl_vector,
            derivatives,
            int(ell_idx),
            float(ell_array[ell_idx]),
            pair_i,
            pair_j,
            pair_lookup,
            selected,
            selected_min,
            selected_max,
        )
    return fisher_per_ell


def compute_fisher_matrix_cl_covariance(
    full_cl_vector: npt.NDArray,
    full_cl_derivatives: npt.NDArray,
    ells: npt.NDArray,
    *,
    cl_mask: npt.NDArray[np.bool_] | None = None,
    ell_min_per_obs: npt.NDArray | None = None,
    ell_max_per_obs: npt.NDArray | None = None,
    ell_cut_mode: Literal["per_spectrum", "common"] = "per_spectrum",
    f_sky: float = 1.0,
    singular: Literal["raise", "pinv"] = "raise",
) -> npt.NDArray[np.float64]:
    """Compute a Fisher matrix by solving selected spectrum covariance blocks."""
    if not (0.0 < f_sky <= 1.0):
        raise ValueError(f"f_sky must satisfy 0 < f_sky <= 1, got {f_sky}.")
    return f_sky * np.sum(
        compute_fisher_matrix_cl_covariance_per_ell(
            full_cl_vector,
            full_cl_derivatives,
            ells,
            cl_mask=cl_mask,
            ell_min_per_obs=ell_min_per_obs,
            ell_max_per_obs=ell_max_per_obs,
            ell_cut_mode=ell_cut_mode,
            singular=singular,
        ),
        axis=0,
    )


def _validate_multitracer_groups(
    group_a: Sequence[int],
    group_b: Sequence[int],
    n_obs: int,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Validate and normalize an observable partition."""
    groups = []
    for name, group in (("group_a", group_a), ("group_b", group_b)):
        values = np.asarray(group)
        if values.ndim != 1:
            raise ValueError(f"{name} must be a one-dimensional sequence of indices.")
        if values.size == 0:
            raise ValueError(f"{name} must be non-empty.")
        if not np.issubdtype(values.dtype, np.integer):
            raise ValueError(f"{name} must contain only integer indices.")
        indices = values.astype(np.int64)
        if np.unique(indices).size != indices.size:
            raise ValueError(f"{name} must contain unique indices.")
        if np.any(indices < 0) or np.any(indices >= n_obs):
            raise ValueError(f"{name} contains an index out of bounds for {n_obs=}.")
        groups.append(indices)

    a, b = groups
    if np.intersect1d(a, b).size:
        raise ValueError("group_a and group_b must be disjoint.")
    if np.union1d(a, b).size != n_obs:
        raise ValueError("group_a and group_b must together contain every observable.")
    return a, b


def _slice_observable_block(
    array: npt.NDArray, indices: npt.NDArray[np.int64]
) -> npt.NDArray:
    """Select both observable axes while preserving the requested order."""
    return np.take(np.take(array, indices, axis=-2), indices, axis=-1)


def parameter_multitracer_fisher_matrices(
    cl_matrix: np.ndarray,
    cl_derivatives: np.ndarray,
    ells: np.ndarray,
    group_a: Sequence[int],
    group_b: Sequence[int],
    observables: Sequence["Observable"],
    *,
    singular: Literal["raise", "pinv"] = "raise",
) -> MultitracerFisherMatrices:
    """Compute separate, AA+AB correlated, and fully joint Fisher matrices."""
    if singular not in {"raise", "pinv"}:
        raise ValueError("singular must be 'raise' or 'pinv'.")
    if cl_matrix.ndim != 3 or cl_matrix.shape[-2] != cl_matrix.shape[-1]:
        raise ValueError("cl_matrix must have shape (n_ell, n_obs, n_obs).")
    if cl_derivatives.ndim != 4:
        raise ValueError(
            "cl_derivatives must have shape (n_params, n_ell, n_obs, n_obs)."
        )
    if cl_derivatives.shape[1:] != cl_matrix.shape:
        raise ValueError("cl_derivatives axes must match cl_matrix.")
    if ells.ndim != 1 or ells.size != cl_matrix.shape[0]:
        raise ValueError("ells must be 1D and match the cl_matrix ell axis.")

    n_obs = cl_matrix.shape[-1]
    a, b = _validate_multitracer_groups(group_a, group_b, n_obs)
    ell_array = np.asarray(ells, dtype=np.float64)
    gamma = np.asarray(cl_matrix, dtype=np.float64)
    derivatives = np.asarray(cl_derivatives, dtype=np.float64)
    ell_min, ell_max = _ell_limits_from_observables(ell_array, n_obs, observables)
    f_sky = _f_sky_per_obs_from_observables(observables, n_obs)

    observables_a = tuple(observables[int(i)] for i in a)
    observables_b = tuple(observables[int(i)] for i in b)
    aa = fisher_matrix(
        _slice_observable_block(gamma, a),
        _slice_observable_block(derivatives, a),
        ell_array,
        observables_a,
    )
    bb = fisher_matrix(
        _slice_observable_block(gamma, b),
        _slice_observable_block(derivatives, b),
        ell_array,
        observables_b,
    )
    joint = fisher_matrix(gamma, derivatives, ell_array, observables)

    cross_i = np.repeat(a, b.size)
    cross_j = np.tile(b, a.size)
    cross = _multitracer_selected_fisher(
        gamma,
        derivatives,
        ell_array,
        cross_i,
        cross_j,
        ell_min,
        ell_max,
        f_sky,
        selection_name="AB",
        singular=singular,
    )

    aa_positions_i, aa_positions_j = np.triu_indices(a.size)
    aa_i = a[aa_positions_i]
    aa_j = a[aa_positions_j]
    aa_cross = _multitracer_selected_fisher(
        gamma,
        derivatives,
        ell_array,
        np.concatenate((aa_i, cross_i)),
        np.concatenate((aa_j, cross_j)),
        ell_min,
        ell_max,
        f_sky,
        selection_name="AA+AB",
        singular=singular,
    )

    return MultitracerFisherMatrices(
        aa=aa,
        cross=cross,
        aa_cross=aa_cross,
        bb=bb,
        joint=joint,
    )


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
    """

    matrix: npt.NDArray
    parameters: Sequence[Parameter]
    ells: npt.NDArray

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

    def covariance(
        self,
        *,
        condition_threshold: float = 1e10,
        rcond: float | None = None,
        inverse_residual_threshold: float = 1e-6,
    ) -> npt.NDArray:
        """
        Compute parameter covariance matrix.

        This method uses a numerically robust strategy:
        - attempt a direct inverse first and validate it via residual
        - fall back to pseudo-inverse only if direct inversion fails or is unstable
        - report ill-conditioning through warnings, without automatically discarding
          weak-but-finite modes

        Returns
        -------
        npt.NDArray
            Covariance matrix derived from the Fisher matrix.
        """
        if rcond is None:
            # Align with numpy's machine-precision scale by default.
            rcond = np.finfo(np.float64).eps * max(self.matrix.shape)

        return _invert_symmetric_matrix_stabilized(
            self.matrix,
            condition_threshold=condition_threshold,
            rcond=rcond,
            inverse_residual_threshold=inverse_residual_threshold,
            ill_conditioned_warning=(
                "Fisher matrix is ill-conditioned "
                "(cond={cond:.3e}, scaled_cond={scaled_cond:.3e}), "
                "but stabilized solve after symmetrization and diagonal "
                "scaling is acceptable "
                "(||F F^-1 - I||_inf={residual:.3e})."
            ),
            unstable_warning=(
                "Stabilized Fisher solve appears numerically unstable "
                "(||F F^-1 - I||_inf={residual:.3e} > "
                "{inverse_residual_threshold:.3e}); using pseudo-inverse on "
                "the symmetrized diagonally scaled Fisher matrix with "
                "rcond={rcond:.3e}."
            ),
            failed_warning=(
                "Stabilized Fisher solve failed "
                "({error}); using pseudo-inverse on the symmetrized diagonally "
                "scaled Fisher matrix with rcond={rcond:.3e}."
            ),
        )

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

    def to_file(self, path: Path) -> None:
        """
        Save Fisher result to HDF5.

        Parameters
        ----------
        path : Path
            Output file path (typically .h5)
        """
        parameters_json = json.dumps(
            [parameter.to_dict() for parameter in self.parameters]
        )
        with h5py.File(path, "w") as f:
            f.create_dataset("matrix", data=self.matrix)
            f.create_dataset("ells", data=self.ells)
            f.attrs["parameters_json"] = parameters_json

    @classmethod
    def from_file(cls, path: Path) -> "FisherResult":
        """
        Load Fisher result from HDF5 written by :meth:`to_file`.

        Parameters
        ----------
        path : Path
            Input file path (typically .h5)

        Returns
        -------
        FisherResult
            Restored result; parameters are rebuilt via
            :meth:`Parameter.from_dict` for each entry in ``parameters_json``.
        """
        path = Path(path)
        with h5py.File(path, "r") as f:
            matrix = np.asarray(f["matrix"][()])
            ells = np.asarray(f["ells"][()])
            raw_parameters = f.attrs["parameters_json"]
        if isinstance(raw_parameters, bytes | np.bytes_):
            raw_parameters = raw_parameters.decode("utf-8")
        parameter_dicts = json.loads(raw_parameters)
        parameters = tuple(Parameter.from_dict(d) for d in parameter_dicts)
        return cls(matrix=matrix, parameters=parameters, ells=ells)

    def _fix_indices(self, fixed_indices: Sequence[int]) -> "FisherResult":
        """
        Return a new FisherResult with specified indices fixed.

        Parameters
        ----------
        fixed_indices : Sequence[int]
            Indices of parameters to fix

        Returns
        -------
        FisherResult
            New FisherResult with fixed parameters removed
        """
        if not fixed_indices:
            return self

        fixed_indices = tuple(sorted(set(fixed_indices)))
        keep = tuple(i for i in range(self.n_params) if i not in fixed_indices)
        if not keep:
            raise ValueError("Cannot fix all parameters.")

        matrix = self.matrix[np.ix_(keep, keep)]
        parameters = tuple(self.parameters[i] for i in keep)
        return FisherResult(
            matrix=matrix,
            parameters=parameters,
            ells=self.ells,
        )

    def fix_parameters(self, parameters: Sequence[Parameter]) -> "FisherResult":
        """
        Return a new FisherResult with specified parameters fixed.

        Parameters
        ----------
        parameters : Sequence[Parameter]
            Parameters to fix (matched by name)

        Returns
        -------
        FisherResult
            New FisherResult with specified parameters removed
        """
        parameter_names_to_fix = {p.name for p in parameters}
        fixed_indices = [
            i
            for i, parameter in enumerate(self.parameters)
            if parameter.name in parameter_names_to_fix
        ]
        return self._fix_indices(fixed_indices)

    def fix_bias_parameters(self) -> "FisherResult":
        """
        Return a new FisherResult with bias parameters fixed.

        Returns
        -------
        FisherResult
            New FisherResult with bias parameters removed
        """
        bias_indices = [
            i
            for i, parameter in enumerate(self.parameters)
            if parameter.is_bias_parameter
        ]
        return self._fix_indices(bias_indices)

    def _marginalize_over_indices(
        self, marginalized_indices: Sequence[int]
    ) -> tuple[npt.NDArray[np.float64], tuple[int, ...]]:
        marginalized = tuple(sorted(set(marginalized_indices)))
        if not marginalized:
            return np.array(self.matrix, copy=True), tuple(range(self.n_params))

        keep = tuple(i for i in range(self.n_params) if i not in marginalized)
        if not keep:
            raise ValueError("Cannot marginalize over all parameters.")

        _, scaled, scales = _diagonal_equilibrate_symmetric(self.matrix)
        fisher_kk = scaled[np.ix_(keep, keep)]
        fisher_km = scaled[np.ix_(keep, marginalized)]
        fisher_mk = scaled[np.ix_(marginalized, keep)]
        fisher_mm = scaled[np.ix_(marginalized, marginalized)]

        try:
            solved = np.linalg.solve(fisher_mm, fisher_mk)
        except np.linalg.LinAlgError as e:
            warnings.warn(
                "Marginalization nuisance block solve failed "
                f"({e}); using pseudo-inverse on the symmetrized diagonally "
                "scaled nuisance block.",
                RuntimeWarning,
            )
            solved = np.linalg.pinv(fisher_mm, hermitian=True) @ fisher_mk

        reduced_scaled = _symmetrize_matrix(fisher_kk - fisher_km @ solved)
        keep_scales = scales[np.asarray(keep, dtype=np.int64)]
        reduced = _symmetrize_matrix(
            reduced_scaled * keep_scales[:, None] * keep_scales[None, :]
        )
        return reduced, keep

    def marginalize_bias_parameters(
        self,
        method: Literal["schur", "covariance"] = "covariance",
    ) -> "FisherResult":
        """
        Marginalize over parameters with ``parameter_type='bias'``.

        Parameters
        ----------
        method : {"schur", "covariance"}, default="covariance"
            Numerical strategy used to eliminate bias parameters. ``"schur"``
            applies the explicit Schur complement to the Fisher matrix;
            ``"covariance"`` marginalizes in covariance space and maps back to a
            reduced Fisher matrix.

        Returns
        -------
        FisherResult
            Fisher result for non-bias parameters only.
        """
        bias_parameters = [
            parameter for parameter in self.parameters if parameter.is_bias_parameter
        ]
        return self.marginalize_parameters(bias_parameters, method=method)

    def marginalize_parameters(
        self,
        parameters: Sequence[Parameter],
        method: Literal["schur", "covariance"] = "covariance",
    ) -> "FisherResult":
        """
        Marginalize over specified parameters.

        Parameters
        ----------
        parameters : Sequence[Parameter]
            Parameters to marginalize over (matched by name).
        method : {"schur", "covariance"}, default="covariance"
            Numerical strategy used to eliminate parameters. ``"schur"``
            applies the explicit Schur complement to the Fisher matrix;
            ``"covariance"`` marginalizes in covariance space and maps back to a
            reduced Fisher matrix.

        Returns
        -------
        FisherResult
            Fisher result for non-marginalized parameters only.
        """
        if method not in {"schur", "covariance"}:
            raise ValueError(
                f"Unknown marginalization method '{method}'. "
                "Expected one of: 'schur', 'covariance'."
            )

        parameter_names_to_marginalize = {p.name for p in parameters}
        marginalized_indices = [
            i
            for i, parameter in enumerate(self.parameters)
            if parameter.name in parameter_names_to_marginalize
        ]
        if not marginalized_indices:
            return FisherResult(
                matrix=np.array(self.matrix, copy=True),
                parameters=self.parameters,
                ells=np.array(self.ells, copy=True),
            )

        keep_indices = tuple(
            i for i in range(self.n_params) if i not in marginalized_indices
        )
        if not keep_indices:
            raise ValueError("Cannot marginalize over all parameters.")

        if method == "schur":
            reduced_matrix, keep_indices = self._marginalize_over_indices(
                marginalized_indices
            )
        else:
            cov = self.covariance()
            reduced_covariance = cov[np.ix_(keep_indices, keep_indices)]
            reduced_matrix = _invert_symmetric_matrix_stabilized(
                reduced_covariance,
                condition_threshold=1e10,
                rcond=np.finfo(np.float64).eps * max(reduced_covariance.shape),
                inverse_residual_threshold=1e-6,
                ill_conditioned_warning=(
                    "Reduced covariance block is ill-conditioned "
                    "(cond={cond:.3e}, scaled_cond={scaled_cond:.3e}), "
                    "but stabilized solve after symmetrization and diagonal "
                    "scaling is acceptable "
                    "(||C F - I||_inf={residual:.3e})."
                ),
                unstable_warning=(
                    "Stabilized reduced-covariance solve appears numerically unstable "
                    "(||C F - I||_inf={residual:.3e} > "
                    "{inverse_residual_threshold:.3e}); using pseudo-inverse on "
                    "the symmetrized diagonally scaled covariance block with "
                    "rcond={rcond:.3e}."
                ),
                failed_warning=(
                    "Stabilized reduced-covariance solve failed "
                    "({error}); using pseudo-inverse on the symmetrized diagonally "
                    "scaled covariance block with rcond={rcond:.3e}."
                ),
            )
        return FisherResult(
            matrix=reduced_matrix,
            parameters=tuple(self.parameters[i] for i in keep_indices),
            ells=np.array(self.ells, copy=True),
        )

    @classmethod
    def from_derivatives(
        cls,
        cl_derivatives: npt.NDArray,
        cl_matrix: npt.NDArray,
        parameters: Sequence[Parameter],
        ells: npt.NDArray,
        observables: Sequence["Observable"],
        *,
        method: Literal["trace", "cl_covariance"] = "trace",
        cl_mask: npt.NDArray[np.bool_] | None = None,
        ell_cut_mode: Literal["per_spectrum", "common"] = "per_spectrum",
        f_sky: float = 1.0,
        singular: Literal["raise", "pinv"] = "raise",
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
        observables : Sequence[Observable]
            Observables in the same order as ``cl_matrix``. Their
            per-observable ``ell_min``/``ell_max`` values are used to gate
            multipole ranges and sky fractions in the Fisher sum.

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
        if observables is None:
            raise ValueError(
                "observables are required to compute per-observable f_sky."
            )
        matrix = fisher_matrix(
            cl_matrix=cl_matrix,
            cl_derivatives=cl_derivatives,
            ells=ells,
            observables=observables,
            method=method,
            cl_mask=cl_mask,
            ell_cut_mode=ell_cut_mode,
            f_sky=f_sky,
            singular=singular,
        )
        return cls(
            matrix=matrix,
            parameters=parameters,
            ells=ells,
        )


def fisher_matrix(
    cl_matrix: npt.NDArray,
    cl_derivatives: npt.NDArray,
    ells: npt.NDArray,
    observables: Sequence["Observable"],
    *,
    method: Literal["trace", "cl_covariance"] = "trace",
    cl_mask: npt.NDArray[np.bool_] | None = None,
    ell_cut_mode: Literal["per_spectrum", "common"] = "per_spectrum",
    f_sky: float = 1.0,
    singular: Literal["raise", "pinv"] = "raise",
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
    observables : Sequence[Observable]
        Observables in the same order as ``cl_matrix``. Their
        ``ell_min``/``ell_max`` values define per-observable multipole masks.

    Returns
    -------
    npt.NDArray
        Fisher matrix with shape (n_params, n_params)
    """
    if observables is None:
        raise ValueError("observables are required to compute per-observable f_sky.")

    n_params = cl_derivatives.shape[0]
    n_obs = cl_matrix.shape[-1]
    ell_min_per_obs, ell_max_per_obs = _ell_limits_from_observables(
        ells=ells, n_obs=n_obs, observables=observables
    )
    if method == "cl_covariance":
        return compute_fisher_matrix_cl_covariance(
            cl_matrix_to_vector(cl_matrix),
            cl_matrix_to_vector(cl_derivatives),
            ells,
            cl_mask=cl_mask,
            ell_min_per_obs=ell_min_per_obs,
            ell_max_per_obs=ell_max_per_obs,
            ell_cut_mode=ell_cut_mode,
            f_sky=f_sky,
            singular=singular,
        )
    if method != "trace":
        raise ValueError(f"Unknown Fisher method {method!r}.")
    if cl_mask is not None:
        raise ValueError("cl_mask is only supported by method='cl_covariance'.")

    f_sky_per_obs = _f_sky_per_obs_from_observables(
        observables=observables, n_obs=n_obs
    )
    out = np.empty((n_params, n_params), dtype=np.float64)
    _fisher_matrix_core(
        cl_matrix,
        cl_derivatives,
        ells,
        ell_min_per_obs,
        ell_max_per_obs,
        f_sky_per_obs,
        out,
    )
    return out


def compute_fisher_matrix_masked(
    cl_derivatives: npt.NDArray,
    cl_matrix: npt.NDArray,
    ells: npt.NDArray,
    ell_min_per_obs: npt.NDArray,
    ell_max_per_obs: npt.NDArray,
    f_sky_per_obs: npt.ArrayLike | float = 1.0,
) -> npt.NDArray:
    """
    Compute Fisher matrix with explicit per-observable ell limits.

    ``f_sky_per_obs`` may be a scalar (expanded to all observables) or
    an explicit vector with shape ``(n_obs,)``.
    """
    n_params = cl_derivatives.shape[0]
    n_obs = cl_matrix.shape[-1]
    if np.isscalar(f_sky_per_obs):
        f_sky_arr = np.full(
            n_obs, np.asarray(f_sky_per_obs, dtype=np.float64).item(), dtype=np.float64
        )
    else:
        f_sky_arr = np.asarray(f_sky_per_obs, dtype=np.float64)
        if f_sky_arr.shape != (n_obs,):
            raise ValueError(
                "f_sky_per_obs must have shape (n_obs,). "
                f"Expected {(n_obs,)}, got {f_sky_arr.shape}."
            )
    out = np.empty((n_params, n_params), dtype=np.float64)
    _fisher_matrix_core(
        cl_matrix,
        cl_derivatives,
        ells,
        np.asarray(ell_min_per_obs, dtype=np.float64),
        np.asarray(ell_max_per_obs, dtype=np.float64),
        f_sky_arr,
        out,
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
    observables: Sequence["Observable"],
    *,
    method: Literal["trace", "cl_covariance"] = "trace",
    cl_mask: npt.NDArray[np.bool_] | None = None,
    ell_cut_mode: Literal["per_spectrum", "common"] = "per_spectrum",
    f_sky: float = 1.0,
    singular: Literal["raise", "pinv"] = "raise",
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
    observables : Sequence[Observable]
        Observables in the same order as ``cl_matrix``. Their
        ``ell_min``/``ell_max`` values define per-observable multipole masks.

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
    if observables is None:
        raise ValueError("observables are required to compute per-observable f_sky.")

    return FisherResult.from_derivatives(
        cl_derivatives=cl_derivatives,
        cl_matrix=cl_matrix,
        parameters=active_params,
        ells=ells,
        observables=observables,
        method=method,
        cl_mask=cl_mask,
        ell_cut_mode=ell_cut_mode,
        f_sky=f_sky,
        singular=singular,
    )

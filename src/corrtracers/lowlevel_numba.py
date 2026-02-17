"""Low-level pure-array API for angular spectra and Fisher computations.

This module provides a split API:

- Numba-compiled pure functions that operate only on NumPy arrays.
- High-level adapter functions that extract arrays from Observable objects and
  dispatch to the low-level kernels.

The design goal is to keep the numerical core isolated and reusable across both
FFTLog and Limber pipelines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from numba import njit, prange

if TYPE_CHECKING:
    from corrtracers.observables import Observable

FOUR_PI = 4.0 * np.pi
TWO_PI_SQUARED = 2.0 * np.pi**2


@dataclass(frozen=True)
class LowLevelClResult:
    """Container returned by low-level C_ell adapters."""

    cl_matrix: npt.NDArray
    pair_cl_base: npt.NDArray
    pair_i: npt.NDArray
    pair_j: npt.NDArray


def upper_triangle_pairs(
    n_obs: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Return upper-triangular observable pair indices.

    Parameters
    ----------
    n_obs : int
        Number of observables.

    Returns
    -------
    tuple[ndarray, ndarray]
        Pair index arrays ``(pair_i, pair_j)``, both with shape ``(n_pair,)``
        and dtype ``int32``, where ``n_pair = n_obs * (n_obs + 1) / 2``.
        The diagonal is included and ordering matches ``numpy.triu_indices``.

    Raises
    ------
    ValueError
        If ``n_obs <= 0``.
    """
    if n_obs <= 0:
        raise ValueError(f"n_obs must be > 0, got {n_obs}")
    i, j = np.triu_indices(n_obs)
    return i.astype(np.int32), j.astype(np.int32)


@njit(cache=True)
def build_active_obs_mask(
    ells: npt.NDArray,
    obs_ell_min: npt.NDArray,
    obs_ell_max: npt.NDArray,
    out_mask: npt.NDArray,
) -> None:
    """Build per-ell observable activity mask.

    Parameters
    ----------
    ells : ndarray, shape (n_ell,)
        Multipole values.
    obs_ell_min : ndarray, shape (n_obs,)
        Minimum multipole for each observable.
    obs_ell_max : ndarray, shape (n_obs,)
        Maximum multipole for each observable.
    out_mask : ndarray of bool, shape (n_ell, n_obs)
        Output mask (boolean), filled in-place.

    Returns
    -------
    None
    """
    n_ell = ells.shape[0]
    n_obs = obs_ell_min.shape[0]
    for ell_idx in range(n_ell):
        ell = ells[ell_idx]
        for obs_idx in range(n_obs):
            out_mask[ell_idx, obs_idx] = (
                ell >= obs_ell_min[obs_idx] and ell <= obs_ell_max[obs_idx]
            )


@njit(cache=True, parallel=True, fastmath=True)
def integrate_pairs_trapz(
    delta_obs_ell_x: npt.NDArray,
    source_ell_x: npt.NDArray,
    dx: npt.NDArray,
    pair_i: npt.NDArray,
    pair_j: npt.NDArray,
    pair_pref_ell: npt.NDArray,
    out_pair_cl: npt.NDArray,
) -> None:
    """Integrate pair spectra with trapezoid rule over the last axis.

    Computes, for each pair p=(i,j) and multipole ell:
        C_base[p, ell] = pref[p, ell] * int dX Delta_i(ell, X) Delta_j(ell, X) S(ell, X)

    where X is either log(k) (FFTLog path) or chi (Limber path).

    `source_ell_x` may have shape (1, n_x) for ell-independent source.

    Parameters
    ----------
    delta_obs_ell_x : ndarray, shape (n_obs, n_ell, n_x)
        Observable kernels sampled on integration grid ``X``.
    source_ell_x : ndarray, shape (n_ell, n_x) or (1, n_x)
        Source term. Use shape ``(1, n_x)`` for ell-independent source terms.
    dx : ndarray, shape (n_x - 1,)
        Integration spacing between adjacent ``X`` samples.
    pair_i : ndarray, shape (n_pair,)
        First observable index for each pair.
    pair_j : ndarray, shape (n_pair,)
        Second observable index for each pair.
    pair_pref_ell : ndarray, shape (n_pair, n_ell)
        Pair/ell prefactor multiplied after numerical integration.
    out_pair_cl : ndarray, shape (n_pair, n_ell)
        Output buffer filled in-place with base pair spectra.

    Returns
    -------
    None
    """
    n_pair = pair_i.shape[0]
    n_ell = delta_obs_ell_x.shape[1]
    n_x = delta_obs_ell_x.shape[2]
    source_rows = source_ell_x.shape[0]

    for pair_idx in prange(n_pair):  # type: ignore[misc]
        i = pair_i[pair_idx]
        j = pair_j[pair_idx]
        for ell_idx in range(n_ell):
            src_l = 0 if source_rows == 1 else ell_idx
            integral = 0.0
            for x_idx in range(n_x - 1):
                y0 = (
                    delta_obs_ell_x[i, ell_idx, x_idx]
                    * delta_obs_ell_x[j, ell_idx, x_idx]
                    * source_ell_x[src_l, x_idx]
                )
                y1 = (
                    delta_obs_ell_x[i, ell_idx, x_idx + 1]
                    * delta_obs_ell_x[j, ell_idx, x_idx + 1]
                    * source_ell_x[src_l, x_idx + 1]
                )
                integral += 0.5 * (y0 + y1) * dx[x_idx]
            out_pair_cl[pair_idx, ell_idx] = pair_pref_ell[pair_idx, ell_idx] * integral


@njit(cache=True, parallel=True, fastmath=True)
def assemble_cl_matrix_with_bias(
    pair_cl_base: npt.NDArray,
    pair_i: npt.NDArray,
    pair_j: npt.NDArray,
    obs_bias: npt.NDArray,
    obs_has_bias: npt.NDArray,
    noise_diag: npt.NDArray,
    out_cl: npt.NDArray,
) -> None:
    """Assemble symmetric ``C_ell`` matrix with scalar bias and noise.

    Parameters
    ----------
    pair_cl_base : ndarray, shape (n_pair, n_ell)
        Base pair spectra without multiplicative observable bias factors.
    pair_i : ndarray, shape (n_pair,)
        First observable index for each pair.
    pair_j : ndarray, shape (n_pair,)
        Second observable index for each pair.
    obs_bias : ndarray, shape (n_obs,)
        Scalar bias amplitude per observable.
    obs_has_bias : ndarray of bool, shape (n_obs,)
        Whether each observable receives multiplicative bias.
    noise_diag : ndarray, shape (n_obs, n_ell)
        Diagonal noise contribution for each observable and ell.
    out_cl : ndarray, shape (n_ell, n_obs, n_obs)
        Output buffer filled in-place with symmetric full ``C_ell`` matrices.

    Returns
    -------
    None
    """
    n_ell, n_obs, _ = out_cl.shape
    n_pair = pair_i.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        for i in range(n_obs):
            for j in range(n_obs):
                out_cl[ell_idx, i, j] = 0.0

        for pair_idx in range(n_pair):
            i = pair_i[pair_idx]
            j = pair_j[pair_idx]
            val = pair_cl_base[pair_idx, ell_idx]

            if obs_has_bias[i]:
                val *= obs_bias[i]
            if obs_has_bias[j]:
                val *= obs_bias[j]

            out_cl[ell_idx, i, j] = val
            out_cl[ell_idx, j, i] = val

        for i in range(n_obs):
            out_cl[ell_idx, i, i] += noise_diag[i, ell_idx]


@njit(cache=True, parallel=True, fastmath=True)
def fill_dcl_dbias_all(
    pair_cl_base: npt.NDArray,
    pair_i: npt.NDArray,
    pair_j: npt.NDArray,
    obs_bias: npt.NDArray,
    obs_to_bias_param: npt.NDArray,
    out_dcl_dbias: npt.NDArray,
) -> None:
    """Fill analytic derivatives dC_ell/db for all bias parameters.

    Assumes scalar multiplicative bias model:
        C_ell^{ij} = b_i b_j C_base^{ij}
    where observables without bias have `obs_to_bias_param = -1`.

    Parameters
    ----------
    pair_cl_base : ndarray, shape (n_pair, n_ell)
        Base pair spectra without multiplicative bias factors.
    pair_i : ndarray, shape (n_pair,)
        First observable index for each pair.
    pair_j : ndarray, shape (n_pair,)
        Second observable index for each pair.
    obs_bias : ndarray, shape (n_obs,)
        Scalar bias amplitude per observable.
    obs_to_bias_param : ndarray, shape (n_obs,)
        Mapping from observable index to bias-parameter index. Use ``-1`` for
        observables without a free bias parameter.
    out_dcl_dbias : ndarray, shape (n_bias_params, n_ell, n_obs, n_obs)
        Output derivative tensor filled in-place.

    Returns
    -------
    None
    """
    n_bias_params, n_ell, n_obs, _ = out_dcl_dbias.shape
    n_pair = pair_i.shape[0]

    for p in prange(n_bias_params):  # type: ignore[misc]
        for ell_idx in range(n_ell):
            for i in range(n_obs):
                for j in range(n_obs):
                    out_dcl_dbias[p, ell_idx, i, j] = 0.0

    for pair_idx in prange(n_pair):  # type: ignore[misc]
        i = pair_i[pair_idx]
        j = pair_j[pair_idx]
        param_i = obs_to_bias_param[i]
        param_j = obs_to_bias_param[j]
        bi = obs_bias[i]
        bj = obs_bias[j]

        for ell_idx in range(n_ell):
            base = pair_cl_base[pair_idx, ell_idx]

            if i == j:
                if param_i >= 0:
                    deriv = 2.0 * bi * base
                    out_dcl_dbias[param_i, ell_idx, i, i] += deriv
                continue

            if param_i >= 0:
                deriv_i = bj * base
                out_dcl_dbias[param_i, ell_idx, i, j] += deriv_i
                out_dcl_dbias[param_i, ell_idx, j, i] += deriv_i

            if param_j >= 0:
                deriv_j = bi * base
                out_dcl_dbias[param_j, ell_idx, i, j] += deriv_j
                out_dcl_dbias[param_j, ell_idx, j, i] += deriv_j


@njit(cache=True, parallel=True, fastmath=False)
def fisher_masked(
    cl_ell_ij: npt.NDArray,
    dcl_p_ell_ij: npt.NDArray,
    ell_weight: npt.NDArray,
    active_obs_mask: npt.NDArray,
    out_fisher: npt.NDArray,
) -> None:
    """Compute Fisher matrix with per-ell active observable subsets.

    For each ell, only observables marked active in `active_obs_mask[ell]` are
    used when evaluating:

        Tr[C_ell^{-1} dC_ell/dtheta_i C_ell^{-1} dC_ell/dtheta_j]

    Parameters
    ----------
    cl_ell_ij : ndarray, shape (n_ell, n_obs, n_obs)
        Signal-plus-noise angular power matrix for each ell.
    dcl_p_ell_ij : ndarray, shape (n_params, n_ell, n_obs, n_obs)
        Derivatives of ``C_ell`` with respect to model parameters.
    ell_weight : ndarray, shape (n_ell,)
        Per-ell weight, typically ``f_sky * (2*ell + 1) / 2``.
    active_obs_mask : ndarray of bool, shape (n_ell, n_obs)
        Activity mask selecting observables that contribute at each ell.
    out_fisher : ndarray, shape (n_params, n_params)
        Output Fisher matrix filled in-place.

    Returns
    -------
    None
    """
    n_params = dcl_p_ell_ij.shape[0]
    n_ell, n_obs, _ = cl_ell_ij.shape
    fisher_ell = np.zeros((n_ell, n_params, n_params), dtype=np.float64)

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        n_active = 0
        for obs_idx in range(n_obs):
            if active_obs_mask[ell_idx, obs_idx]:
                n_active += 1

        if n_active == 0:
            continue

        active_idx = np.empty(n_active, dtype=np.int64)
        pos = 0
        for obs_idx in range(n_obs):
            if active_obs_mask[ell_idx, obs_idx]:
                active_idx[pos] = obs_idx
                pos += 1

        c_sub = np.empty((n_active, n_active), dtype=np.float64)
        for a in range(n_active):
            i = active_idx[a]
            for b in range(n_active):
                j = active_idx[b]
                c_sub[a, b] = cl_ell_ij[ell_idx, i, j]

        # Invert with Cholesky for numerical stability.
        l_factor = np.linalg.cholesky(c_sub)
        ident = np.eye(n_active, dtype=np.float64)
        tmp = np.linalg.solve(l_factor, ident)
        c_inv = np.linalg.solve(l_factor.T, tmp)

        a_mat = np.empty((n_params, n_active, n_active), dtype=np.float64)
        d_sub = np.empty((n_active, n_active), dtype=np.float64)
        for p in range(n_params):
            for a in range(n_active):
                i = active_idx[a]
                for b in range(n_active):
                    j = active_idx[b]
                    d_sub[a, b] = dcl_p_ell_ij[p, ell_idx, i, j]
            a_mat[p] = c_inv @ d_sub

        w = ell_weight[ell_idx]
        for p in range(n_params):
            for q in range(p, n_params):
                trace_term = 0.0
                for a in range(n_active):
                    for b in range(n_active):
                        trace_term += a_mat[p, a, b] * a_mat[q, b, a]
                fisher_val = w * trace_term
                fisher_ell[ell_idx, p, q] = fisher_val
                fisher_ell[ell_idx, q, p] = fisher_val

    for p in range(n_params):
        for q in range(n_params):
            out_fisher[p, q] = 0.0
            for ell_idx in range(n_ell):
                out_fisher[p, q] += fisher_ell[ell_idx, p, q]


def _default_bias_arrays(
    n_obs: int,
    obs_bias: npt.ArrayLike | None,
    obs_has_bias: npt.ArrayLike | None,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Normalize optional bias arrays to explicit typed vectors.

    Parameters
    ----------
    n_obs : int
        Number of observables.
    obs_bias : array_like or None
        Optional per-observable scalar bias values. If ``None``, defaults to
        ones.
    obs_has_bias : array_like or None
        Optional per-observable boolean mask indicating where scalar bias is
        applied. If ``None``, defaults to all ``False``.

    Returns
    -------
    tuple[ndarray, ndarray]
        ``(bias, has_bias)`` arrays with shapes ``(n_obs,)`` and dtypes
        ``float64`` and ``bool`` respectively.

    Raises
    ------
    ValueError
        If any provided array does not match shape ``(n_obs,)``.
    """
    bias = (
        np.ones(n_obs, dtype=np.float64)
        if obs_bias is None
        else np.asarray(obs_bias, dtype=np.float64)
    )
    has_bias = (
        np.zeros(n_obs, dtype=np.bool_)
        if obs_has_bias is None
        else np.asarray(obs_has_bias, dtype=np.bool_)
    )
    if bias.shape != (n_obs,):
        raise ValueError(f"obs_bias must have shape ({n_obs},), got {bias.shape}")
    if has_bias.shape != (n_obs,):
        raise ValueError(
            f"obs_has_bias must have shape ({n_obs},), got {has_bias.shape}"
        )
    return bias, has_bias


def compute_cl_matrix_fftlog_lowlevel(
    observables: list["Observable"],
    ells: npt.ArrayLike,
    k: npt.ArrayLike,
    include_noise: bool = True,
    obs_bias: npt.ArrayLike | None = None,
    obs_has_bias: npt.ArrayLike | None = None,
) -> LowLevelClResult:
    """Compute ``C_ell`` matrix through the FFTLog observable pipeline.

    Parameters
    ----------
    observables : list[Observable]
        Ordered observable list.
    ells : array_like, shape (n_ell,)
        Multipoles.
    k : array_like, shape (n_k,)
        Wavenumber grid used by ``Observable.compute_kernel``.
    include_noise : bool, default=True
        If ``True``, include each observable noise spectrum on the diagonal.
    obs_bias : array_like or None, optional
        Optional scalar bias per observable, shape ``(n_obs,)``.
    obs_has_bias : array_like or None, optional
        Optional boolean mask selecting observables that receive multiplicative
        bias, shape ``(n_obs,)``.

    Returns
    -------
    LowLevelClResult
        Result bundle containing full matrix and pair-level intermediates.

    Raises
    ------
    ValueError
        If ``observables`` is empty, or if observables do not share the same
        cosmology instance.
    """
    if not observables:
        raise ValueError("observables must not be empty")

    ells_arr = np.asarray(ells, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    n_obs = len(observables)
    n_ell = ells_arr.size
    n_k = k_arr.size

    delta_obs_ell_k = np.empty((n_obs, n_ell, n_k), dtype=np.float64)
    obs_pref_ell = np.empty((n_obs, n_ell), dtype=np.float64)
    noise_diag = np.zeros((n_obs, n_ell), dtype=np.float64)

    cosmology = observables[0].cosmology
    for idx, obs in enumerate(observables):
        delta_obs_ell_k[idx] = np.asarray(obs.compute_kernel(ells_arr, k_arr))
        obs_pref_ell[idx] = np.asarray(obs.ell_prefactor(ells_arr))
        if include_noise:
            noise_diag[idx] = np.asarray(obs.noise_spectrum(ells_arr))
        if obs.cosmology is not cosmology:
            raise ValueError("All observables must use the same cosmology instance")

    source_ell_k = np.asarray(cosmology.primordial_power_spectrum(k_arr))[None, :]
    dlogk = np.diff(np.log(k_arr))

    pair_i, pair_j = upper_triangle_pairs(n_obs)
    n_pair = pair_i.size
    pair_pref = np.empty((n_pair, n_ell), dtype=np.float64)
    for p in range(n_pair):
        i = int(pair_i[p])
        j = int(pair_j[p])
        pair_pref[p] = FOUR_PI * obs_pref_ell[i] * obs_pref_ell[j]

    pair_cl_base = np.empty((n_pair, n_ell), dtype=np.float64)
    integrate_pairs_trapz(
        delta_obs_ell_k,
        source_ell_k,
        dlogk,
        pair_i,
        pair_j,
        pair_pref,
        pair_cl_base,
    )

    bias, has_bias = _default_bias_arrays(n_obs, obs_bias, obs_has_bias)
    cl_matrix = np.empty((n_ell, n_obs, n_obs), dtype=np.float64)
    assemble_cl_matrix_with_bias(
        pair_cl_base,
        pair_i,
        pair_j,
        bias,
        has_bias,
        noise_diag,
        cl_matrix,
    )

    return LowLevelClResult(
        cl_matrix=cl_matrix, pair_cl_base=pair_cl_base, pair_i=pair_i, pair_j=pair_j
    )


def compute_cl_matrix_limber_lowlevel(
    observables: list["Observable"],
    ells: npt.ArrayLike,
    z_arr: npt.ArrayLike,
    include_noise: bool = True,
    obs_bias: npt.ArrayLike | None = None,
    obs_has_bias: npt.ArrayLike | None = None,
) -> LowLevelClResult:
    """Compute ``C_ell`` matrix through the Limber approximation pipeline.

    Parameters
    ----------
    observables : list[Observable]
        Ordered observable list.
    ells : array_like, shape (n_ell,)
        Multipoles.
    z_arr : array_like, shape (n_z,)
        Global redshift grid used to construct a shared chi integration grid.
    include_noise : bool, default=True
        If ``True``, include each observable noise spectrum on the diagonal.
    obs_bias : array_like or None, optional
        Optional scalar bias per observable, shape ``(n_obs,)``.
    obs_has_bias : array_like or None, optional
        Optional boolean mask selecting observables that receive multiplicative
        bias, shape ``(n_obs,)``.

    Returns
    -------
    LowLevelClResult
        Result bundle containing full matrix and pair-level intermediates.

    Raises
    ------
    ValueError
        If ``observables`` is empty, or if observables do not share the same
        cosmology instance.
    """
    if not observables:
        raise ValueError("observables must not be empty")

    ells_arr = np.asarray(ells, dtype=np.float64)
    z = np.asarray(z_arr, dtype=np.float64)
    n_obs = len(observables)
    n_ell = ells_arr.size

    cosmology = observables[0].cosmology
    chi = np.asarray(cosmology.comoving_radial_distance(z), dtype=np.float64)

    valid_mask = np.isfinite(chi) & np.isfinite(z)
    if not np.all(valid_mask):
        chi = chi[valid_mask]
        z = z[valid_mask]

    n_chi = chi.size
    delta_obs_ell_chi = np.empty((n_obs, n_ell, n_chi), dtype=np.float64)
    obs_pref_ell = np.empty((n_obs, n_ell), dtype=np.float64)
    noise_diag = np.zeros((n_obs, n_ell), dtype=np.float64)

    for idx, obs in enumerate(observables):
        delta_obs_ell_chi[idx] = np.asarray(obs.limber_integrand(z, ells_arr))
        obs_pref_ell[idx] = np.asarray(obs.ell_prefactor(ells_arr))
        if include_noise:
            noise_diag[idx] = np.asarray(obs.noise_spectrum(ells_arr))
        if obs.cosmology is not cosmology:
            raise ValueError("All observables must use the same cosmology instance")

    k_limber = (ells_arr[:, None] + 0.5) / chi[None, :]
    primordial = np.asarray(cosmology.primordial_power_spectrum(k_limber))
    source_ell_chi = primordial / (k_limber**3 / TWO_PI_SQUARED)
    source_ell_chi = source_ell_chi / chi[None, :] ** 2
    dchi = np.diff(chi)

    pair_i, pair_j = upper_triangle_pairs(n_obs)
    n_pair = pair_i.size
    pair_pref = np.empty((n_pair, n_ell), dtype=np.float64)
    for p in range(n_pair):
        i = int(pair_i[p])
        j = int(pair_j[p])
        pair_pref[p] = obs_pref_ell[i] * obs_pref_ell[j]

    pair_cl_base = np.empty((n_pair, n_ell), dtype=np.float64)
    integrate_pairs_trapz(
        delta_obs_ell_chi,
        source_ell_chi,
        dchi,
        pair_i,
        pair_j,
        pair_pref,
        pair_cl_base,
    )

    bias, has_bias = _default_bias_arrays(n_obs, obs_bias, obs_has_bias)
    cl_matrix = np.empty((n_ell, n_obs, n_obs), dtype=np.float64)
    assemble_cl_matrix_with_bias(
        pair_cl_base,
        pair_i,
        pair_j,
        bias,
        has_bias,
        noise_diag,
        cl_matrix,
    )

    return LowLevelClResult(
        cl_matrix=cl_matrix, pair_cl_base=pair_cl_base, pair_i=pair_i, pair_j=pair_j
    )


def compute_fisher_matrix_masked_lowlevel(
    cl_derivatives: npt.NDArray,
    cl_matrix: npt.NDArray,
    ells: npt.ArrayLike,
    obs_ell_min: npt.ArrayLike,
    obs_ell_max: npt.ArrayLike,
    f_sky: float = 1.0,
) -> npt.NDArray:
    """Compute Fisher matrix with per-observable ell cuts.

    Parameters
    ----------
    cl_derivatives : ndarray, shape (n_params, n_ell, n_obs, n_obs)
        Derivatives of ``C_ell`` with respect to model parameters.
    cl_matrix : ndarray, shape (n_ell, n_obs, n_obs)
        Signal-plus-noise angular power matrix for each ell.
    ells : array_like, shape (n_ell,)
        Multipoles.
    obs_ell_min : array_like, shape (n_obs,)
        Minimum valid ell per observable.
    obs_ell_max : array_like, shape (n_obs,)
        Maximum valid ell per observable.
    f_sky : float, default=1.0
        Sky fraction.

    Returns
    -------
    ndarray, shape (n_params, n_params)
        Fisher information matrix.

    Raises
    ------
    ValueError
        If input shapes are inconsistent.
    """
    ells_arr = np.asarray(ells, dtype=np.float64)
    obs_ell_min_arr = np.asarray(obs_ell_min, dtype=np.float64)
    obs_ell_max_arr = np.asarray(obs_ell_max, dtype=np.float64)

    n_ell, n_obs, _ = cl_matrix.shape
    if ells_arr.shape != (n_ell,):
        raise ValueError(f"ells must have shape ({n_ell},), got {ells_arr.shape}")
    if obs_ell_min_arr.shape != (n_obs,):
        raise ValueError(
            f"obs_ell_min must have shape ({n_obs},), got {obs_ell_min_arr.shape}"
        )
    if obs_ell_max_arr.shape != (n_obs,):
        raise ValueError(
            f"obs_ell_max must have shape ({n_obs},), got {obs_ell_max_arr.shape}"
        )

    active_mask = np.empty((n_ell, n_obs), dtype=np.bool_)
    build_active_obs_mask(ells_arr, obs_ell_min_arr, obs_ell_max_arr, active_mask)

    ell_weight = f_sky * (2.0 * ells_arr + 1.0) / 2.0
    n_params = cl_derivatives.shape[0]
    fisher = np.empty((n_params, n_params), dtype=np.float64)
    fisher_masked(cl_matrix, cl_derivatives, ell_weight, active_mask, fisher)
    return fisher

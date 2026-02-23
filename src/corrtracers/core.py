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
from numba import njit, prange, get_num_threads, get_thread_id

if TYPE_CHECKING:
    pass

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


@njit(cache=True, fastmath=False)
def _lensing_efficiency_trapz_1d(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
) -> npt.NDArray:
    """Compute lensing efficiency for a single 1D chi grid.

    For each lens position ``chi[i]``, integrates over all source positions
    ``chi[j] > chi[i]`` using the trapezoidal rule:

    .. math::

        q(\\chi_i) = \\int_{\\chi_i}^{\\chi_*} d\\chi'\\, n(\\chi')
                    \\frac{\\chi' - \\chi_i}{\\chi' \\chi_i}

    Parameters
    ----------
    chi : ndarray, shape (n,)
        Comoving distance grid in Mpc, assumed monotonically increasing.
    dn_dchi : ndarray, shape (n,)
        Normalized source distribution evaluated on ``chi``.

    Returns
    -------
    ndarray, shape (n,)
        Lensing efficiency ``q(chi[i])`` for each lens position.
    """
    n = chi.shape[0]
    result = np.empty(n)
    for i in range(n):
        chi_lens = chi[i]
        acc = 0.0
        if i + 1 < n:
            chi_src = chi[i + 1]
            f_prev = dn_dchi[i + 1] * (chi_src - chi_lens) / (chi_src * chi_lens)
            acc = 0.5 * f_prev * (chi[i + 1] - chi[i])
            for j in range(i + 2, n):
                chi_src = chi[j]
                f_j = dn_dchi[j] * (chi_src - chi_lens) / (chi_src * chi_lens)
                acc += 0.5 * (f_prev + f_j) * (chi[j] - chi[j - 1])
                f_prev = f_j
        result[i] = acc
    return result


@njit(cache=True, parallel=True, fastmath=False)
def _lensing_efficiency_trapz_2d(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
) -> npt.NDArray:
    """Compute lensing efficiency for a batch of 1D chi grids in parallel.

    Parameters
    ----------
    chi : ndarray, shape (n_batch, n)
        Each row is a comoving distance grid in Mpc, monotonically increasing.
    dn_dchi : ndarray, shape (n_batch, n)
        Normalized source distribution evaluated on each row of ``chi``.

    Returns
    -------
    ndarray, shape (n_batch, n)
        Lensing efficiency ``q(chi[b, i])`` for each batch and lens position.
    """
    n_batch = chi.shape[0]
    n = chi.shape[1]
    result = np.empty((n_batch, n))
    for b in prange(n_batch):  # type: ignore[misc]
        result[b] = _lensing_efficiency_trapz_1d(chi[b], dn_dchi[b])
    return result


def lensing_efficiency_trapz(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
) -> npt.NDArray:
    """Dispatch lensing efficiency computation based on the dimensionality of ``chi``.

    Calls :func:`_lensing_efficiency_trapz_1d` for a 1D grid or
    :func:`_lensing_efficiency_trapz_2d` for a batched 2D grid.

    Parameters
    ----------
    chi : ndarray, shape (n,) or (n_batch, n)
        Comoving distance grid(s) in Mpc, assumed monotonically increasing.
        When 2D, each row is an independent chi grid (e.g. one per ell).
    dn_dchi : ndarray, shape (n,) or (n_batch, n)
        Normalized source distribution evaluated on ``chi``.

    Returns
    -------
    ndarray, shape (n,) or (n_batch, n)
        Lensing efficiency ``q(chi[i])`` for each lens position.
    """
    if chi.ndim == 1:
        return _lensing_efficiency_trapz_1d(chi, dn_dchi)
    return _lensing_efficiency_trapz_2d(chi, dn_dchi)


@njit(cache=True, parallel=True, fastmath=False)
def integrate_over_k(
    integrand: npt.NDArray,
    ells: npt.NDArray,
    dlogk: float,
    out: npt.NDArray,
):
    """Integrate over logk for all ells using the trapezoidal rule."""
    n_ell = ells.shape[0]
    n_k = integrand.shape[1]
    for iell in prange(n_ell):  # type: ignore[misc]
        integral = 0.0
        for ik in range(n_k - 1):
            y0 = integrand[iell, ik]
            y1 = integrand[iell, ik + 1]
            integral += y0 + y1
        out[iell] = 0.5 * integral * dlogk


@njit(cache=True, fastmath=False)
def trapezoid_1d(
    y: npt.NDArray,
    dx: float,
) -> float:
    """Compute the trapezoidal integral of a 1D function.

    Parameters
    ----------
    y : ndarray, shape (n,)
        Function values.
    dx : float
        Spacing between adjacent x values.

    Returns
    -------
    float
        Trapezoidal integral.
    """
    n = y.shape[0]
    integral = 0.0
    for i in range(n - 1):
        integral += 0.5 * dx * (y[i] + y[i + 1])
    return integral


@njit(cache=True, fastmath=True)
def angular_cl_limber(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    ell: int,
    dlogk: float,
) -> float:
    n = k.shape[0]
    ai = source_1[0] * source_2[0] * pk[0] / k[0] ** 2
    out = 0.0
    for i in range(n - 1):
        aip1 = source_1[i + 1] * source_2[i + 1] * pk[i + 1] / k[i + 1] ** 2
        out += 0.5 * dlogk * (ai + aip1)
        ai = aip1

    out *= TWO_PI_SQUARED / (ell + 0.5)
    return out


@njit(cache=True, fastmath=True)
def angular_cl_fftlog(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    dlogk: float,
):
    n = k.shape[0]
    ai = source_1[0] * source_2[0] * pk[0]
    out = 0.0
    for i in range(n - 1):
        aip1 = source_1[i + 1] * source_2[i + 1] * pk[i + 1]
        out += 0.5 * dlogk * (ai + aip1)
        ai = aip1

    out *= FOUR_PI
    return out


@njit(cache=True, fastmath=True)
def angular_cl(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    ell: int,
    dlogk: float,
    use_limber_approximation: bool = True,
) -> float:
    if use_limber_approximation:
        return angular_cl_limber(source_1, source_2, pk, k, ell, dlogk)
    else:
        return angular_cl_fftlog(source_1, source_2, pk, k, dlogk)


@njit(cache=True, parallel=True, fastmath=True)
def integrate_source_term_pairs(
    sources: npt.NDArray[np.floating],
    pk: npt.NDArray[np.floating],
    k: npt.NDArray[np.floating],
    ells: npt.NDArray[np.integer],
    dlogk: float,
    out: npt.NDArray[np.floating],
    use_limber_approximation: bool = True,
) -> None:
    # sources has shape (n_ell, n_source, n_k)
    n_sources = sources.shape[1]
    n_ell = ells.shape[0]
    for iell in prange(n_ell):  # type: ignore[misc]
        ell = ells[iell]
        for i in range(n_sources):
            for j in range(i, n_sources):
                result = angular_cl(
                    sources[iell, i],
                    sources[iell, j],
                    pk,
                    k,
                    ell,
                    dlogk,
                    use_limber_approximation=use_limber_approximation,
                )
                out[iell, i, j] = result
                out[iell, j, i] = result


@njit(cache=True, parallel=True, fastmath=False)
def angular_cl_matrix(
    sources: npt.NDArray[np.floating],
    pk: npt.NDArray[np.floating],
    k: npt.NDArray[np.floating],
    ells: npt.NDArray[np.integer],
    ell_prefix: npt.NDArray[np.floating],
    dlogk: float,
    out: npt.NDArray[np.floating],
    use_limber_approximation: bool = True,
) -> None:
    n_sources = sources.shape[0]
    n_ell = ells.shape[0]
    for iell in prange(n_ell):  # type: ignore[misc]
        ell = ells[iell]
        for i in range(n_sources):
            pi = ell_prefix[iell, i]
            for j in range(i, n_sources):
                pj = ell_prefix[iell, j]
                result = angular_cl(
                    sources[iell, i],
                    sources[iell, j],
                    pk,
                    k,
                    ell,
                    dlogk,
                    use_limber_approximation=use_limber_approximation,
                )
                result *= pi * pj
                out[iell, i, j] = result
                out[iell, j, i] = result


@njit(cache=True, parallel=True, fastmath=False)
def angular_cl_matrix_bias_derivatives(
    sources: npt.NDArray[np.floating],
    derivatives: npt.NDArray[np.floating],
    derivative_indices: npt.NDArray[np.integer],
    pk: npt.NDArray[np.floating],
    k: npt.NDArray[np.floating],
    ells: npt.NDArray[np.integer],
    ell_prefix: npt.NDArray[np.floating],
    dlogk: float,
    out: npt.NDArray[np.floating],
    use_limber_approximation: bool = True,
) -> None:
    n_obs = sources.shape[0]
    n_ell = ells.shape[0]
    n_derivative_params = derivative_indices.shape[0]
    for iell in prange(n_ell):  # type: ignore[misc]
        ell = ells[iell]
        for iparam in range(n_derivative_params):
            ideriv = derivative_indices[iparam]
            pderiv = ell_prefix[iell, ideriv]
            for i in range(n_obs):
                pi = ell_prefix[iell, i]
                cl = angular_cl(
                    derivatives[iparam, iell],
                    sources[i, iell],
                    pk,
                    k,
                    ells[iell],
                    dlogk,
                    use_limber_approximation=use_limber_approximation,
                )
                if i == ideriv:
                    cl *= 2.0
                term = cl * pi * pderiv
                out[ell, ideriv, i, ideriv] = term
                out[ell, ideriv, ideriv, i] = term


@njit(cache=True, parallel=True, fastmath=False)
def assemble_cl_matrix_from_kernel_pairs(
    source_term_pairs: npt.NDArray[np.floating],
    kernel_to_obs: npt.NDArray[np.integer],
    obs_prefactor: npt.NDArray[np.floating],
    kernel_amplitude: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    """Assemble observable C_ell matrix from kernel-pair base spectra.

    Parameters
    ----------
    source_term_pairs : ndarray, shape (n_ell, n_kernel, n_kernel)
        Base spectra for kernel pairs. Should be symmetric in the last two axes.
    kernel_to_obs : ndarray, shape (n_kernel,)
        Mapping from kernel index to observable index.
    obs_prefactor : ndarray, shape (n_ell, n_obs)
        Observable ell prefactors.
    kernel_amplitude : ndarray, shape (n_kernel,)
        Fiducial scalar amplitude per kernel.
    out : ndarray, shape (n_ell, n_obs, n_obs)
        Output C_ell matrix (filled in-place).
    """
    n_kernel = kernel_to_obs.shape[0]
    n_ell = out.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        # Reset this ell block.
        out[ell_idx] = 0.0

        for ka in range(n_kernel):
            oi = int(kernel_to_obs[ka])
            for kb in range(ka, n_kernel):
                oj = int(kernel_to_obs[kb])
                pref = obs_prefactor[ell_idx, oi] * obs_prefactor[ell_idx, oj]
                val = (
                    source_term_pairs[ell_idx, ka, kb]
                    * kernel_amplitude[ka]
                    * kernel_amplitude[kb]
                    * pref
                )
                out[ell_idx, oi, oj] += val
                if oi != oj:
                    out[ell_idx, oj, oi] += val


@njit(cache=True, parallel=True, fastmath=False)
def assemble_dcl_matrix_from_kernel_pairs(
    pair_cl_base: npt.NDArray[np.floating],
    kernel_to_obs: npt.NDArray[np.integer],
    obs_prefactor: npt.NDArray[np.floating],
    kernel_amplitude: npt.NDArray[np.floating],
    dkernel_amplitude: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    """Assemble tracer-parameter derivatives from kernel-pair base spectra.

    Parameters
    ----------
    pair_cl_base : ndarray, shape (n_ell, n_kernel, n_kernel)
        Base spectra for kernel pairs. Should be symmetric in the last two axes.
    kernel_to_obs : ndarray, shape (n_kernel,)
        Mapping from kernel index to observable index.
    obs_prefactor : ndarray, shape (n_ell, n_obs)
        Observable ell prefactors.
    kernel_amplitude : ndarray, shape (n_kernel,)
        Fiducial scalar amplitude per kernel.
    dkernel_amplitude : ndarray, shape (n_param, n_kernel)
        Derivative of kernel amplitudes with respect to each parameter.
    out : ndarray, shape (n_param, n_ell, n_obs, n_obs)
        Output derivative matrix (filled in-place).
    """
    n_param = dkernel_amplitude.shape[0]
    n_kernel = kernel_to_obs.shape[0]
    n_ell = out.shape[1]

    for param_idx in prange(n_param):  # type: ignore[misc]
        # Reset this parameter block.
        for ell_idx in range(n_ell):
            # Reset this ell block.
            out[param_idx, ell_idx] = 0.0

        for ka in range(n_kernel):
            oi = int(kernel_to_obs[ka])
            for kb in range(ka, n_kernel):
                oj = int(kernel_to_obs[kb])
                dka = dkernel_amplitude[param_idx, ka]
                dkb = dkernel_amplitude[param_idx, kb]
                if dka == 0.0 and dkb == 0.0:
                    continue

                for ell_idx in range(n_ell):
                    pref = obs_prefactor[ell_idx, oi] * obs_prefactor[ell_idx, oj]
                    val = (
                        pair_cl_base[ell_idx, ka, kb]
                        * (dka * kernel_amplitude[kb] + kernel_amplitude[ka] * dkb)
                        * pref
                    )
                    out[param_idx, ell_idx, oi, oj] += val
                    if oi != oj:
                        out[param_idx, ell_idx, oj, oi] += val


def invert_cl_matrix(cl_matrix: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Invert C_ell matrix for each ell using Cholesky decomposition.

    Parameters
    ----------
    cl_matrix : ndarray, shape (n_ell, n_obs, n_obs)
        Signal-plus-noise angular power matrix for each ell.

    Returns
    -------
    ndarray, shape (n_ell, n_obs, n_obs)
        Inverse of the input C_ell matrix for each ell.
    """
    n = cl_matrix.shape[-1]
    cho = np.linalg.cholesky(cl_matrix)
    cho_inv = np.linalg.solve(cho, np.eye(n, dtype=np.float64))
    return np.swapaxes(cho_inv, -1, -2) @ cho_inv


@njit(cache=True, parallel=True, fastmath=True)
def add_noise_to_cl_matrix(
    cl_matrix: npt.NDArray[np.floating], noise: npt.NDArray[np.floating]
) -> None:
    """Add noise to the diagonal of the C_ell matrix in-place.

    Parameters
    ----------
    cl_matrix : ndarray, shape (n_ell, n_obs, n_obs)
        Signal-plus-noise angular power matrix for each ell, modified in-place.
    noise : ndarray, shape (n_ell, n_obs)
        Noise power spectrum for each observable and ell.

    Returns
    -------
    None
    """
    n_ell = cl_matrix.shape[0]
    n_obs = cl_matrix.shape[1]
    for iell in prange(n_ell):
        for iobs in range(n_obs):
            cl_matrix[iell, iobs, iobs] += noise[iell, iobs]


@njit(cache=True, parallel=True, fastmath=False)
def _fisher_matrix_trace(
    cl_inv: npt.NDArray[np.floating],
    cl_derivatives: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
    f_sky: float,
    out: npt.NDArray[np.floating],
) -> None:
    n_params = cl_derivatives.shape[0]
    n_ells = ells.shape[0]
    n_obs = cl_inv.shape[-1]

    # Per-thread accumulation buffer
    nt = get_num_threads()
    out_thr = np.zeros((nt, n_params, n_params), dtype=out.dtype)

    # Per-thread scratch buffer for M_i = C_inv @ dC_i — allocated once outside prange
    # to avoid heap allocations on every ell iteration inside the parallel loop
    M_buf = np.empty((nt, n_params, n_obs, n_obs), dtype=out.dtype)
    active_idx_buf = np.empty((nt, n_obs), dtype=np.int64)

    for iell in prange(n_ells):  # type: ignore[misc]
        tid = get_thread_id()
        ell = ells[iell]

        # Build active observable index list once for this ell.
        n_active = 0
        active_idx = active_idx_buf[tid]
        for r in range(n_obs):
            if ell_min_per_obs[r] <= ell <= ell_max_per_obs[r]:
                active_idx[n_active] = r
                n_active += 1

        if n_active == 0:
            continue

        M_tid = M_buf[tid]
        out_tid = out_thr[tid]
        Cinv = cl_inv[iell]
        weight = ells[iell] + 0.5

        # Compute M_i = Cinv @ dC_i into thread-local scratch without per-iteration allocation.
        # np.dot(..., out=...) is supported by Numba here (np.matmul(..., out=...) is not).
        for i in range(n_params):
            dCi = cl_derivatives[i, iell]
            np.dot(Cinv, dCi, out=M_tid[i])

        # Compute tr(M_i @ M_j) with active-obs gating; both M_i and M_j read from M_buf
        for i in range(n_params):
            for j in range(i, n_params):
                tr = 0.0
                for ar in range(n_active):
                    r = active_idx[ar]
                    for ac in range(n_active):
                        c = active_idx[ac]
                        tr += M_tid[i, r, c] * M_tid[j, c, r]

                val = tr * weight
                out_tid[i, j] += val
                if j != i:
                    out_tid[j, i] += val

    # final reduction over threads
    out[:] = 0.0
    for t in range(nt):
        out += out_thr[t]

    out *= f_sky


def fisher_matrix(
    cl_matrix: npt.NDArray[np.floating],
    cl_derivatives: npt.NDArray[np.floating],
    ells: npt.NDArray[np.floating],
    ell_min_per_obs: npt.NDArray[np.floating],
    ell_max_per_obs: npt.NDArray[np.floating],
    f_sky: float,
    out: npt.NDArray[np.floating],
) -> None:
    cl_inv = invert_cl_matrix(cl_matrix)
    _fisher_matrix_trace(
        cl_inv, cl_derivatives, ells, ell_min_per_obs, ell_max_per_obs, f_sky, out
    )

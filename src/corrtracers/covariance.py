from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt
from numba import njit, prange


def cl_pair_indices(n_obs: int) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Return canonical upper-triangular observable-pair indices."""
    return np.triu_indices(n_obs)


def _n_obs_from_n_cls(n_cls: int) -> int:
    """Infer the observable count from a triangular spectrum-vector length."""
    n_obs = int((np.sqrt(8 * n_cls + 1) - 1) / 2)
    if n_obs * (n_obs + 1) // 2 != n_cls:
        raise ValueError(f"Last axis length {n_cls} is not triangular.")
    return n_obs


def cl_matrix_to_vector(cl_matrix: npt.NDArray) -> npt.NDArray:
    """Extract unique spectra from the upper triangle of a C_ell matrix."""
    if cl_matrix.ndim < 2 or cl_matrix.shape[-2] != cl_matrix.shape[-1]:
        raise ValueError("cl_matrix must be square in its last two axes.")
    pair_i, pair_j = cl_pair_indices(cl_matrix.shape[-1])
    return cl_matrix[..., pair_i, pair_j]


def cl_vector_to_matrix(cl_vector: npt.NDArray) -> npt.NDArray:
    """Expand a canonical unique-spectrum vector into a symmetric matrix."""
    n_obs = _n_obs_from_n_cls(cl_vector.shape[-1])
    pair_i, pair_j = cl_pair_indices(n_obs)
    out = np.empty((*cl_vector.shape[:-1], n_obs, n_obs), dtype=cl_vector.dtype)
    out[..., pair_i, pair_j] = cl_vector
    out[..., pair_j, pair_i] = cl_vector
    return out


def cl_mask_from_pairs(
    n_obs: int, pairs: Sequence[tuple[int, int]]
) -> npt.NDArray[np.bool_]:
    """Build a canonical spectrum-vector mask from unordered observable pairs."""
    matrix_mask = np.zeros((n_obs, n_obs), dtype=np.bool_)
    for i, j in pairs:
        if not (0 <= i < n_obs and 0 <= j < n_obs):
            raise ValueError(f"Observable pair {(i, j)} is out of bounds for {n_obs=}.")
        matrix_mask[min(i, j), max(i, j)] = True
    pair_i, pair_j = cl_pair_indices(n_obs)
    return matrix_mask[pair_i, pair_j]


def cl_pairs_from_mask(
    n_obs: int, cl_mask: npt.NDArray[np.bool_]
) -> tuple[tuple[int, int], ...]:
    """Return canonical observable pairs selected by a spectrum-vector mask."""
    pair_i, pair_j = cl_pair_indices(n_obs)
    mask = np.asarray(cl_mask, dtype=np.bool_)
    if mask.shape != pair_i.shape:
        raise ValueError(f"cl_mask must have shape {pair_i.shape}, got {mask.shape}.")
    return tuple(
        (int(i), int(j)) for i, j in zip(pair_i[mask], pair_j[mask], strict=True)
    )


def _pair_lookup_matrix(n_obs: int) -> npt.NDArray[np.int64]:
    pair_i, pair_j = cl_pair_indices(n_obs)
    lookup = np.empty((n_obs, n_obs), dtype=np.int64)
    indices = np.arange(pair_i.size, dtype=np.int64)
    lookup[pair_i, pair_j] = indices
    lookup[pair_j, pair_i] = indices
    return lookup


@njit(cache=True, parallel=True, fastmath=True)
def _compute_cl_vector_covariance_numba(
    cl_vector: npt.NDArray,
    ells: npt.NDArray,
    pair_i: npt.NDArray,
    pair_j: npt.NDArray,
    pair_lookup: npt.NDArray,
    out: npt.NDArray,
) -> None:
    n_ell, n_cls = cl_vector.shape
    for ell_idx in prange(n_ell):  # type: ignore[misc]
        prefactor = 1.0 / (2.0 * ells[ell_idx] + 1.0)
        cl = cl_vector[ell_idx]
        for a in range(n_cls):
            i = pair_i[a]
            j = pair_j[a]
            for b in range(a, n_cls):
                ip = pair_i[b]
                jp = pair_j[b]
                value = prefactor * (
                    cl[pair_lookup[i, ip]] * cl[pair_lookup[j, jp]]
                    + cl[pair_lookup[i, jp]] * cl[pair_lookup[j, ip]]
                )
                out[ell_idx, a, b] = value
                out[ell_idx, b, a] = value


def cl_vector_covariance(
    full_cl_vector: npt.NDArray,
    ells: npt.NDArray,
) -> npt.NDArray[np.float64]:
    """Compute full-sky Gaussian covariance of all canonical unique spectra."""
    if full_cl_vector.ndim != 2:
        raise ValueError("full_cl_vector must have shape (n_ell, n_cls).")
    if ells.ndim != 1 or full_cl_vector.shape[0] != ells.shape[0]:
        raise ValueError("full_cl_vector and ells must have matching ell axes.")

    n_obs = _n_obs_from_n_cls(full_cl_vector.shape[1])
    pair_i, pair_j = cl_pair_indices(n_obs)
    out = np.empty(
        (full_cl_vector.shape[0], full_cl_vector.shape[1], full_cl_vector.shape[1]),
        dtype=np.float64,
    )
    _compute_cl_vector_covariance_numba(
        np.asarray(full_cl_vector, dtype=np.float64),
        np.asarray(ells, dtype=np.float64),
        pair_i,
        pair_j,
        _pair_lookup_matrix(n_obs),
        out,
    )
    return out


@njit(cache=True, parallel=True, fastmath=True)
def _compute_cl_matrix_covariance_full_numba(
    gamma_matrix: npt.NDArray,
    ells: npt.NDArray,
    f_sky_per_observable: npt.NDArray,
    out: npt.NDArray,
) -> None:
    n_ell, n_obs, _ = gamma_matrix.shape
    for ell_idx in prange(n_ell):  # type: ignore[misc]
        ell_pref = 1.0 / (2.0 * ells[ell_idx] + 1.0)
        g = gamma_matrix[ell_idx]
        out_e = out[ell_idx]
        for i in range(n_obs):
            for j in range(i, n_obs):
                f_sky_ij = min(f_sky_per_observable[i], f_sky_per_observable[j])
                for ip in range(n_obs):
                    f_sky_ijip = min(f_sky_ij, f_sky_per_observable[ip])
                    for jp in range(ip, n_obs):
                        f_sky_min = min(f_sky_ijip, f_sky_per_observable[jp])
                        cij_ipjp = (ell_pref / f_sky_min) * (
                            g[i, ip] * g[j, jp] + g[i, jp] * g[ip, j]
                        )

                        # Symmetry: Cov(i,j,ip,jp) = Cov(j,i,ip,jp)
                        #           = Cov(i,j,jp,ip) = Cov(j,i,jp,ip)
                        out_e[i, j, ip, jp] = cij_ipjp
                        out_e[j, i, ip, jp] = cij_ipjp
                        out_e[i, j, jp, ip] = cij_ipjp
                        out_e[j, i, jp, ip] = cij_ipjp


def cl_matrix_covariance(
    cl_matrix: npt.NDArray,
    ells: npt.NDArray,
    f_sky_per_observable: npt.ArrayLike,
    backend: Literal["numba", "numpy"] = "numba",
) -> npt.NDArray:
    r"""Compute Gaussian covariance for a full C_ell matrix.

    The per-ell covariance is:

    .. math::
        \mathrm{Cov}[C_\ell^{ij}, C_\ell^{i'j'}]
        = \frac{1}{(2\ell+1)\min(f_{\mathrm{sky}}^i, f_{\mathrm{sky}}^j,
          f_{\mathrm{sky}}^{i'}, f_{\mathrm{sky}}^{j'})}
          \left(\Gamma_\ell^{ii'}\Gamma_\ell^{jj'}
          + \Gamma_\ell^{ij'}\Gamma_\ell^{i'j}\right)

    where ``cl_matrix`` contains :math:`\Gamma_\ell` (signal + noise).

    Parameters
    ----------
    cl_matrix : npt.NDArray
        Symmetric signal+noise matrix :math:`\Gamma_\ell`, shape
        ``(n_ell, n_obs, n_obs)``.
    ells : npt.NDArray
        Multipole values, shape ``(n_ell,)``.
    f_sky_per_observable : npt.ArrayLike
        Per-observable sky fractions, shape ``(n_obs,)``. The covariance for a
        given ``(i, j, i', j')`` entry uses the minimum sky fraction across
        those four observables.
    backend : {"numba", "numpy"}, optional
        Computation backend. ``"numba"`` computes in-place with loop kernels
        and avoids large temporary arrays. ``"numpy"`` uses vectorized
        contractions.

    Returns
    -------
    npt.NDArray
        Full covariance tensor with shape ``(n_ell, n_obs, n_obs, n_obs, n_obs)``.

    References
    ----------
    - See Eq. (3.22) of https://arxiv.org/pdf/2301.08381.
    """
    if cl_matrix.ndim != 3:
        raise ValueError(
            f"cl_matrix must have shape (n_ell, n_obs, n_obs), got ndim={cl_matrix.ndim}"
        )
    if ells.ndim != 1:
        raise ValueError(f"ells must be 1D, got ndim={ells.ndim}")
    if backend not in {"numba", "numpy"}:
        raise ValueError(f"backend must be 'numba' or 'numpy', got {backend!r}")

    n_ell, n_obs_i, n_obs_j = cl_matrix.shape
    if n_obs_i != n_obs_j:
        raise ValueError(
            f"cl_matrix must be square in last two axes, got {cl_matrix.shape}"
        )
    if n_ell != ells.shape[0]:
        raise ValueError(
            f"cl_matrix and ells are inconsistent: {n_ell} vs {ells.shape[0]}"
        )

    f_sky_arr = np.asarray(f_sky_per_observable, dtype=np.float64)
    if f_sky_arr.shape != (n_obs_i,):
        raise ValueError(
            "f_sky_per_observable must have shape (n_obs,). "
            f"Expected {(n_obs_i,)}, got {f_sky_arr.shape}."
        )

    if not np.all(np.isfinite(f_sky_arr)):
        raise ValueError("f_sky_per_observable must contain only finite values.")
    if np.any(f_sky_arr <= 0):
        raise ValueError("f_sky_per_observable must contain values > 0.")

    if backend == "numba":
        cov = np.empty((n_ell, n_obs_i, n_obs_i, n_obs_i, n_obs_i), dtype=np.float64)
        _compute_cl_matrix_covariance_full_numba(cl_matrix, ells, f_sky_arr, cov)
        return cov

    term_1 = np.einsum("eia,ejb->eijab", cl_matrix, cl_matrix, optimize=True)
    term_2 = np.einsum("eib,eaj->eijab", cl_matrix, cl_matrix, optimize=True)
    f_sky_min = np.minimum(
        np.minimum(f_sky_arr[:, None, None, None], f_sky_arr[None, :, None, None]),
        np.minimum(f_sky_arr[None, None, :, None], f_sky_arr[None, None, None, :]),
    )
    pref = (1.0 / (2.0 * ells + 1.0))[:, None, None, None, None] / f_sky_min[
        None, :, :, :, :
    ]
    return pref * (term_1 + term_2)

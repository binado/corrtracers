from typing import Literal

import numpy as np
import numpy.typing as npt
from numba import njit, prange


@njit(cache=True, parallel=True, fastmath=True)
def _compute_cl_matrix_covariance_full_numba(
    gamma_matrix: npt.NDArray,
    ells: npt.NDArray,
    f_sky_per_observable: npt.NDArray,
    out: npt.NDArray,
) -> None:
    n_ell, n_obs, _ = gamma_matrix.shape
    for ell_idx in prange(n_ell):  # type: ignore[misc]
        ell_pref = 2.0 / (2.0 * ells[ell_idx] + 1.0)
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
        = \frac{2}{(2\ell+1)\min(f_{\mathrm{sky}}^i, f_{\mathrm{sky}}^j,
          f_{\mathrm{sky}}^{i'}, f_{\mathrm{sky}}^{j'})}
          \left(\Gamma_\ell^{ii'}\Gamma_\ell^{jj'}
          + \Gamma_\ell^{ij'}\Gamma_\ell^{i'j}\right)

    where ``gamma_matrix`` contains :math:`\Gamma_\ell` (signal + noise).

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
            f"gamma_matrix must have shape (n_ell, n_obs, n_obs), got ndim={cl_matrix.ndim}"
        )
    if ells.ndim != 1:
        raise ValueError(f"ells must be 1D, got ndim={ells.ndim}")
    if backend not in {"numba", "numpy"}:
        raise ValueError(f"backend must be 'numba' or 'numpy', got {backend!r}")

    n_ell, n_obs_i, n_obs_j = cl_matrix.shape
    if n_obs_i != n_obs_j:
        raise ValueError(
            f"gamma_matrix must be square in last two axes, got {cl_matrix.shape}"
        )
    if n_ell != ells.shape[0]:
        raise ValueError(
            f"gamma_matrix and ells are inconsistent: {n_ell} vs {ells.shape[0]}"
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
    pref = (2.0 / (2.0 * ells + 1.0))[:, None, None, None, None] / f_sky_min[
        None, :, :, :, :
    ]
    return pref * (term_1 + term_2)

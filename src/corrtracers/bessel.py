from concurrent.futures import ThreadPoolExecutor
from multiprocessing import cpu_count
from typing import Callable, Optional, Tuple

import numpy as np
import numpy.typing as npt
from scipy.integrate import simpson
from scipy.special import spherical_jn


def los_integrand(
    x: npt.ArrayLike,
    k: npt.NDArray,
    ells: npt.ArrayLike,
    source_function: Callable,
    derivative: bool,
):
    """
    Integrand: source_function(x/k, k) * j_ell(x)

    Returns array of shape (n_ell, n_k, n_x) for x array of shape (n_x,).
    """
    # x can be scalar or array of shape (n_x,) from quad_vec
    x = np.atleast_1d(x)
    n_x = len(x)
    ells = np.atleast_1d(ells)

    # Compute x/k for all combinations: shape (n_k, n_x)
    x_over_k = x[None, :] / k[:, None]  # (1, n_x) / (n_k, 1) -> (n_k, n_x)

    # Evaluate source function: should return shape (n_k, n_x)
    source = source_function(x_over_k, k)  # shape (n_k, n_x)

    # Compute Bessel functions for all ells and x values
    # ells[:, None] creates shape (n_ell, 1), x has shape (n_x,)
    bessel = spherical_jn(
        ells[:, None], x[None, :], derivative=derivative
    )  # shape (n_ell, n_x)

    # Broadcast: (n_ell, 1, n_x) * (1, n_k, n_x) -> (n_ell, n_k, n_x)
    result = bessel[:, None, :] * source[None, :, :]

    # If x was scalar, squeeze the last dimension
    if n_x == 1:
        result = result.squeeze(-1)
    if ells.shape[0] == 1:
        result = result.squeeze(0)

    return result


def los_integral(
    source_function: Callable,
    k: npt.NDArray,
    ells: npt.NDArray,
    bounds: Tuple[float, float],
    derivative: bool = False,
    n: int = 1024,
) -> npt.NDArray:
    """
    Compute the line-of-sight integral for multiple k and ell values.

    Calculates: (1/k) * ∫_{bounds[0]}^{bounds[1]} source_function(x/k, k) * j_ell(x) dx

    Uses x = k*chi as integration variable to reduce Bessel function evaluations.

    Parameters
    ----------
    source_function : Callable
        Function with signature f(x_over_k, k) where:
        - x_over_k has shape (n_k, n_x) containing chi = x/k values
        - k has shape (n_k,) containing wavenumber values
        Returns source term with shape (n_k, n_x).
    k : npt.NDArray
        Array of wavenumber values, shape (n_k,)
    ells : npt.NDArray
        Array of multipole values, shape (n_ell,)
    bounds : Tuple[float, float]
        Integration bounds (x_min, x_max) where x = k*chi
    derivative : bool, optional
        If True, use derivative of spherical Bessel functions, by default False
    n : int, optional
        Order of Gaussian quadrature (number of sample points), by default 5

    Returns
    -------
    npt.NDArray
        Integrated result with shape (n_ell, n_k)
    """
    k = np.atleast_1d(k)
    ells = np.atleast_1d(ells)

    def integrand(x, ell):
        return los_integrand(x, k, ell, source_function, derivative)

    # Integrate using fixed_quad with Gaussian quadrature
    out_shape = (len(ells), len(k))
    integral = np.zeros(out_shape)
    for i, ell in enumerate(ells):
        diff = ell + 0.5 - bounds[0]
        if diff > 0:
            # Start a little before the bessel function peak
            lower_bound = bounds[0] + 0.8 * diff
            # High res integration
            x = np.linspace(lower_bound, bounds[1], n)
            res = simpson(integrand(x, ell), x)
            # res = fixed_quad(integrand, lower_bound, bounds[1], n=n, args=(ell,))[0]
            integral[i, ...] += res
            x = np.linspace(bounds[0], lower_bound, 128)
            res = simpson(integrand(x, ell), x)
            integral[i, ...] += res
            # integral[i, ...] += fixed_quad(
            #     integrand, bounds[0], lower_bound, n=10, args=(ell,)
            # )[0]
        else:
            x = np.linspace(bounds[0], bounds[1], n)
            integral[i, ...] += simpson(integrand(x, ell), x)
            # integral[i, ...] += fixed_quad(
            #     integrand, bounds[0], bounds[1], n=n, args=(ell,)
            # )[0]

    # Multiply by 1/k: shape (n_ell, n_k) / (n_k,) -> (n_ell, n_k)
    result = integral / k

    return result


def spherical_bessel(
    ells: npt.NDArray,
    kchi: Optional[npt.NDArray] = None,
    k: Optional[npt.NDArray] = None,
    chi: Optional[npt.NDArray] = None,
    derivative: bool = False,
    num_threads: int = 1,
) -> npt.NDArray:
    if kchi is None:
        if k is None or chi is None:
            raise ValueError("kchi, k, and chi cannot all be None")
        kchi = np.outer(k, chi)

    if num_threads == 1:
        # Single-threaded computation
        ell_slice = tuple([slice(None)] + [None] * kchi.ndim)
        return spherical_jn(ells[ell_slice], kchi, derivative=derivative)
    else:
        # Chunked parallel computation
        return _spherical_bessel_chunked(
            ells, kchi, derivative=derivative, num_threads=num_threads
        )


def _spherical_bessel_chunked(
    ells: npt.NDArray,
    kchi: npt.NDArray,
    derivative: bool = False,
    num_threads: Optional[int] = None,
) -> npt.NDArray:
    if num_threads is None:
        num_threads = cpu_count()

    # Split ells into chunks using array_split
    ell_chunks = np.array_split(ells, num_threads)

    def compute_chunk(ell_chunk):
        if len(ell_chunk) == 0:
            return np.empty((0, *kchi.shape))

        ell_slice = tuple([slice(None)] + [None] * kchi.ndim)
        return spherical_jn(ell_chunk[ell_slice], kchi, derivative=derivative)

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        chunk_results = list(executor.map(compute_chunk, ell_chunks))

    # Filter out empty results and concatenate
    non_empty_results = [result for result in chunk_results if result.size > 0]
    return np.concatenate(non_empty_results, axis=0)


def _spherical_bessel_julia():
    pass

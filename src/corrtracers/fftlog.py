"""FFTLog utilities for computing radial integrals with spherical Bessel functions."""

from __future__ import annotations

import fftloggin
import numpy as np
import numpy.typing as npt
import scipy.interpolate
from fftloggin.kernels import SphericalBesselJKernel


def create_fftlog_and_grid(
    chi: npt.NDArray,
    ells: npt.NDArray,
    n: int,
    bias: npt.ArrayLike,
    lowring: bool,
    derivative_order: int = 0,
    padding_nfolds: int = 1,
) -> tuple[fftloggin.FFTLog, fftloggin.Grid, npt.NDArray]:
    """
    Create FFTLog instance and grid for computing radial integrals.

    Parameters
    ----------
    chi : npt.NDArray
        Comoving distance array.
    ells : npt.NDArray
        Multipole moments array.
    n : int
        Number of points for FFTLog grid.
    bias : array_like
        FFTLog bias parameter.
    lowring : bool
        Whether to use low-ringing condition.
    derivative_order : int, optional
        Order of derivative of spherical Bessel function, by default 0.
        Must be >= 0. Set to 0 for standard :math:`j_\\ell(x)`, 1 for :math:`j'_\\ell(x)`, etc.
    padding_nfolds : int, optional
        Number of folds for padding, by default 1.

    Returns
    -------
    tuple
        FFTLog instance, Grid instance, and mask array.
    """
    if derivative_order < 0:
        raise ValueError(f"derivative_order must be >= 0, got {derivative_order}")

    # Starting by computing the geometric center of the chi array
    chi_center = np.sqrt(chi[..., 0] * chi[..., -1])
    # Compute log-spacing for input chi array used in FFTLog
    dlog = np.log(chi[..., -1] / chi[..., 0]) / (n - 1)
    dlog *= padding_nfolds
    # Create log-spaced array
    _i = np.arange(n)
    _ic = (n - 1) / 2
    chi_fftlog = chi_center * np.exp((_i - _ic) * dlog)
    ells_batched = ells.reshape(-1, 1) if ells.ndim == 1 else ells
    # centralize kr around the peak of the Bessel function, kr = ell + 1/2
    kr = ells_batched + 0.5
    kernel = SphericalBesselJKernel(ells_batched)
    if derivative_order > 0:
        kernel = kernel.derive(derivative_order)
    fftlog = fftloggin.FFTLog(kernel, n, dlog, bias, lowring=lowring, kr=kr)
    grid = fftlog.create_grid(r=chi_fftlog)
    # Create masks by comparing log-spaced grid to original array
    mask = (grid.r >= chi[..., 0]) & (grid.r <= chi[..., -1])
    return fftlog, grid, mask[..., ::-1]


def radial_integral(
    fftlog: fftloggin.FFTLog,
    grid: fftloggin.Grid,
    chi: npt.NDArray,
    integrand: npt.NDArray,
    num_workers: int = 1,
    **kwargs,
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Compute radial integral using FFTLog.

    Parameters
    ----------
    fftlog : fftloggin.FFTLog
        FFTLog instance.
    grid : fftloggin.Grid
        Grid instance.
    chi : npt.NDArray
        Comoving distance array.
    integrand : npt.NDArray
        Integrand array to be integrated.
    num_workers : int, optional
        Number of workers for parallel computation of FFT, by default -1.
    **kwargs
        Additional arguments passed to CubicSpline interpolation.

    Returns
    -------
    tuple
        Interpolated integrand on grid and computed kernel.
    """
    extrapolate = kwargs.pop("extrapolate", False)
    integrand_interpolated = scipy.interpolate.CubicSpline(
        chi, integrand, axis=-1, extrapolate=extrapolate, **kwargs
    )(grid.r)
    if not extrapolate:
        integrand_interpolated = np.nan_to_num(integrand_interpolated)
    kernel = fftlog.forward(integrand_interpolated, workers=num_workers) / grid.k
    return integrand_interpolated, kernel

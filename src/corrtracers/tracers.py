from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pyccl as ccl

from corrtracers.bessel import spherical_bessel

SPEED_OF_LIGHT = 1e-3 * ccl.physical_constants.CLIGHT  # in km/s


@dataclass
class TracerInfo:
    tracer: ccl.Tracer
    name: str
    symbol: str


def create_peculiar_velocity_tracer(
    cosmo: ccl.Cosmology,
    z_arr: npt.NDArray[np.floating],
    nz_arr: npt.NDArray[np.floating],
    alpha: float = 0.2,
) -> ccl.Tracer:
    """
    Initialize peculiar velocity tracer.

    Implements the kernel from Eq. 3.8-3.9 of Giani et al. (2023) for
    radial peculiar velocity measurements.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        CCL cosmology object
    z_arr : array_like
        Redshift array
    nz_arr : array_like
        Number density array (dn/dz)
    alpha : float, optional
        Velocity uncertainty scaling factor, by default 0.2

    Returns
    -------
    ccl.tracer.Tracer
        Peculiar velocity tracer

    Notes
    -----
    The window function W_u(chi) implements:
    W_u = H * f * a * dn/dchi
    where H is Hubble parameter, f is growth rate, a is scale factor
    """
    # Compute comoving distances
    a_arr = 1.0 / (1.0 + z_arr)
    chi_arr = ccl.comoving_radial_distance(cosmo, a_arr)

    # Compute cosmological quantities
    H_arr = (
        ccl.h_over_h0(cosmo, a_arr) * cosmo["h"] * 100.0 / SPEED_OF_LIGHT
    )  # Mpcˆ{-1}

    # Convert dn/dz to dn/dchi
    dz_dchi = H_arr
    dn_dchi = nz_arr * dz_dchi

    # Normalize dn/dchi
    dn_dchi_norm = np.trapezoid(dn_dchi, x=chi_arr)
    if dn_dchi_norm > 0:
        dn_dchi /= dn_dchi_norm

    # Compute window function: W_u = H * f * a * dn/dchi
    # W_u = H_arr * f_arr * a_arr * dn_dchi
    W_u = dn_dchi

    # Compute a-dependent transfer function (D(a))
    # Flip a to be monotonically increasing
    a_arr = a_arr[::-1]
    d_arr = ccl.growth_factor(cosmo, a_arr)
    f_arr = ccl.growth_rate(cosmo, a_arr)
    ta_arr = d_arr * H_arr[::-1] * f_arr * a_arr

    # Compute k-dependent transfer function (1 / k)
    # Since this is analytic, we create a dense array
    nz = z_arr.shape[0]
    nk = 10 * nz
    k_arr = np.logspace(-5, 2, nk, base=10)
    tk_arr = 1.0 / k_arr
    lk_arr = np.log(k_arr)

    # Create CCL tracer with derivative kernel (for radial velocities)
    tracer = ccl.Tracer()
    # Note: der_bessel=1 uses the derivative of spherical Bessel functions
    tracer.add_tracer(
        cosmo,
        kernel=(chi_arr, W_u),
        transfer_a=(a_arr, ta_arr),
        transfer_k=(lk_arr, tk_arr),
        der_bessel=1,
    )
    return tracer


def create_galaxy_tracer(
    cosmo: ccl.Cosmology,
    z_arr: npt.NDArray[np.floating],
    nz_arr: npt.NDArray[np.floating],
    bias: npt.ArrayLike = 1.0,
    has_rsd: bool = False,
) -> ccl.NzTracer:
    """
    Create standard galaxy number counts tracer.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        Cosmology object
    z_arr : array_like
        Redshift array
    nz_arr : array_like
        Number density array (dn/dz), normalized
    bias : float or array_like, optional
        Galaxy bias, by default 1.0
    has_rsd : bool, optional
        Include redshift space distortions, by default False

    Returns
    -------
    ccl.NumberCountsTracer
        Galaxy clustering tracer
    """
    z_arr = np.asarray(z_arr)
    nz_arr = np.asarray(nz_arr)

    # Normalize n(z)
    nz_norm = np.trapezoid(nz_arr, z_arr)
    if nz_norm > 0:
        nz_arr = nz_arr / nz_norm

    # Handle bias array
    bias_arr = np.asarray(bias)
    if np.ndim(bias) == 0:
        bias_arr = bias_arr * np.ones_like(z_arr)

    return ccl.NumberCountsTracer(
        cosmo, has_rsd=has_rsd, dndz=(z_arr, nz_arr), bias=(z_arr, bias_arr)
    )


def create_binary_black_hole_tracer(
    cosmo: ccl.Cosmology,
    z_arr: npt.NDArray[np.floating],
    dl_arr: npt.NDArray[np.floating],
    ndl_arr: npt.NDArray[np.floating],
    bias: npt.ArrayLike = 1.0,
):
    """
    Create binary black hole number counts tracer.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        Cosmology object
    z_arr : array_like
        Redshift array
    ndl_arr : array_like
        Number density array (dn/dz), normalized
    bias : float or array_like, optional
        Binary black hole bias, by default 1.0

    Returns
    -------
    ccl.NumberCountsTracer
        Binary black hole clustering tracer
    """
    z_arr = np.asarray(z_arr)
    a_arr = 1.0 / (1.0 + z_arr)
    dl_of_z_arr = ccl.luminosity_distance(cosmo, a_arr)
    ndl_of_z_arr = np.interp(dl_of_z_arr, dl_arr, ndl_arr)

    # Compute dn/dz = dn/dl * dl/dz
    # dl = (1 + z) * chi(z)
    # dl/dz = chi(z) + (1 + z) * dchi/dz
    # dchi/dz here holds only for a flat cosmology

    chi_arr = ccl.comoving_radial_distance(cosmo, a_arr)
    H_arr = (
        ccl.h_over_h0(cosmo, a_arr) * cosmo["h"] * 100.0 / SPEED_OF_LIGHT
    )  # Mpcˆ{-1}
    dchi_dz = 1 / H_arr
    dl_dz = chi_arr + (1 + z_arr) * dchi_dz
    nz_arr = ndl_of_z_arr * dl_dz

    # Normalize n(z)
    nz_norm = np.trapezoid(nz_arr, z_arr)
    if nz_norm > 0:
        nz_arr = nz_arr / nz_norm

    # Handle bias array
    bias_arr = np.asarray(bias)
    if np.ndim(bias) == 0:
        bias_arr = bias_arr * np.ones_like(z_arr)

    return ccl.NumberCountsTracer(
        cosmo, has_rsd=False, dndz=(z_arr, nz_arr), bias=(z_arr, bias_arr)
    )


def create_cmb_lensing_tracer(
    cosmo: ccl.Cosmology, z_source: float = 1100.0
) -> ccl.Tracer:
    """
    Create CMB lensing convergence tracer.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        Cosmology object
    z_source : float, optional
        Source redshift for CMB, by default 1100.0

    Returns
    -------
    ccl.CMBLensingTracer
        CMB lensing tracer
    """
    return ccl.CMBLensingTracer(cosmo, z_source=z_source)


def get_tracer_kernel(
    cosmo: ccl.Cosmology,
    tracer: ccl.Tracer,
    k: npt.NDArray,
    ells: npt.NDArray,
    z_min: float,
    z_max: float,
    bessel_array: npt.NDArray | None = None,
    **kwargs,
) -> npt.NDArray:
    """
    Compute the tracer kernel for a given tracer and wavenumber array.

    Parameters
    ----------
    cosmo : ccl.Cosmology
        Cosmology object
    tracer : ccl.Tracer
        Tracer object
    k : npt.NDArray
        Wavenumber array
    ells : npt.NDArray
        Angular scale array
    z_min : float
        Minimum redshift
    z_max : float
        Maximum redshift
    bessel_array : npt.NDArray | None, optional
        Array of spherical Bessel functions, by default None

    Returns
    -------
    npt.NDArray
        Tracer kernel
    """
    log_k = np.log(k)
    npoints = k.shape[0]
    z_array = np.geomspace(z_min, z_max, npoints)
    a_array = 1 / (1 + z_array)
    chi_array = ccl.comoving_radial_distance(cosmo, a_array)
    radial_kernel = tracer.get_kernel(chi_array)[0]
    transfer_fn = tracer.get_transfer(log_k, a_array)
    if bessel_array is None:
        bessel_order = tracer.get_bessel_derivative()[0]
        derivative = bessel_order == 1
        bessel_array = spherical_bessel(
            ells, k=k, chi=chi_array, derivative=derivative, **kwargs
        )
    integrand = bessel_array * radial_kernel * transfer_fn
    return np.trapezoid(integrand, x=chi_array, axis=-1)

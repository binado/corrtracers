from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional

import numpy as np
import numpy.typing as npt
import pyccl as ccl
from camb.sources import SplinedSourceWindow

from corrtracers.bessel import los_integral, spherical_bessel
from corrtracers.cosmology import BaseCosmology

SPEED_OF_LIGHT = 1e-3 * ccl.physical_constants.CLIGHT  # in km/s


class TracerType(Enum):
    PECULIAR_VELOCITY = "u"
    GALAXY_CLUSTERING = "g"
    BBH_CLUSTERING = "b"
    CMB_LENSING = "k"


@dataclass
class TracerInfo:
    tracer: ccl.Tracer
    name: str
    symbol: str


class NumberCountsTracer:
    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias_z: npt.ArrayLike,
    ):
        self.z = np.asarray(z)
        self.nz = np.asarray(nz)
        self.bias_z = np.asarray(bias_z)
        if self.bias_z.ndim == 0:
            self.bias_z = np.ones_like(self.z) * self.bias_z

    @property
    def nz_normalized(self):
        nz_norm = np.trapezoid(self.z, self.nz)
        if nz_norm <= 0:
            nz_norm = 1
        return self.nz / nz_norm

    def as_ccl_tracer(
        self,
        cosmo: ccl.Cosmology,
        has_rsd: bool = False,
        mag_bias: Optional[npt.ArrayLike] = None,
        n_samples: Optional[int] = None,
    ) -> ccl.NzTracer:
        kwargs: Dict[str, Any] = {"has_rsd": has_rsd}
        if mag_bias is not None:
            kwargs["mag_bias"] = (self.z, mag_bias)
        if n_samples is not None:
            kwargs["n_samples"] = n_samples
        return ccl.NumberCountsTracer(
            cosmo,
            dndz=(self.z, self.nz_normalized),
            bias=(self.z, self.bias_z),
            **kwargs,
        )

    def as_camb_source_window(self) -> SplinedSourceWindow:
        return SplinedSourceWindow(z=self.z, W=self.nz_normalized, bias_z=self.bias_z)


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

    # Normalize dn/dz
    nz_norm = np.trapezoid(nz_arr, z_arr)
    if nz_norm > 0:
        nz_arr = nz_arr / nz_norm

    # Convert dn/dz to dn/dchi
    dz_dchi = H_arr
    dn_dchi = nz_arr * dz_dchi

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
    cosmology: BaseCosmology,
    z_arr: npt.NDArray[np.floating],
    dl_arr: npt.NDArray[np.floating],
    ndl_arr: npt.NDArray[np.floating],
    bias: npt.ArrayLike = 1.0,
) -> NumberCountsTracer:
    """
    Create binary black hole number counts tracer.

    Parameters
    ----------
    cosmology : BaseCosmology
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
    dl_of_z_arr = cosmology.luminosity_distance(z_arr)
    ndl_of_z_arr = np.interp(dl_of_z_arr, dl_arr, ndl_arr)

    # Compute dn/dz = dn/dl * dl/dz
    # dl = (1 + z) * chi(z)
    # dl/dz = chi(z) + (1 + z) * dchi/dz
    # dchi/dz here holds only for a flat cosmology

    chi_arr = cosmology.comoving_radial_distance(z_arr)
    H_arr = cosmology.hubble_parameter(z_arr, units="inverse_Mpc")
    dchi_dz = 1 / H_arr
    dl_dz = chi_arr + (1 + z_arr) * dchi_dz
    nz_arr = ndl_of_z_arr * dl_dz

    return NumberCountsTracer(z_arr, nz_arr, bias)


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


@dataclass
class TracerDataset:
    tracer_type: TracerType
    z: npt.NDArray
    k: npt.NDArray
    chi: npt.NDArray
    ells: npt.NDArray
    radial_window_function: npt.NDArray | None = None
    transfer_function: npt.NDArray | None = None
    bessel_function: npt.NDArray | None = None
    kernel: npt.NDArray | None = None
    survey: str | None = None

    def __str__(self) -> str:
        args = [
            f"Tracer type: {self.tracer_type.value}",
            f"Survey: {self.survey}",
            f"Has radial window function: {self.radial_window_function is not None}",
            f"Has transfer function: {self.transfer_function is not None}",
            f"Has Bessel function: {self.bessel_function is not None}",
            f"Has kernel: {self.kernel is not None}",
        ]
        return "\n".join(args)

    @classmethod
    def from_ccl_tracer(
        cls,
        tracer_type: TracerType,
        cosmology: BaseCosmology,
        tracer: ccl.Tracer,
        z: npt.NDArray,
        k: npt.NDArray,
        ells: npt.NDArray,
        bessel_function: npt.NDArray | None = None,
        tracer_index: int = 0,
        use_los_integral: bool = True,
        **kwargs,
    ) -> "TracerDataset":
        log_k = np.log(k)
        a = cosmology.scale_factor(z)
        chi = cosmology.comoving_radial_distance(z)
        radial_window_function = tracer.get_kernel(chi)[tracer_index]
        radial_window_function = np.asarray(radial_window_function)
        transfer_fn = tracer.get_transfer(log_k, a)[tracer_index]
        bessel_order = tracer.get_bessel_derivative()[tracer_index]
        derivative = bessel_order == 1

        if use_los_integral:
            # Create source function using CCL tracer methods directly
            # source(chi, k) = W(chi) * T(k, a(chi))
            def source_function(chi_vals, k_vals):
                """
                Source function that wraps radial kernel and transfer function.

                Parameters
                ----------
                chi_vals : array_like
                    Comoving distance values, shape (n_k, n_x)
                k_vals : array_like
                    Wavenumber values, shape (n_k,)

                Returns
                -------
                array_like
                    Source values, shape (n_k, n_x)
                """
                n_k, n_x = chi_vals.shape

                # Flatten chi to evaluate kernel
                chi_flat = chi_vals.ravel()  # shape (n_k * n_x,)

                # Convert chi to a(chi) via interpolation
                a_flat = np.interp(chi_flat, chi, a)  # shape (n_k * n_x,)

                # Evaluate W(chi) - returns 1D array
                W_flat = tracer.get_kernel(chi_flat)[tracer_index]  # shape (n_k * n_x,)
                W = W_flat.reshape(n_k, n_x)  # shape (n_k, n_x)

                # Evaluate T(log_k, a) - get_transfer returns 2D array (n_k, n_a)
                log_k_vals = np.log(k_vals)  # shape (n_k,)
                T_2d = tracer.get_transfer(log_k_vals, a_flat)[
                    tracer_index
                ]  # shape (n_k, n_k * n_x)

                # Reshape to (n_k, n_k, n_x) and extract diagonal along first two axes
                T_3d = T_2d.reshape(n_k, n_k, n_x)  # shape (n_k, n_k, n_x)
                T = np.diagonal(T_3d, axis1=0, axis2=1).T  # shape (n_k, n_x)

                return W * T

            # Use los_integral to compute the kernel
            # bounds are (chi_min, chi_max)
            bounds = (chi.min() * k.min(), chi.max() * k.max())
            kernel = los_integral(
                source_function, k, ells, bounds, derivative=derivative
            )
            bessel_function = None  # Not computed separately in this path

        else:
            # Original trapezoid integration method
            if bessel_function is None:
                bessel_function = spherical_bessel(
                    ells, k=k, chi=chi, derivative=derivative, **kwargs
                )
            integrand = bessel_function * radial_window_function * transfer_fn
            kernel = np.trapezoid(integrand, x=chi, axis=-1)

        return cls(
            tracer_type=tracer_type,
            z=z,
            k=k,
            chi=chi,
            ells=ells,
            radial_window_function=radial_window_function,
            transfer_function=transfer_fn,
            bessel_function=bessel_function,
            kernel=kernel,
        )

    @classmethod
    def from_dict(cls, **kwargs) -> "TracerDataset":
        return cls(**kwargs)

    def to_dict(
        self,
    ) -> dict[str, npt.NDArray | None]:
        return {
            "z": self.z,
            "k": self.k,
            "chi": self.chi,
            "ells": self.ells,
            "radial_window_function": self.radial_window_function,
            "transfer_function": self.transfer_function,
            "kernel": self.kernel,
        }

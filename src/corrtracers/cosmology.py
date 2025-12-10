import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, Literal, Optional

import camb
import numpy as np
import numpy.typing as npt
import pyccl as ccl
from scipy.interpolate import CubicSpline, RectBivariateSpline

from corrtracers.camb import CAMBQuantities

from .utils import decompose_separable_projection, get_either, get_required

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT = 1e-3 * ccl.physical_constants.CLIGHT  # in km/s


class TransferFunction(Enum):
    """
    Enumeration of kernel transfer function types.

    Defines the physical nature of the transfer function T(k) used in
    kernel computations. This is primarily metadata to describe what
    the kernel represents physically.

    Each enum value is a tuple of (name, camb_model_index) where:
    - name: string identifier for the transfer function
    - camb_model_index: integer index in CAMB's get_matter_transfer_data() output

    Attributes
    ----------
    DENSITY_CONTRAST : tuple
        Standard density perturbation (total matter density)
    WEYL_POTENTIAL : tuple
        Weyl gravitational potential contribution
    """

    DENSITY_CONTRAST = ("density_contrast", camb.model.Transfer_tot)
    WEYL_POTENTIAL = ("Weyl_potential", camb.model.Transfer_Weyl)

    @property
    def label(self) -> str:
        """Get the string label for this transfer function."""
        return self.value[0]

    @property
    def camb_model(self) -> int:
        """Get the CAMB model index for this transfer function."""
        return self.value[1]


def get_cosmology(**kwargs) -> ccl.Cosmology:
    h = get_required(kwargs, "h")
    key, value = get_either(kwargs, "Omega_c", "Omega_c_h2")
    Omega_c = value if key == "Omega_c" else value / h**2
    key, value = get_either(kwargs, "Omega_b", "Omega_b_h2")
    Omega_b = value if key == "Omega_b" else value / h**2
    n_s = get_required(kwargs, "n_s")
    Neff = get_required(kwargs, "Neff")
    key, value = get_either(kwargs, "A_s", "sigma8")
    A_s = value if key == "A_s" else None
    sigma8 = value if key == "sigma8" else None
    Omega_k = kwargs.get("Omega_k", 0)
    w0 = kwargs.get("w0", -1)
    wa = kwargs.get("wa", 0)
    m_nu = kwargs.get("m_nu", 0)
    transfer_function = get_required(kwargs, "transfer_function")
    matter_power_spectrum = get_required(kwargs, "matter_power_spectrum")
    attrs = {
        "h": h,
        "Omega_b": Omega_b,
        "Omega_c": Omega_c,
        "Omega_k": Omega_k,
        "w0": w0,
        "wa": wa,
        "n_s": n_s,
        "A_s": A_s,
        "sigma8": sigma8,
        "Neff": Neff,
        "m_nu": m_nu,
        "transfer_function": transfer_function,
        "matter_power_spectrum": matter_power_spectrum,
    }
    logger.info("Setting Cosmology instance with parameters:")
    for k, v in attrs.items():
        logger.info("%s: %s", k, v)

    return ccl.Cosmology(**attrs)


class BaseCosmology(ABC):
    @staticmethod
    def scale_factor(z: npt.ArrayLike) -> npt.NDArray:
        z = np.asanyarray(z)
        return 1 / (1 + z)

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter (H0 / 100 km/s/Mpc)."""
        raise NotImplementedError

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        raise NotImplementedError

    @property
    def chi_star(self) -> float:
        """Comoving distance to the surface of last scattering in Mpc."""
        raise NotImplementedError

    @property
    def z_star(self) -> float:
        """Redshift of the surface of last scattering."""
        raise NotImplementedError

    @abstractmethod
    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        raise NotImplementedError

    @abstractmethod
    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        raise NotImplementedError

    @abstractmethod
    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        raise NotImplementedError

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        raise NotImplementedError

    @abstractmethod
    def normalized_growth_factor(self, z: npt.ArrayLike) -> npt.NDArray:
        """
        Compute linear growth factor D(z) normalized to D(z=0)=1.

        Parameters
        ----------
        z : array_like
            Redshift values.

        Returns
        -------
        np.ndarray
            Normalized growth factor values.
        """
        raise NotImplementedError

    @abstractmethod
    def growth_rate(self, z: npt.ArrayLike) -> npt.NDArray:
        """
        Compute growth rate f(z) = d ln D / d ln a.

        The growth rate describes the rate of structure formation and appears
        in redshift-space distortions and peculiar velocity fields.

        Parameters
        ----------
        z : array_like
            Redshift values.

        Returns
        -------
        np.ndarray
            Growth rate f(z) values.
        """
        raise NotImplementedError

    @abstractmethod
    def transfer_function(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        pass

    @abstractmethod
    def get_transfer_k(
        self,
        k: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        pass

    @abstractmethod
    def get_transfer_z(
        self,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        pass

    @abstractmethod
    def matter_power_spectrum(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike = 0.0,
        nonlinear: bool = False,
    ) -> npt.NDArray:
        """
        Compute matter power spectrum P(k, z).

        Parameters
        ----------
        k : array_like
            Wavenumbers in 1/Mpc.
        z : array_like, default=0.0
            Redshifts.
        nonlinear : bool, default=False
            If True, return nonlinear power spectrum. If False, return linear.

        Returns
        -------
        np.ndarray
            Matter power spectrum P(k, z) in Mpc³.
        """
        raise NotImplementedError

    @abstractmethod
    def primordial_power_spectrum(self, k: npt.ArrayLike) -> npt.NDArray:
        """
        Compute primordial power spectrum P_primordial(k).
        """
        raise NotImplementedError


class CCLCosmology(BaseCosmology):
    def __init__(self, cosmology: Optional[ccl.Cosmology] = None, **kwargs):
        if cosmology is not None:
            self._cosmo = cosmology
        else:
            self._cosmo = get_cosmology(**kwargs)

    @property
    def ccl_instance(self) -> ccl.Cosmology:
        return self._cosmo

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter (H0 / 100 km/s/Mpc)."""
        return self._cosmo["h"]

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return self.h * 100

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        return self._cosmo["Omega_c"] + self._cosmo["Omega_b"]

    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        a = self.scale_factor(z)
        return ccl.luminosity_distance(self._cosmo, a)

    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        a = self.scale_factor(z)
        return ccl.comoving_radial_distance(self._cosmo, a)

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ):
        h: float = self._cosmo["h"]
        H_0 = h * 100  # [km/s/Mpc]
        if units == "inverse_Mpc":
            H_0 /= SPEED_OF_LIGHT
        a = self.scale_factor(z)
        return H_0 * ccl.h_over_h0(self._cosmo, a)

    def normalized_growth_factor(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute linear growth factor D(z) normalized to D(z=0)=1."""
        a = self.scale_factor(z)
        d_a = ccl.growth_factor(self._cosmo, a)
        d_0 = ccl.growth_factor(self._cosmo, 1.0)
        return d_a / d_0

    def growth_rate(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute growth rate f(z) = d ln D / d ln a."""
        a = self.scale_factor(z)
        return ccl.growth_rate(self._cosmo, a)

    def matter_power_spectrum(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike = 0.0,
        nonlinear: bool = False,
    ) -> npt.NDArray:
        """Compute matter power spectrum P(k, z)."""
        a = self.scale_factor(z)
        if nonlinear:
            return ccl.nonlinear_matter_power(self._cosmo, k, a)
        else:
            return ccl.linear_matter_power(self._cosmo, k, a)

    def transfer_function(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        raise NotImplementedError(
            "CCLCosmology does not support transfer functions yet"
        )

    def get_transfer_k(
        self,
        k: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        raise NotImplementedError(
            "CCLCosmology does not support transfer functions yet"
        )

    def get_transfer_z(
        self,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        raise NotImplementedError(
            "CCLCosmology does not support transfer functions yet"
        )


class CAMBCosmology(BaseCosmology):
    def __init__(self, quantities: CAMBQuantities):
        self.quantities = quantities
        self._transfer_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_k_interpolators: dict[TransferFunction, CubicSpline] = {}
        self._transfer_z_interpolators: dict[TransferFunction, CubicSpline] = {}

    @property
    def results(self) -> camb.CAMBdata:
        return self.quantities.results

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter (H0 / 100 km/s/Mpc)."""
        return self.results.Params.h

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return self.results.Params.H0

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        params = self.results.Params
        h = params.H0 / 100
        return (params.ombh2 + params.omch2) / h**2

    @property
    def chi_star(self) -> float:
        """Comoving distance to the surface of last scattering in Mpc."""
        return self.results.conformal_time(0) - self.results.tau_maxvis

    @property
    def z_star(self) -> float:
        """Redshift of the surface of last scattering."""
        return self.results.redshift_at_conformal_time(self.results.tau_maxvis)

    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        return self.results.luminosity_distance(z)

    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        # CAMB doesn't like 0 dim arrays, so we ensure at least 1D to respect type checking
        if z.ndim == 0:
            z = np.atleast_1d(z)
        res = self.results.comoving_radial_distance(z)
        return res.squeeze(0) if res.size == 1 else res

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        z = np.asarray(z)
        if units == "inverse_Mpc":
            return self.results.h_of_z(z)
        else:
            return self.results.hubble_parameter(z)

    def normalized_growth_factor(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute linear growth factor D(z) normalized to D(z=0)=1."""
        z = np.asarray(z)
        return self.quantities.growth_function_interpolator(z)

    def growth_rate(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute growth rate f(z) = d ln D / d ln a."""
        z = np.asarray(z)
        return self.quantities.growth_rate_interpolator(z)

    def matter_power_spectrum(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike = 0.0,
        nonlinear: bool = False,
    ) -> npt.NDArray:
        """Compute matter power spectrum P(k, z)."""
        z = np.asarray(z)
        k = np.asarray(k)
        if nonlinear:
            return self.quantities.pk_nonlinear_interpolator.P(z, k, grid=False)
        else:
            return self.quantities.pk_linear_interpolator.P(z, k, grid=False)

    def _ensure_separable_transfer(self, transfer_function: TransferFunction):
        """Ensure separable transfer functions are computed and cached."""
        if transfer_function not in self._transfer_k_interpolators:
            # Get matter transfer data from CAMB
            matter_transfer_data = self.results.get_matter_transfer_data()

            # Extract k values from q attribute (sorted ascending, in h/Mpc)
            k_camb = matter_transfer_data.q

            # Extract redshifts from transfer_redshifts (stored descending)
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            # Extract transfer function using CAMB model index
            # Shape: (n_k, n_z)
            t_kz = matter_transfer_data.transfer_data[
                transfer_function.camb_model - 1, :, ::-1
            ]
            if transfer_function is TransferFunction.WEYL_POTENTIAL:
                # For some reason, the sign of the Weyl potential transfer function is negative in CAMB
                # See cell 50 in https://camb.readthedocs.io/en/latest/CAMBdemo.html
                t_kz *= -1
            else:
                t_kz *= k_camb[:, np.newaxis] ** 2

            # Decompose into T(k) * T(z)
            tk_camb, tz_camb = decompose_separable_projection(t_kz)

            # Create and cache interpolators
            # Using log-space for k might be better? But CubicSpline works in lin-space.
            # k_camb is usually log-spaced.
            logk_camb = np.log(k_camb)
            self._transfer_k_interpolators[transfer_function] = CubicSpline(
                logk_camb, tk_camb, extrapolate=True
            )
            self._transfer_z_interpolators[transfer_function] = CubicSpline(
                z_camb, tz_camb, extrapolate=True
            )

    def get_transfer_k(
        self, k: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get k-dependent part of transfer function T(k)."""
        self._ensure_separable_transfer(transfer_function)
        logk = np.log(k)
        return self._transfer_k_interpolators[transfer_function](logk)

    def get_transfer_z(
        self, z: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get z-dependent part of transfer function T(z)."""
        self._ensure_separable_transfer(transfer_function)
        z = np.asarray(z)
        return self._transfer_z_interpolators[transfer_function](z)

    def transfer_function(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        """
        Compute the matter transfer function T(k, z) at wavenumber k and redshift z.

        Parameters
        ----------
        k : array_like
            Wavenumber in h/Mpc.
        z : array_like
            Redshift.
        transfer_function : TransferFunction
            Type of transfer function to compute (DENSITY_CONTRAST or WEYL_POTENTIAL).

        Returns
        -------
        T : np.ndarray
            Transfer function values at the given wavenumbers and redshifts.
            - If both k and z are scalars: returns scalar
            - If k is scalar, z is array: returns shape (len(z),)
            - If k is array, z is scalar: returns shape (len(k),)
            - If both are arrays: returns shape (len(k), len(z))

        Notes
        -----
        This method caches interpolators for each transfer function type to improve
        performance on repeated calls.

        The transfer function is evaluated on all combinations of (z, k), creating
        a meshgrid internally.

        Examples
        --------
        >>> cosmology = CAMBCosmology(quantities)
        >>> k = np.logspace(-4, 1, 100)
        >>> z = np.array([0.0, 0.5, 1.0])
        >>> T = cosmology.transfer_function(k, z, TransferFunction.DENSITY_CONTRAST)
        >>> T.shape
        (100, 3)
        """
        # Ensure inputs are arrays
        k = np.asarray(k)
        z = np.asarray(z)

        # Check if interpolator is cached
        if transfer_function not in self._transfer_interpolators:
            # Get matter transfer data from CAMB
            # Returns MatterTransferData with shape (n_models, n_k, n_z)
            matter_transfer_data = self.results.get_matter_transfer_data()

            # Extract k values from q attribute (sorted ascending, in h/Mpc)
            k_camb = matter_transfer_data.q

            # Extract redshifts from transfer_redshifts (stored descending, reverse for ascending)
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            # Extract transfer function using CAMB model index
            # Shape: (n_k, n_z) - but z dimension is in descending order, so reverse it
            t_kz = matter_transfer_data.transfer_data[
                transfer_function.camb_model - 1, :, ::-1
            ]
            if transfer_function is TransferFunction.WEYL_POTENTIAL:
                # For some reason, the sign of the Weyl potential transfer function is negative in CAMB
                # See cell 50 in https://camb.readthedocs.io/en/latest/CAMBdemo.html
                t_kz *= -1
            else:
                t_kz *= k_camb[:, np.newaxis] ** 2

            # Create 2D interpolator using RectBivariateSpline for better broadcasting
            logk_camb = np.log(k_camb)
            interpolator = RectBivariateSpline(logk_camb, z_camb, t_kz, kx=3, ky=3, s=0)

            # Cache the interpolator
            self._transfer_interpolators[transfer_function] = interpolator

        # Get cached interpolator
        interp = self._transfer_interpolators[transfer_function]

        # RectBivariateSpline can handle broadcasting natively
        logk_array = np.log(k)

        # Ensure shapes match for grid=False
        if logk_array.shape != z.shape:
            logk_array, z = np.broadcast_arrays(logk_array, z)

        result = interp(logk_array, z, grid=False)
        return result

    def primordial_power_spectrum(self, k: npt.ArrayLike) -> npt.NDArray:
        """ """
        k = np.asarray(k)
        shape = k.shape
        return self.quantities.params.scalar_power(k.ravel()).reshape(shape)

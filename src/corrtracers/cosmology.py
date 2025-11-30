import logging
from typing import Literal, Optional

import camb
import numpy as np
import numpy.typing as npt
import pyccl as ccl

from corrtracers.camb import CAMBQuantities

from .utils import get_either, get_required

logger = logging.getLogger(__name__)

SPEED_OF_LIGHT = 1e-3 * ccl.physical_constants.CLIGHT  # in km/s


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


class BaseCosmology:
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

    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        raise NotImplementedError

    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        raise NotImplementedError

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        raise NotImplementedError

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        raise NotImplementedError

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


class CAMBCosmology(BaseCosmology):
    def __init__(self, quantities: CAMBQuantities):
        self.quantities = quantities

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

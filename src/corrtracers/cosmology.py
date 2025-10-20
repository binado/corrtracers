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
    def scale_factor(z: npt.ArrayLike) -> np.ndarray:
        z = np.asanyarray(z)
        return 1 / (1 + z)

    def luminosity_distance(self, z: npt.ArrayLike) -> np.ndarray:
        raise NotImplementedError

    def comoving_radial_distance(self, z: npt.ArrayLike) -> np.ndarray:
        raise NotImplementedError

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ):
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

    def luminosity_distance(self, z: npt.ArrayLike) -> np.ndarray:
        a = self.scale_factor(z)
        return ccl.luminosity_distance(self._cosmo, a)

    def comoving_radial_distance(self, z: npt.ArrayLike) -> np.ndarray:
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


class CAMBCosmology(BaseCosmology):
    def __init__(self, quantities: CAMBQuantities):
        self.quantities = quantities

    @property
    def results(self) -> camb.CAMBdata:
        return self.quantities.results

    def luminosity_distance(self, z: npt.ArrayLike) -> np.ndarray:
        z = np.asarray(z)
        return self.results.luminosity_distance(z)

    def comoving_radial_distance(self, z: npt.ArrayLike) -> np.ndarray:
        z = np.asarray(z)
        return self.results.comoving_radial_distance(z)

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ):
        z = np.asarray(z)
        if units == "inverse_Mpc":
            return self.results.h_of_z(z)
        else:
            return self.results.hubble_parameter(z)

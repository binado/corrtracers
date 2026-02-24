from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from enum import Enum
from typing import TYPE_CHECKING, Final, Literal

import numpy as np
import numpy.typing as npt

from corrtracers.utils import batch_interp

if TYPE_CHECKING:
    from corrtracers.params import CosmologyParams

logger = logging.getLogger(__name__)

# Import CAMB transfer function indices at module level
try:
    import camb.model

    _CAMB_TRANSFER_TOT: Final[int] = camb.model.Transfer_tot
    _CAMB_TRANSFER_WEYL: Final[int] = camb.model.Transfer_Weyl
except ImportError:
    # Fallback values if CAMB is not installed (for non-CAMB backends)
    _CAMB_TRANSFER_TOT: Final[int] = 7
    _CAMB_TRANSFER_WEYL: Final[int] = 10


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

    DENSITY_CONTRAST = ("density_contrast", _CAMB_TRANSFER_TOT)
    WEYL_POTENTIAL = ("Weyl_potential", _CAMB_TRANSFER_WEYL)

    @property
    def label(self) -> str:
        """Get the string label for this transfer function."""
        return self.value[0]

    @property
    def camb_model(self) -> int:
        """Get the CAMB model index for this transfer function."""
        return self.value[1]


class BaseCosmology(ABC):
    """
    Abstract base class for cosmological calculations.

    This class defines the interface that all cosmology backends must implement.
    Concrete implementations include CAMBCosmology and CLASSCosmology.
    """

    @staticmethod
    def scale_factor(z: npt.ArrayLike) -> npt.NDArray:
        z = np.asanyarray(z)
        return 1 / (1 + z)

    @property
    @abstractmethod
    def params(self) -> CosmologyParams:
        """Return the cosmological parameters as a CosmologyParams dataclass."""
        raise NotImplementedError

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
    def conformal_time(self, z: npt.ArrayLike) -> npt.NDArray:
        """Conformal time (comoving horizon distance) at redshift z, in Mpc/h."""
        raise NotImplementedError

    def comoving_radial_distance_to_redshift(self, chi: npt.ArrayLike) -> npt.NDArray:
        """Convert comoving radial distance to redshift via linear interpolation.

        Chi values beyond the particle horizon (conformal_time(0)) are
        unphysical and returned as NaN so callers can handle them explicitly.
        Chi values below the lower bound are clamped by np.interp (fill with
        boundary value), which is acceptable since n(z) -> 0 at z -> 0.
        """
        chi = np.asarray(chi)
        z_grid = np.geomspace(1e-4, 1e4, 1024)
        chi_grid = self.comoving_radial_distance(z_grid)
        result = batch_interp(
            chi_grid[np.newaxis], z_grid[np.newaxis], chi.ravel()[np.newaxis]
        )
        z = result[0].reshape(chi.shape)
        chi_horizon = self.conformal_time(0)
        z[chi > chi_horizon] = np.nan
        return z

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
        npt.NDArray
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
        npt.NDArray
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
        npt.NDArray
            Matter power spectrum P(k, z) in Mpc³.
        """
        raise NotImplementedError

    @abstractmethod
    def primordial_power_spectrum(self, k: npt.ArrayLike) -> npt.NDArray:
        """
        Compute primordial power spectrum P_primordial(k).
        """
        raise NotImplementedError

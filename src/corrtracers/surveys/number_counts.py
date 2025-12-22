"""
Survey number counts and redshift distributions.

This module provides utilities for loading and computing galaxy number
counts from survey data. Two methods are available for volume calculations:

1. **:math:`z^3` Approximation** (fast, low-z only):
   Uses the Hubble law approximation :math:`\\chi(z) \\approx (c/H_0) \\times z`, valid for :math:`z \\ll 1`.
   This is the default method used by survey data loaders for efficiency.
   The volume element is approximated as:

   .. math::
       \\Delta V \\approx \\frac{\\Omega}{3} \\times (c/H_0)^3 \\times (z_{\\text{high}}^3 - z_{\\text{low}}^3)

   where the factor :math:`(c/H_0)^3` is absorbed into the units of nbar.

2. **Proper Comoving Distances** (accurate, any z):
   Uses actual comoving distances from a cosmology instance. Required
   for accurate calculations at :math:`z > 0.5`. The volume element is:

   .. math::
       \\Delta V = \\frac{\\Omega}{3} \\times (\\chi_{\\text{high}}^3 - \\chi_{\\text{low}}^3)

   where :math:`\\chi` is the comoving radial distance.

For most LSS surveys (DESI, 4HS with :math:`z \\leq 0.15`; LSST with :math:`z \\leq 0.5`),
the :math:`z^3` approximation introduces < 1-5% error and avoids requiring a
cosmology instance during data loading.

Examples
--------
Load survey with default :math:`z^3` approximation:

>>> survey = NumberCountsSurvey.from_file("DESI")

Compute counts with proper distances:

>>> from corrtracers.cosmology import CAMBCosmology
>>> import pandas as pd
>>> data = pd.read_csv("survey_data.dat", names=["z", "nbar"])
>>> cosmology = CAMBCosmology(...)
>>> counts = compute_number_counts_proper(
...     data["z"].values,
...     data["nbar"].values,
...     sky_area=14000 * (np.pi/180)**2,
...     cosmology=cosmology
... )

References
----------
See Giani et al. 2023 (arXiv:2301.08381) for applications of number
counts in cross-correlation studies.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Literal, Optional

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology

from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.surveys.base import DATA_DIR, STERADIANS_IN_DEGREES_SQUARED, Survey
from corrtracers.utils import safe_interpolate


def compute_number_counts_z3_approximation(
    z: npt.NDArray, nbar: npt.NDArray, sky_area: float
) -> npt.NDArray:
    """
    Compute galaxy number counts using :math:`z^3` volume approximation.

    This method uses the low-redshift Hubble law approximation where
    comoving distance :math:`\\chi(z) \\approx (c/H_0) \\times z`. The comoving volume of a
    spherical shell is then:

    .. math::
        \\Delta V \\approx \\frac{\\Omega}{3} \\times (c/H_0)^3 \\times (z_{\\text{high}}^3 - z_{\\text{low}}^3)

    The factor :math:`(c/H_0)^3` is implicitly absorbed into the units of nbar,
    which should be in :math:`(h^3/\\text{Mpc}^3)` or equivalent.

    This approximation is valid for :math:`z \\ll 1` (typically :math:`z < 0.5`).
    For higher redshifts, use `compute_number_counts_proper()` instead.

    Parameters
    ----------
    z : np.ndarray
        Redshift bin centers. Should have uniform spacing for accurate results.
    nbar : np.ndarray
        Number density in units of :math:`(h^3/\\text{Mpc}^3)` or equivalent.
        Shape must match z.
    sky_area : float
        Sky coverage in steradians.

    Returns
    -------
    np.ndarray
        Number of objects in each redshift bin.

    Raises
    ------
    ValueError
        If arrays have mismatched shapes.

    Notes
    -----
    - Assumes uniform redshift grid spacing
    - Uses bin edges at :math:`z \\pm \\Delta z/2`
    - Valid for flat cosmologies at low redshift
    - The "c" in literature references to "cz_hist" refers to the
      speed of light c in the Hubble law approximation

    References
    ----------
    See Giani et al. 2023 (arXiv:2301.08381) for usage in
    velocity field cross-correlations.

    Examples
    --------
    >>> z = np.linspace(0.01, 0.15, 100)
    >>> nbar = np.ones_like(z) * 1e-3  # uniform density
    >>> sky_area = 14000 * (np.pi/180)**2  # DESI area in steradians
    >>> counts = compute_number_counts_z3_approximation(z, nbar, sky_area)
    """
    z = np.asarray(z)
    nbar = np.asarray(nbar)

    if z.shape != nbar.shape:
        raise ValueError(
            f"Shape mismatch: z has shape {z.shape}, nbar has shape {nbar.shape}"
        )

    # Compute bin width (use mean for robustness)
    dz = np.mean(np.diff(z)) if z.size > 1 else 0.0

    # Bin edges: :math:`z \\pm \\Delta z/2`
    z_low = z - 0.5 * dz
    z_high = z + 0.5 * dz

    # Volume proxy using :math:`z^3` approximation
    # This implicitly assumes :math:`\\chi \\sim (c/H_0) \\times z` and absorbs :math:`(c/H_0)^3` into units
    volume_proxy = (z_high**3 - z_low**3) / 3.0

    return nbar * sky_area * volume_proxy


def compute_number_counts_proper(
    z: npt.NDArray, nbar: npt.NDArray, sky_area: float, cosmology: "BaseCosmology"
) -> npt.NDArray:
    """
    Compute galaxy number counts using proper comoving distances.

    This method uses the actual comoving distance :math:`\\chi(z)` from the
    provided cosmology to compute the exact comoving volume:

    .. math::
        \\Delta V = \\frac{\\Omega}{3} \\times (\\chi_{\\text{high}}^3 - \\chi_{\\text{low}}^3)

    This is more accurate than the :math:`z^3` approximation, especially
    at higher redshifts (:math:`z > 0.5`), but requires a cosmology instance.

    Parameters
    ----------
    z : np.ndarray
        Redshift bin centers. Should have uniform spacing.
    nbar : np.ndarray
        Number density in units of :math:`(h^3/\\text{Mpc}^3)` or equivalent.
        Shape must match z.
    sky_area : float
        Sky coverage in steradians.
    cosmology : BaseCosmology
        Cosmology instance for computing comoving distances.

    Returns
    -------
    np.ndarray
        Number of objects in each redshift bin.

    Raises
    ------
    ValueError
        If arrays have mismatched shapes.

    Notes
    -----
    - Assumes uniform redshift grid spacing
    - Uses bin edges at :math:`z \\pm \\Delta z/2`
    - Valid for any cosmology and redshift range
    - More computationally expensive than :math:`z^3` approximation due to
      cosmology distance calculations

    See Also
    --------
    compute_number_counts_z3_approximation : Faster low-z approximation

    Examples
    --------
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> cosmology = CAMBCosmology(...)
    >>> z = np.linspace(0.01, 1.0, 200)
    >>> nbar = np.ones_like(z) * 1e-3
    >>> sky_area = 18000 * (np.pi/180)**2  # LSST area
    >>> counts = compute_number_counts_proper(z, nbar, sky_area, cosmology)
    """
    z = np.asarray(z)
    nbar = np.asarray(nbar)

    if z.shape != nbar.shape:
        raise ValueError(
            f"Shape mismatch: z has shape {z.shape}, nbar has shape {nbar.shape}"
        )

    # Compute bin width
    dz = np.mean(np.diff(z)) if z.size > 1 else 0.0

    # Bin edges
    z_low = z - 0.5 * dz
    z_high = z + 0.5 * dz

    # Get actual comoving distances (in Mpc)
    chi_low = cosmology.comoving_radial_distance(z_low)
    chi_high = cosmology.comoving_radial_distance(z_high)

    # Proper comoving volume of spherical shell
    volume_shell = (chi_high**3 - chi_low**3) / 3.0

    return nbar * sky_area * volume_shell


def compute_number_counts(
    z: npt.NDArray,
    nbar: npt.NDArray,
    sky_area: float,
    *,
    cosmology: Optional["BaseCosmology"] = None,
    method: Literal["z3_approximation", "proper", "auto"] = "auto",
) -> npt.NDArray:
    """
    Compute galaxy number counts with automatic method selection.

    This is a convenience function that dispatches to either the :math:`z^3`
    approximation or proper comoving distance calculation based on
    the redshift range and method parameter.

    Parameters
    ----------
    z : np.ndarray
        Redshift bin centers.
    nbar : np.ndarray
        Number density in units of :math:`(h^3/\\text{Mpc}^3)` or equivalent.
    sky_area : float
        Sky coverage in steradians.
    cosmology : BaseCosmology, optional
        Cosmology instance. Required if method is "proper" or "auto"
        with :math:`z_{\\text{max}} > 0.5`.
    method : {"z3_approximation", "proper", "auto"}, default="auto"
        Calculation method:
        - "z3_approximation": Use :math:`\\chi \\sim (c/H_0)z` approximation (fast)
        - "proper": Use actual comoving distances (accurate)
        - "auto": Choose automatically based on max(z)
            - Uses :math:`z^3` if :math:`\\text{max}(z) \\leq 0.5`
            - Uses proper if :math:`\\text{max}(z) > 0.5`

    Returns
    -------
    np.ndarray
        Number of objects in each redshift bin.

    Raises
    ------
    ValueError
        If cosmology is required but not provided, or if invalid
        method specified.

    Examples
    --------
    >>> # Low-z survey: automatic :math:`z^3` approximation
    >>> z = np.linspace(0.01, 0.15, 100)
    >>> counts = compute_number_counts(z, nbar, sky_area, method="auto")

    >>> # High-z survey: requires cosmology
    >>> z = np.linspace(0.01, 1.0, 200)
    >>> counts = compute_number_counts(z, nbar, sky_area, cosmology, method="auto")
    """
    z = np.asarray(z)
    z_max = z.max()

    # Auto method selection
    if method == "auto":
        if z_max <= 0.5:
            method = "z3_approximation"
        else:
            method = "proper"

    # Dispatch to appropriate function
    if method == "z3_approximation":
        return compute_number_counts_z3_approximation(z, nbar, sky_area)
    elif method == "proper":
        if cosmology is None:
            raise ValueError(
                f"Cosmology required for method='proper' (z_max={z_max:.2f})"
            )
        return compute_number_counts_proper(z, nbar, sky_area, cosmology)
    else:
        raise ValueError(
            f"Invalid method '{method}'. Must be one of: "
            f"'z3_approximation', 'proper', 'auto'"
        )


def nbar_to_dndz(
    z: npt.ArrayLike, nbar: npt.ArrayLike, sky_area: float, cosmology: "BaseCosmology"
) -> npt.NDArray:
    """
    Convert number density to differential number density dn/dz.

    Computes dn/dz = nbar × dV/dz, where dV/dz is the differential
    comoving volume element per unit redshift.

    Parameters
    ----------
    z : array_like
        Redshift array
    nbar : array_like
        Number density in :math:`(h^3/\\text{Mpc}^3)`
    sky_area : float
        Sky coverage in steradians
    cosmology : BaseCosmology
        Cosmology for computing comoving distances

    Returns
    -------
    np.ndarray
        Differential number density dn/dz such that :math:`\\int dn/dz \\, dz = N_{\\text{total}}`

    Notes
    -----
    The differential volume element is computed as:

    .. math::
        \\frac{dV}{dz} = \\frac{d}{dz}\\left[\\frac{\\Omega \\chi^3(z)}{3}\\right]

    where :math:`\\chi(z)` is the comoving radial distance.
    """
    z = np.asarray(z)
    nbar = np.asarray(nbar)
    sky_area = float(sky_area)

    chi = cosmology.comoving_radial_distance(z)
    volume = sky_area * chi**3 / 3
    dvolume_dz = np.gradient(volume, z)
    return nbar * dvolume_dz


def _load_sdss_data(filepath: Path) -> pd.DataFrame:
    """Load SDSS survey data."""
    dndz = pd.read_csv(
        filepath,
        sep=r"\s+",
        names=["cz", "cz_hist", "nbar"],
        header=None,
        skiprows=1,
    )

    dndz["z"] = dndz["cz"] / SPEED_OF_LIGHT

    return dndz


def _load_DESI_data(filepath: Path, sky_area: float) -> pd.DataFrame:
    """Load DESI survey data."""
    dndz = pd.read_csv(
        filepath, sep=r"\s+", names=["z", "nbar"], header=None, skiprows=1
    )

    # Apply redshift cut
    dndz = dndz[dndz["z"] <= 0.15].copy()

    # Unit conversion
    dndz["nbar"] *= 0.7**3 / 1.0e6

    return dndz


def _load_4HS_data(filepath: Path, sky_area: float) -> pd.DataFrame:
    """Load 4HS survey data."""
    dndz = pd.read_csv(
        filepath, sep=r"\s+", names=["z", "nbar"], header=None, skiprows=1
    )

    # Apply redshift cut
    dndz = dndz[dndz["z"] <= 0.15]
    dndz.iloc[-1] = 0.15

    # Unit conversion
    dndz["nbar"] *= 0.7**3 / 1.0e6

    return dndz


def _load_LSST_data(filepath: Path, sky_area: float) -> pd.DataFrame:
    """Load LSST survey data."""
    dndz: pd.DataFrame = pd.read_csv(
        filepath, sep=r"\s+", names=["z", "nbar"], header=None, skiprows=1
    )

    # Apply redshift cut
    dndz = dndz[dndz["z"] <= 0.5].copy()

    # Unit conversion
    dndz["nbar"] *= 0.7**3 / 1.0e6

    return dndz


def interpolate_survey_data(
    dndz: pd.DataFrame, z_arr: npt.NDArray, **kwargs
) -> npt.NDArray:
    z_interp = dndz["z"].to_numpy()
    nz_interp = dndz["cz_hist"].to_numpy()
    z_arr = np.atleast_1d(z_arr)
    return safe_interpolate(z_interp, nz_interp, z_arr, **kwargs)


@dataclass(frozen=True)
class LSSSurveyDataMixin:
    label: str
    sky_area: float
    filepath: str
    _loader: Callable[[Path, float], pd.DataFrame]

    @property
    def sky_area_in_steradians(self) -> float:
        return self.sky_area * STERADIANS_IN_DEGREES_SQUARED

    def fullpath(self, input_dir: Path = DATA_DIR) -> Path:
        filepath = input_dir / self.filepath
        if not filepath.exists():
            raise FileNotFoundError(
                f"File {filepath} not found for survey {self.label}"
            )

        return filepath

    def load_data(
        self, cosmology: "BaseCosmology", input_dir: Path = DATA_DIR
    ) -> tuple[npt.NDArray, npt.NDArray]:
        df = self._loader(self.fullpath(input_dir), self.sky_area_in_steradians)
        z = df["z"].to_numpy()
        nbar = df["nbar"].to_numpy()
        sky_area = self.sky_area_in_steradians
        nz = nbar_to_dndz(z, nbar, sky_area, cosmology)
        return z, nz


class LSSSurveyData(LSSSurveyDataMixin, Enum):
    DESI = ("DESI", 14000, "DESI_PV_fa_nbar_fine.dat", _load_DESI_data)
    FOUR_HS = ("4HS", 17000, "4HS_nbar_pv_all.dat", _load_4HS_data)
    LSST = (
        "LSST",
        18000,
        "Lightcone_SN-Optical_Lagos12Mill1_simulator_field1_1_nbar_vel_Jlt19p0_new.dat",
        _load_LSST_data,
    )


class NumberCountsSurvey(Survey):
    """
    Survey with number density distribution n(z).

    This class encapsulates galaxy survey data including the redshift
    distribution and sky coverage. It computes derived quantities like
    the total number of objects and normalized redshift distribution.

    Parameters
    ----------
    z : array_like
        Redshift array
    nz : array_like
        Unnormalized number density dn/dz. The total number of objects
        is computed as :math:`\\int dn/dz dz`.
    sky_area : float
        Sky coverage in steradians
    name : str, optional
        Survey identifier (e.g., "DESI", "LSST", "4HS")

    Attributes
    ----------
    z : np.ndarray
        Redshift array
    nz : np.ndarray
        Unnormalized number density dn/dz
    normalized_nz : np.ndarray
        Normalized n(z) such that :math:`\\int n(z) dz = 1`
    sky_area : float
        Sky coverage in steradians
    total_number : float
        Total number of objects: :math:`\\int dn/dz dz`
    name : str or None
        Survey identifier

    Examples
    --------
    >>> z = np.linspace(0.01, 0.5, 100)
    >>> nz = np.exp(-((z - 0.3)**2) / 0.1**2)  # Gaussian distribution
    >>> survey = NumberCountsSurvey(z, nz, sky_area=0.436, name="Example")
    >>> print(survey.total_number)
    >>> print(np.trapezoid(survey.normalized_nz, survey.z))  # Should be ~1.0
    """

    def __init__(
        self,
        name: str,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        sky_area: float,
    ):
        self._z = np.asarray(z)
        self._nz = np.asarray(nz)

        if self._z.size == 0:
            raise ValueError("Redshift array cannot be empty")

        # Compute total number of objects
        # nz is the integrated number of objects per redshift bin
        self._total_number: float = float(np.trapezoid(self._nz, self._z))

        # Compute normalized distribution
        if self._total_number > 0:
            self._normalized_nz = self._nz / self._total_number
        else:
            # Avoid division by zero for empty surveys
            self._normalized_nz = self._nz

        super().__init__(name=name, sky_area=sky_area)

    @property
    def z(self) -> np.ndarray:
        """Redshift array."""
        return self._z

    @property
    def zmax(self) -> float:
        """Maximum redshift of the survey."""
        return self._z[-1]

    @property
    def nz(self) -> np.ndarray:
        """Unnormalized number density dn/dz."""
        return self._nz

    @property
    def normalized_nz(self) -> np.ndarray:
        """
        Normalized redshift distribution.

        Returns n(z) such that :math:`\\int n(z) dz = 1`.
        """
        return self._normalized_nz

    @property
    def total_number(self) -> float:
        """
        Total number of objects in survey.

        Computed as :math:`\\int dn/dz dz`.
        """
        return self._total_number

    def survey_volume(self, cosmology: "BaseCosmology") -> float:
        """
        Compute comoving survey volume.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance for distance calculations

        Returns
        -------
        float
            Comoving survey volume in (Mpc)^3

        Notes
        -----
        Current implementation is only valid for flat cosmologies.
        """
        chi_max = cosmology.comoving_radial_distance(self.zmax)
        volume = (self.sky_area / 3.0) * chi_max**3
        return volume.item()

    def average_number_density(self, cosmology: "BaseCosmology") -> float:
        """
        Compute average number density.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance for distance calculations

        Returns
        -------
        float
            Average number density in (Mpc)^-3
        """
        vol = self.survey_volume(cosmology)
        return self._total_number / vol

    def average_angular_number_density(self) -> float:
        """
        Compute average angular number density.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance for distance calculations

        Returns
        -------
        float
            Average angular number density in (deg)^-2
        """
        return self._total_number / self.sky_area

    def shot_noise(self) -> float:
        """
        Return shot noise of number counts (in units of solid angle).

        Returns
        -------
        float
            Shot noise variance of number counts.
        """
        return 1 / self.average_angular_number_density()

    @classmethod
    def from_file(
        cls,
        survey_name: str,
        cosmology: "BaseCosmology",
        input_dir: Path = DATA_DIR,
    ) -> "NumberCountsSurvey":
        """
        Load survey from data files.

        Uses existing load_survey_data infrastructure to read
        survey-specific data files.

        Parameters
        ----------
        survey_name : str
            Name of survey ("DESI", "4HS", "LSST")
        cosmology : BaseCosmology
            Cosmology instance for distance calculations
        input_dir : Path, optional
            Directory containing input data files

        Returns
        -------
        NumberCountsSurvey
            Survey instance with loaded data

        Examples
        --------
        >>> survey = NumberCountsSurvey.from_file("DESI")
        >>> print(survey.name, survey.total_number)
        """
        survey_enum: LSSSurveyData | None = None
        for sd in LSSSurveyData:
            if sd.label.upper() == survey_name.upper():
                survey_enum = sd
                break

        if survey_enum is None:
            raise ValueError(f"Unknown survey name: {survey_name}")

        z, nz = survey_enum.load_data(cosmology, input_dir=input_dir)
        sky_area = survey_enum.sky_area_in_steradians
        return cls(
            name=survey_name,
            z=z,
            nz=nz,
            sky_area=sky_area,
        )

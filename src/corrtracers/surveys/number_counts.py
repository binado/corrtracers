from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Callable

import numpy as np
import numpy.typing as npt
import pandas as pd

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology

from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.surveys.base import DATA_DIR, STERADIANS_IN_DEGREES_SQUARED, Survey
from corrtracers.utils import safe_interpolate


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

    # Compute histogram for number counts
    z = dndz["z"].to_numpy()
    dz = z[1] - z[0]
    dz_low = z - 0.5 * dz
    dz_high = z + 0.5 * dz
    dndz["cz_hist"] = dndz["nbar"] * sky_area * (dz_high**3 - dz_low**3) / 3.0

    return dndz


def _load_4HS_data(filepath: Path, sky_area: float) -> pd.DataFrame:
    """Load 4HS survey data."""
    dndz = pd.read_csv(
        filepath, sep=r"\s+", names=["z", "nbar"], header=None, skiprows=1
    )

    # Apply redshift cut
    dndz = dndz[dndz["z"] <= 0.15]
    dndz.iloc[-1] = 0.15
    # dndz.loc[dndz.index[-1], "z"] = 0.15  # Set last bin edge

    # Unit conversion
    dndz["nbar"] *= 0.7**3 / 1.0e6

    # Compute histogram for number counts
    z = dndz["z"].to_numpy()
    dz = z[1] - z[0]
    dz_low = z - 0.5 * dz
    dz_high = z + 0.5 * dz
    dndz["cz_hist"] = dndz["nbar"] * sky_area * (dz_high**3 - dz_low**3) / 3.0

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

    # Compute histogram for number counts
    z = dndz["z"].to_numpy()
    dz = z[1] - z[0]
    dz_low = z - 0.5 * dz
    dz_high = z + 0.5 * dz
    dndz["cz_hist"] = dndz["nbar"] * sky_area * (dz_high**3 - dz_low**3) / 3.0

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

    def load_data(self, input_dir: Path = DATA_DIR) -> pd.DataFrame:
        return self._loader(self.fullpath(input_dir), self.sky_area_in_steradians)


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
        # Therefore we sum, not integrate
        self._total_number: float = float(np.sum(self._nz))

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

    def shot_noise(self, cosmology: "BaseCosmology") -> float:
        """
        Return shot noise variance of number counts.

        Returns
        -------
        float
            Shot noise variance of number counts.
        """
        survey_volume = self.survey_volume(cosmology)
        return survey_volume / self._total_number

    @classmethod
    def from_file(
        cls,
        survey_name: str,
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
        survey_data: LSSSurveyData | None = None
        for sd in LSSSurveyData:
            if sd.label.upper() == survey_name.upper():
                survey_data = sd
                break

        if survey_data is None:
            raise ValueError(f"Unknown survey name: {survey_name}")

        dndz_df = survey_data.load_data(input_dir)
        sky_area = survey_data.sky_area_in_steradians
        return cls(
            name=survey_name,
            z=dndz_df["z"].to_numpy(),
            nz=dndz_df["cz_hist"].to_numpy(),
            sky_area=sky_area,
        )

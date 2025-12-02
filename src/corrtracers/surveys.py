from abc import ABC
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyccl as ccl

from .utils import safe_interpolate

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "inputs"

GWTC_FILEPATH = "gwtc-distance-pdf.dat"


class SkyAreas(Enum):
    SDSS = 7016.41
    DESI = 14000
    FOUR_HS = 17000
    LSST = 18000

    @property
    def as_steradians(self) -> float:
        return self.value * np.pi / 180**2


class SurveyDataFilepath(Enum):
    SDSS = "SDSS_nbar_coarse.dat"
    DESI = "DESI_PV_fa_nbar_fine.dat"
    FOUR_HS = "4HS_nbar_pv_all.dat"
    LSST = (
        "Lightcone_SN-Optical_Lagos12Mill1_simulator_field1_1_nbar_vel_Jlt19p0_new.dat"
    )

    def fullpath(self, input_dir: Path = DATA_DIR) -> Path:
        filepath = input_dir / self.value
        if not filepath.exists():
            raise FileNotFoundError(f"File {filepath} not found for survey {self.name}")

        return filepath


def _load_sdss_data(input_dir: Path) -> Tuple[float, pd.DataFrame]:
    """Load SDSS survey data."""
    skyarea = SkyAreas.SDSS.as_steradians
    filepath = SurveyDataFilepath.SDSS.fullpath(input_dir=input_dir)

    dndz = pd.read_csv(
        filepath,
        sep=r"\s+",
        names=["cz", "cz_hist", "nbar"],
        header=None,
        skiprows=1,
    )

    dndz["z"] = dndz["cz"] / ccl.physical_constants.CLIGHT

    return skyarea, dndz


def _load_desi_data(input_dir: Path) -> Tuple[float, pd.DataFrame]:
    """Load DESI survey data."""
    skyarea = SkyAreas.DESI.as_steradians
    filepath = SurveyDataFilepath.DESI.fullpath(input_dir=input_dir)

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
    dndz["cz_hist"] = dndz["nbar"] * skyarea * (dz_high**3 - dz_low**3) / 3.0

    return skyarea, dndz


def _load_4hs_data(input_dir: Path) -> Tuple[float, pd.DataFrame]:
    """Load 4HS survey data."""
    skyarea = SkyAreas.FOUR_HS.as_steradians
    filepath = SurveyDataFilepath.FOUR_HS.fullpath(input_dir=input_dir)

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
    dndz["cz_hist"] = dndz["nbar"] * skyarea * (dz_high**3 - dz_low**3) / 3.0

    return skyarea, dndz


def _load_lsst_data(input_dir: Path) -> Tuple[float, pd.DataFrame]:
    """Load LSST survey data."""
    skyarea = SkyAreas.LSST.as_steradians
    filepath = SurveyDataFilepath.LSST.fullpath(input_dir=input_dir)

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
    dndz["cz_hist"] = dndz["nbar"] * skyarea * (dz_high**3 - dz_low**3) / 3.0

    return skyarea, dndz


def load_gravitational_wave_data(
    input_dir: Path = DATA_DIR,
) -> tuple[np.ndarray, np.ndarray]:
    """Load gravitational wave n(z) data."""
    filepath = input_dir / GWTC_FILEPATH
    if not filepath.exists():
        raise FileNotFoundError(f"File {filepath} not found for GW data")

    dn_ddl = pd.read_csv(
        filepath, sep=r",", names=["luminosity_distance", "pdf"], header=0
    )

    return dn_ddl["luminosity_distance"].to_numpy(), dn_ddl["pdf"].to_numpy()


def load_survey_data(
    survey_name: str, input_dir: Path, z_arr: Optional[npt.NDArray] = None
) -> Tuple[float, pd.DataFrame]:
    """
    Load and process survey-specific n(z) data.

    Parameters
    ----------
    survey_name : str
        Name of the survey ('SDSS', 'DESI', '4HS', 'LSST')
    input_dir : Path
        Path to the data directory

    Returns
    -------
    tuple
        Sky area in steradians and DataFrame with survey data

    Raises
    ------
    ValueError
        If survey_name is not recognized
    FileNotFoundError
        If input data file is not found
    """

    if survey_name.upper() == "SDSS":
        return _load_sdss_data(input_dir)
    elif survey_name.upper() == "DESI":
        return _load_desi_data(input_dir)
    elif survey_name.upper() == "4HS":
        return _load_4hs_data(input_dir)
    elif survey_name.upper() == "LSST":
        return _load_lsst_data(input_dir)
    else:
        raise ValueError(f"Unknown survey: {survey_name}")


def interpolate_survey_data(
    dndz: pd.DataFrame, z_arr: npt.NDArray, **kwargs
) -> npt.NDArray:
    z_interp = dndz["z"].to_numpy()
    nz_interp = dndz["cz_hist"].to_numpy()
    z_arr = np.atleast_1d(z_arr)
    return safe_interpolate(z_interp, nz_interp, z_arr, **kwargs)


@dataclass
class Survey(ABC):
    """
    Abstract base class for survey observations.

    Surveys provide the redshift distribution n(z) and observational
    characteristics (sky coverage, etc.) needed for tracer computations.
    """

    name: str
    sky_area: float

    def __post_init__(self):
        if self.sky_area <= 0:
            raise ValueError("Sky area must be positive.")
        elif self.sky_area > 4 * np.pi:
            raise ValueError("Sky area cannot exceed 4\pi steradians.")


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
        is computed as ∫ dn/dz dz.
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
        Normalized n(z) such that ∫ n(z) dz = 1
    sky_area : float
        Sky coverage in steradians
    total_number : float
        Total number of objects: ∫ dn/dz dz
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

        # Compute total number of objects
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
    def nz(self) -> np.ndarray:
        """Unnormalized number density dn/dz."""
        return self._nz

    @property
    def normalized_nz(self) -> np.ndarray:
        """
        Normalized redshift distribution.

        Returns n(z) such that ∫ n(z) dz = 1.
        """
        return self._normalized_nz

    @property
    def total_number(self) -> float:
        """
        Total number of objects in survey.

        Computed as ∫ dn/dz dz.
        """
        return self._total_number

    @property
    def shot_noise(self) -> float:
        """
        Return shot noise variance of number counts.

        Returns
        -------
        float
            Shot noise variance of number counts.
        """
        return self.sky_area / self._total_number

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
            Name of survey ("SDSS", "DESI", "4HS", "LSST")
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
        sky_area, dndz_df = load_survey_data(survey_name, input_dir)
        return cls(
            name=survey_name,
            z=dndz_df["z"].to_numpy(),
            nz=dndz_df["cz_hist"].to_numpy(),
            sky_area=sky_area,
        )

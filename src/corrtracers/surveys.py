from abc import ABC
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Optional, Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.interpolate import make_smoothing_spline

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology

from .utils import safe_interpolate

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "inputs"
SPEED_OF_LIGHT = 299792.458  # km/s (speed of light)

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


class CMBLensingNoiseData(Enum):
    CMB_S4_REALISTIC = "nlkk_cmb_s4_realistic.dat"
    CMB_S4_IDEAL = "nlkk_cmb_s4_ideal.dat"
    PLANCK = "nlkk_mv.dat"
    SO = "nlkk_v3_1_0_deproj0_SENS1_fsky0p4_it_lT30-3000_lP30-5000.dat"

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

    dndz["z"] = dndz["cz"] / SPEED_OF_LIGHT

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
            raise ValueError("Sky area cannot exceed 4\\pi steradians.")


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


class GWSurvey(NumberCountsSurvey):
    """
    Gravitational Wave survey for Binary Black Holes.
    """

    def __init__(
        self,
        name: str,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        n_events: float,
    ):
        # BBH are all-sky, so sky_area = 4pi
        super().__init__(name=name, z=z, nz=nz, sky_area=4 * np.pi)
        self.n_events = n_events
        # Override total_number with n_events for shot noise calculation
        self._total_number = n_events

    @classmethod
    def from_gwtc_file(
        cls,
        cosmology: "BaseCosmology",
        n_events: float = 1e6,
        input_dir: Path = DATA_DIR,
    ) -> "GWSurvey":
        dl_data, pdf_data = load_gravitational_wave_data(input_dir)

        # Create a redshift grid
        z_arr = np.linspace(0.0, 2.0, 200)  # Reasonable range for GWTC

        # Convert dL to z
        dl_of_z = cosmology.luminosity_distance(z_arr)

        # Interpolate pdf(dL) to get pdf(dL(z))
        # pdf_data is dP/d(dL)
        # We want dn/dz = N_events * dP/dz = N_events * dP/d(dL) * d(dL)/dz

        # Interpolate dP/d(dL) at dL(z)
        dp_ddl_at_z = np.interp(dl_of_z, dl_data, pdf_data, left=0, right=0)

        # Compute Jacobian d(dL)/dz
        chi = cosmology.comoving_radial_distance(z_arr)
        H = cosmology.hubble_parameter(z_arr, units="inverse_Mpc")
        # dL = (1+z) * chi
        # d(dL)/dz = chi + (1+z) * dchi/dz = chi + (1+z)/H
        ddl_dz = chi + (1 + z_arr) / H

        # dn/dz (unnormalized shape)
        dndz = dp_ddl_at_z * ddl_dz

        # Scale by n_events
        dndz *= n_events

        return cls(name="GWTC", z=z_arr, nz=dndz, n_events=n_events)


class CMBLensingSurvey(Survey):
    """
    CMB Lensing survey (for noise properties).
    """

    def __init__(
        self,
        name: str,
        noise_interp: callable,
        z_max: float = 1100.0,
    ):
        # Sky area is not strictly defined for noise only, but usually 4pi or f_sky * 4pi
        # We'll set it to 4pi for now
        super().__init__(name=name, sky_area=4 * np.pi)
        self._noise_interp = noise_interp
        # Create a dummy z array for Observable compatibility
        self.z = np.geomspace(0.01, z_max, 100)

    def noise_spectrum(self, ells: npt.ArrayLike) -> npt.NDArray:
        return self._noise_interp(ells)

    @classmethod
    def from_noise_file(
        cls,
        survey_name: str,
        input_dir: Path = DATA_DIR,
    ) -> "CMBLensingSurvey":
        if survey_name.upper() == "CMB_S4_REALISTIC":
            filename = CMBLensingNoiseData.CMB_S4_REALISTIC.fullpath(input_dir)
            data = pd.read_csv(filename, sep=r"\s+", escapechar="#")
            ell_data, noise_data = data.iloc[:, 0].values, data.iloc[:, -1].values
        elif survey_name.upper() == "CMB_S4_IDEAL":
            filename = CMBLensingNoiseData.CMB_S4_IDEAL.fullpath(input_dir)
            data = pd.read_csv(filename, sep=r"\s+", escapechar="#")
            ell_data, noise_data = data.iloc[:, 0].values, data.iloc[:, -1].values
        elif survey_name.upper() == "PLANCK":
            filename = CMBLensingNoiseData.PLANCK.fullpath(input_dir)
            data = pd.read_csv(filename, sep=r"\s+")
            ell_data, noise_data = data.iloc[:, 0].values, data.iloc[:, 1].values
        elif survey_name.upper() == "SO":
            filename = CMBLensingNoiseData.SO.fullpath(input_dir)
            data = pd.read_csv(filename, sep=r"\s+")
            ell_data, noise_data = data.iloc[:, 0].values, data.iloc[:, 7].values
        else:
            raise ValueError(f"Unrecognized survey {survey_name}")

        # Create interpolator
        spl = make_smoothing_spline(ell_data, noise_data)

        return cls(name=survey_name, noise_interp=spl)

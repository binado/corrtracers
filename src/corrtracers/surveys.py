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

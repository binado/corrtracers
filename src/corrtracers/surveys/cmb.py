from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Callable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.interpolate import make_smoothing_spline

from corrtracers.surveys.base import Survey, DATA_DIR


TWO_THIRDS = 0.67 * 4 * np.pi


def _get_cmb_s4_ideal_noise(filepath: Path) -> tuple[npt.NDArray, npt.NDArray]:
    data = pd.read_csv(filepath, sep=r"\s+", comment="#", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, -1].to_numpy()


def _get_cmb_s4_realistic_noise(filepath: Path) -> tuple[npt.NDArray, npt.NDArray]:
    data = pd.read_csv(filepath, sep=r"\s+", comment="#", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, -1].to_numpy()


def _get_planck_noise(filepath: Path) -> tuple[npt.NDArray, npt.NDArray]:
    data = pd.read_csv(filepath, sep=r"\s+", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()


def _get_so_noise(filepath: Path) -> tuple[npt.NDArray, npt.NDArray]:
    data = pd.read_csv(filepath, sep=r"\s+", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, 7].to_numpy()


@dataclass(frozen=True)
class CMBLensingNoiseDataMixin:
    label: str
    filepath: str
    survey_area: float
    _loader: Callable[[Path], tuple[npt.NDArray, npt.NDArray]]

    def fullpath(self, input_dir: Path = DATA_DIR) -> Path:
        filepath = input_dir / self.filepath
        if not filepath.exists():
            raise FileNotFoundError(
                f"File {filepath} not found for survey {self.label}"
            )

        return filepath

    def get_noise_data(
        self, input_dir: Path = DATA_DIR
    ) -> tuple[npt.NDArray, npt.NDArray]:
        fullpath = self.fullpath(input_dir=input_dir)
        _ells, noise = self._loader(fullpath)
        return _ells, noise


class CMBLensingNoiseData(CMBLensingNoiseDataMixin, Enum):
    CMB_S4_REALISTIC = (
        "CMB-S4 (realistic)",
        "nlkk_cmb_s4_realistic.dat",
        TWO_THIRDS,
        _get_cmb_s4_realistic_noise,
    )
    CMB_S4_IDEAL = (
        "CMB-S4 (ideal)",
        "nlkk_cmb_s4_ideal.dat",
        TWO_THIRDS,
        _get_cmb_s4_ideal_noise,
    )
    PLANCK = ("Planck", "nlkk_mv.dat", TWO_THIRDS, _get_planck_noise)
    SO = (
        "SO",
        "nlkk_v3_1_0_deproj0_SENS1_fsky0p4_it_lT30-3000_lP30-5000.dat",
        TWO_THIRDS,
        _get_so_noise,
    )


class CMBLensingSurvey(Survey):
    """
    CMB Lensing survey (for noise properties).
    """

    def __init__(
        self,
        name: str,
        ells: npt.ArrayLike,
        noise: npt.ArrayLike,
        sky_area: float = TWO_THIRDS,
    ):
        super().__init__(name=name, sky_area=sky_area)
        self._ells = np.atleast_1d(ells)
        self._noise = np.atleast_1d(noise)
        self._spline = make_smoothing_spline(self._ells, self._noise)

    def noise_spectrum(self, ells: npt.ArrayLike) -> npt.NDArray:
        return self._spline(ells)

    @classmethod
    def from_noise_file(
        cls,
        survey: str | CMBLensingNoiseData,
        input_dir: Path = DATA_DIR,
        sky_area: float = TWO_THIRDS,
    ) -> "CMBLensingSurvey":
        survey_data: CMBLensingNoiseData | None = None
        survey_name = survey.name if isinstance(survey, CMBLensingNoiseData) else survey
        for survey in CMBLensingNoiseData:
            if survey.name == survey_name:
                survey_data = survey
                break

        if survey_data is None:
            raise ValueError(f"Unrecognized survey {survey_name}")

        ell_data, noise_data = survey_data.get_noise_data(input_dir=input_dir)
        return cls(name=survey_name, ells=ell_data, noise=noise_data, sky_area=sky_area)

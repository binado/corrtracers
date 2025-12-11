from enum import Enum
from pathlib import Path
from typing import Tuple

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.interpolate import make_smoothing_spline

from .cosmology import BaseCosmology, SPEED_OF_LIGHT
from .surveys import DATA_DIR


class CMBLensingNoiseData(Enum):
    CMB_S4_REALISTIC = ("CMB-S4 (realistic)", "nlkk_cmb_s4_realistic.dat")
    CMB_S4_IDEAL = ("CMB-S4 (ideal)", "nlkk_cmb_s4_ideal.dat")
    PLANCK = ("Planck", "nlkk_mv.dat")
    SO = ("SO", "nlkk_v3_1_0_deproj0_SENS1_fsky0p4_it_lT30-3000_lP30-5000.dat")

    @property
    def label(self) -> str:
        return self.value[0]
    
    @property
    def filepath(self) -> str:
        return self.value[1]

    def fullpath(self, input_dir: Path = DATA_DIR) -> Path:
        filepath = input_dir / self.filepath
        if not filepath.exists():
            raise FileNotFoundError(f"File {filepath} not found for survey {self.name}")

        return filepath


def get_peculiar_velocity_tracer_noise(
    cosmo: BaseCosmology,
    survey_data: pd.DataFrame,
    alpha: float = 0.2,
) -> npt.NDArray:
    z_arr = survey_data["z"].to_numpy()
    nz_arr = survey_data["cz_hist"].to_numpy()
    chi_arr = cosmo.comoving_radial_distance(z_arr)

    # Compute cosmological quantities
    H_arr = cosmo.hubble_parameter(z_arr, units="default")  # km/s/Mpc

    # Convert dn/dz to dn/dchi
    dz_dchi = H_arr / SPEED_OF_LIGHT
    dn_dchi = nz_arr * dz_dchi

    # Compute window function: W_u = H * f * a * dn/dchi
    a_arr = 1.0 / (1.0 + z_arr)
    integrand = a_arr * H_arr * dn_dchi
    vstd = np.trapezoid(integrand, x=chi_arr)
    nbar = nz_arr.sum() / (4.0 * np.pi)
    return (alpha * vstd) ** 2 / nbar


def get_galaxy_clustering_tracer_noise(survey_data: pd.DataFrame) -> npt.NDArray:
    return survey_data["cz_hist"].sum() / (4.0 * np.pi)


def _get_cmb_s4_ideal_noise(input_dir: Path) -> Tuple[npt.NDArray, npt.NDArray]:
    fullpath = CMBLensingNoiseData.CMB_S4_IDEAL.fullpath(input_dir)
    data = pd.read_csv(fullpath, sep=r"\s+", comment="#", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, -1].to_numpy()


def _get_cmb_s4_realistic_noise(input_dir: Path) -> Tuple[npt.NDArray, npt.NDArray]:
    fullpath = CMBLensingNoiseData.CMB_S4_REALISTIC.fullpath(input_dir)
    data = pd.read_csv(fullpath, sep=r"\s+", comment="#", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, -1].to_numpy()


def _get_planck_noise(input_dir: Path) -> Tuple[npt.NDArray, npt.NDArray]:
    fullpath = CMBLensingNoiseData.PLANCK.fullpath(input_dir)
    data = pd.read_csv(fullpath, sep=r"\s+", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, 1].to_numpy()


def _get_so_noise(input_dir: Path) -> Tuple[npt.NDArray, npt.NDArray]:
    fullpath = CMBLensingNoiseData.SO.fullpath(input_dir)
    data = pd.read_csv(fullpath, sep=r"\s+", header=None)
    return data.iloc[:, 0].to_numpy(), data.iloc[:, 7].to_numpy()


def get_cmb_lensing_noise(
    ells: npt.NDArray, survey: str, input_dir: Path
) -> npt.NDArray:
    if survey.upper() == "CMB_S4_REALISTIC":
        _ells, noise = _get_cmb_s4_realistic_noise(input_dir)
    elif survey.upper() == "CMB_S4_IDEAL":
        _ells, noise = _get_cmb_s4_ideal_noise(input_dir)
    elif survey.upper() == "PLANCK":
        _ells, noise = _get_planck_noise(input_dir)
    elif survey.upper() == "SO":
        _ells, noise = _get_so_noise(input_dir)
    else:
        raise ValueError(f"Unrecognized survey {survey}")
    spl = make_smoothing_spline(_ells, noise)
    return spl(ells)


def compute_auto_covariance(
    ells: npt.NDArray,
    cl: npt.NDArray,
    noise: npt.NDArray,
    f_sky: float = 1,
) -> npt.NDArray:
    """Compute the Gaussian covariance for an auto-power spectrum.

    See Eq. (3.22) of https://arxiv.org/pdf/2301.08381.

    Parameters
    ----------
    ells : npt.NDArray
        Array of multipole moments.
    cl : npt.NDArray
        Array of power spectrum values.
    noise : npt.NDArray
        Array of noise power spectrum values.
    f_sky : float, optional
        Fraction of the sky observed, by default 1.

    Returns
    -------
    npt.NDArray
        Covariance array (diagonal elements of the covariance matrix).
    """
    pref = 2 / ((2 * ells + 1) * f_sky)
    cov = pref * (cl + noise) ** 2
    return cov


def compute_cross_covariance(
    ells: npt.NDArray,
    cl_1: npt.NDArray,
    cl_2: npt.NDArray,
    cl_12: npt.NDArray,
    noise_1: npt.NDArray | None = None,
    noise_2: npt.NDArray | None = None,
    noise_12: npt.NDArray | None = None,
    f_sky: float = 1,
) -> npt.NDArray:
    """Compute the Gaussian covariance for a cross-power spectrum.

    Parameters
    ----------
    ells : npt.NDArray
        Array of multipole moments.
    cl_1 : npt.NDArray
        Auto-power spectrum of tracer 1.
    cl_2 : npt.NDArray
        Auto-power spectrum of tracer 2.
    cl_12 : npt.NDArray
        Cross-power spectrum between tracers 1 and 2.
    noise_1 : npt.NDArray, optional
        Noise power spectrum for tracer 1.
    noise_2 : npt.NDArray, optional
        Noise power spectrum for tracer 2.
    noise_12 : npt.NDArray, optional
        Cross-noise power spectrum (usually zero).
    f_sky : float, optional
        Fraction of the sky observed, by default 1.

    Returns
    -------
    npt.NDArray
        Covariance array (diagonal elements of the covariance matrix).
    """
    pref = 2 / ((2 * ells + 1) * f_sky)
    if noise_1 is None:
        noise_1 = np.zeros_like(cl_1)
    if noise_2 is None:
        noise_2 = np.zeros_like(cl_2)
    if noise_12 is None:
        noise_12 = np.zeros_like(cl_12)

    cov = pref * ((cl_1 + noise_1) * (cl_2 + noise_2) + (cl_12 + noise_12) ** 2)
    return cov

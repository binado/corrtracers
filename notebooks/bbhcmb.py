# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
#   kernelspec:
#     display_name: corrtracers (3.12.9)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # BBH + CMB lensing Fisher analysis
#
# This notebook combines binary black hole (BBH) clustering with CMB lensing
# and runs a full Fisher matrix pipeline:
#
# - ET 2L + 2 CE gravitational-wave catalog
# - CMB lensing (configurable: Planck, SO, CMB-S4)
# - 5 years of observing time
# - Angular power spectra via FFTLog integration
# - Gaussian covariance, per-bin SNR, and Fisher forecasts
#
# Three multitracer Fisher analyses are computed:
# - `AA`: BBH auto-spectra
# - `AB`: BBH-CMB cross-spectra
# - `AA+AB`: correlated combination of BBH auto- and BBH-CMB cross-spectra
#
# This isolates how much CMB lensing cross-correlations tighten cosmological
# parameter constraints.

# %%
from __future__ import annotations

import logging
import os
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, Iterator, Sequence, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from IPython.display import display
from scipy.special import erf

from corrtracers.correlations import (
    AngularClIntegrator,
    FFTLogSourceTermIntegrator,
)
from corrtracers.cosmology import BaseCosmology, CAMBCosmology
from corrtracers.covariance import cl_matrix_covariance
from corrtracers.derivatives import angular_cl_derivatives
from corrtracers.fisher import FisherResult, parameter_multitracer_fisher_matrices
from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    GalaxyLensingKernel,
    Kernel,
    RSDKernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    Observable,
)
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import (
    CMBLensingNoiseData,
    CMBLensingSurvey,
    NumberCountsSurvey,
)
from corrtracers.utils import configure_logging

# %config InlineBackend.figure_format = "retina"


for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLAS_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")


configure_logging()
logger = logging.getLogger(__name__)


# %% [markdown]
# ## Settings and paper tables


# %%
class DetectorNetwork(StrEnum):
    ET_DELTA = "ET Delta"
    ET_2L = "ET 2L"
    ET_DELTA_LOC_CUT = "ET Delta (loc cut)"
    ET_2L_LOC_CUT = "ET 2L (loc cut)"
    ET_DELTA_1CE = "ET Delta + 1CE"
    ET_2L_1CE = "ET 2L + 1CE"
    ET_DELTA_2CE = "ET Delta + 2CE"
    ET_2L_2CE = "ET 2L + 2CE"

    def is_delta(self) -> bool:
        return self in (
            DetectorNetwork.ET_DELTA,
            DetectorNetwork.ET_DELTA_LOC_CUT,
            DetectorNetwork.ET_DELTA_1CE,
            DetectorNetwork.ET_DELTA_2CE,
        )

    def includes_ce(self) -> bool:
        return self in (
            DetectorNetwork.ET_DELTA_1CE,
            DetectorNetwork.ET_2L_1CE,
            DetectorNetwork.ET_DELTA_2CE,
            DetectorNetwork.ET_2L_2CE,
        )


def s_gw_z(network: DetectorNetwork) -> Callable[[np.ndarray], np.ndarray]:
    """Fiducial s_GW(z) from main.tex Table bias_GW (coefficients are s_GW * 10^3)."""

    if network.includes_ce():
        c = np.array([-5.59e-3, 29.2e-3, 3.44e-3, 2.58e-3])
    else:
        c = np.array([-8.3e-3, 45.4e-3, 13.6e-3, -2.04e-3])

    def eval_s(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return c[0] + c[1] * z + c[2] * z**2 + c[3] * z**3

    return eval_s


# %%
def get_current_dir() -> Path:
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()


ROOT_DIR = get_current_dir().parent


@dataclass(frozen=True)
class NotebookSettings:
    output_dir: Path = ROOT_DIR / "outputs/bbhcmb"
    input_dir: Path = ROOT_DIR / "inputs"
    zmin: float = 1.0e-3
    zmax: float = 8.0
    zmax_camb: float = 1200.0
    n_z_gw: int = 1536
    n_z_cmb: int = 1024
    n_k: int = 512
    lmin: int = 5
    lmax: int = 1100
    kmin: float = 1.0e-4
    kmax: float = 20.0
    relative_finite_difference: float = 1.0e-3
    observation_time_years: float = 5.0
    gw_sigma_ln_dL_floor: float = 0.05
    gw_sigma_ln_dL_slope: float = 0.025
    gw_sigma_ln_dL_cap: float = 0.14
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE
    cmb_survey: CMBLensingNoiseData = CMBLensingNoiseData.SO
    include_rsd: bool = True
    include_galaxy_lensing: bool = True


settings = NotebookSettings(
    cmb_survey=CMBLensingNoiseData.SO,
    include_rsd=False,
    include_galaxy_lensing=False,
    observation_time_years=5.0,
    output_dir=ROOT_DIR / "outputs/bbhcmb",
)
settings.output_dir.mkdir(parents=True, exist_ok=True)

GW_BIAS_A = 1.20
GW_BIAS_GAMMA = 0.59


# %% [markdown]
# ## Fiducial cosmology and grids


# %%
cosmology_params = CosmologyParams.from_dict(
    {
        "h": 0.674,
        "Omega_b_h2": 0.02237,
        "Omega_c_h2": 0.1200,
        "A_s": 2.10e-9,
        "n_s": 0.965,
        "N_eff": 3.046,
        "m_nu": 0.06,
        "Omega_k": 0.0,
        "w0": -1.0,
        "wa": 0.0,
    }
)

for param_name in ("h", "Omega_b", "Omega_c", "A_s", "n_s"):
    getattr(cosmology_params, param_name).is_active = True

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=settings.zmin,
    zmax=max(settings.zmax, settings.zmax_camb),
    kmax=settings.kmax,
    lmax=settings.lmax,
    npoints=settings.n_k,
)

as_param = Parameter(
    name="A_s",
    value=1e9 * cosmology_params.A_s.value,
    parameter_type="cosmology",
    latex_label="10^9 A_s",
    bounds=(0, np.inf),
    is_active=True,
)

active_cosmology_params = [
    cosmology_params.h,
    cosmology_params.Omega_b,
    cosmology_params.Omega_c,
    as_param,
    cosmology_params.n_s,
]

ells = np.arange(settings.lmin, settings.lmax + 1, dtype=int)
k = np.geomspace(settings.kmin, settings.kmax, settings.n_k)


# %% [markdown]
# ## GW data tables


# %%
# Data for Table 1: Coefficients of the parametric fit to the observed distribution of GW sources
table_1_columns = [
    "Detector_network",
    "N_GW_obs",
    "A",  # Gpc^{-1}
    "d_L0",  # Gpc
    "alpha",
    "beta",
]

table_1_data = [
    [DetectorNetwork.ET_DELTA, 5.3e4, 330.897, 6.352, 1.697, 0.922],
    [DetectorNetwork.ET_2L, 6.1e4, 155.232, 3.466, 2.152, 0.765],
    [DetectorNetwork.ET_DELTA_LOC_CUT, 1.05e4, 99.0, 6.89, 1.25, 0.97],
    [DetectorNetwork.ET_2L_LOC_CUT, 1.7e4, 61.34, 1.97, 1.93, 0.7],
    [DetectorNetwork.ET_DELTA_1CE, 1.0e5, 69.695, 1.79, 2.539, 0.658],
    [DetectorNetwork.ET_2L_1CE, 1.03e5, 626.25, 1.533, 2.619, 0.658],
    [DetectorNetwork.ET_DELTA_2CE, 1.1e5, 40.143, 1.364, 2.693, 0.625],
    [DetectorNetwork.ET_2L_2CE, 1.12e5, 412.11, 1.244, 2.729, 0.614],
]

df_table_1_gw = pd.DataFrame(table_1_data, columns=table_1_columns).set_index(
    "Detector_network"
)
# Convert to Mpc^{-1} and Mpc
df_table_1_gw["A"] = df_table_1_gw["A"] * 1e-3
df_table_1_gw["d_L0"] = df_table_1_gw["d_L0"] * 1e3

GW_DNDL_A = df_table_1_gw.loc[settings.network, "A"]
GW_DNDL_SCALE = df_table_1_gw.loc[settings.network, "d_L0"]
GW_DNDL_ALPHA = df_table_1_gw.loc[settings.network, "alpha"]
GW_DNDL_BETA = df_table_1_gw.loc[settings.network, "beta"]

# Data for Table 3: ET Delta Configuration
table_3_columns = [
    "z_min",
    "z_max",
    "k_NL_max",
    "l_NL_max",
    f"{DetectorNetwork.ET_DELTA}_l_damp",
    f"{DetectorNetwork.ET_DELTA}_l_LOC_max",
    f"{DetectorNetwork.ET_DELTA_LOC_CUT}_l_damp",
    f"{DetectorNetwork.ET_DELTA_LOC_CUT}_l_LOC_max",
    f"{DetectorNetwork.ET_DELTA_1CE}_l_damp",
    f"{DetectorNetwork.ET_DELTA_1CE}_l_LOC_max",
    f"{DetectorNetwork.ET_DELTA_2CE}_l_damp",
    f"{DetectorNetwork.ET_DELTA_2CE}_l_LOC_max",
]

table_3_data = [
    [0.0, 0.3, 0.117, 130, 50, 634, 108, 726, 677, np.nan, 1040, np.nan],
    [0.3, 0.38, 0.122, 171, 31, 294, 85, 304, 401, np.nan, 573, np.nan],
    [0.38, 0.47, 0.128, 214, 20, 259, 65, 305, 306, 950, 416, np.nan],
    [0.47, 0.55, 0.135, 263, 19, 223, 74, 241, 286, 740, 395, 897],
    [0.55, 0.63, 0.142, 315, 22, 171, 68, 238, 235, 628, 325, 836],
    [0.63, 0.72, 0.150, 373, 20, 172, 62, 197, 221, 572, 298, 755],
    [0.72, 0.8, 0.158, 431, 17, 159, 60, 195, 195, 507, 264, 657],
    [0.8, 0.9, 0.166, 495, 17, 150, 61, 180, 167, 459, 229, 578],
    [0.9, 1.0, 0.176, 568, 16, 130, 56, 172, 155, 415, 210, 535],
    [1.0, 1.1, 0.187, 654, 15, 117, 56, 155, 140, 378, 192, 469],
    [1.1, 1.22, 0.200, 750, 14, 113, 54, 143, 129, 344, 174, 432],
    [1.22, 1.41, 0.217, 880, 14, 99, 52, 128, 114, 300, 154, 378],
    [1.41, 2.5, 0.241, 1068, 12, 80, 48, 107, 83, 229, 110, 285],
    [2.5, 3.2, np.nan, np.nan, 10, 69, 46, 98, 62, 161, 80, 195],
    [3.2, 4.2, np.nan, np.nan, 10, 62, 46, 86, 51, 131, 66, 158],
    [4.2, 8.0, np.nan, np.nan, 8, 49, 43, 74, 38, 102, 49, 122],
]

df_table_3 = pd.DataFrame(table_3_data, columns=table_3_columns)


# Data for Table 4: ET 2L Configuration
table_4_columns = [
    "z_min",
    "z_max",
    "k_NL_max",
    "l_NL_max",
    f"{DetectorNetwork.ET_2L}_l_damp",
    f"{DetectorNetwork.ET_2L}_l_LOC_max",
    f"{DetectorNetwork.ET_2L_LOC_CUT}_l_damp",
    f"{DetectorNetwork.ET_2L_LOC_CUT}_l_LOC_max",
    f"{DetectorNetwork.ET_2L_1CE}_l_damp",
    f"{DetectorNetwork.ET_2L_1CE}_l_LOC_max",
    f"{DetectorNetwork.ET_2L_2CE}_l_damp",
    f"{DetectorNetwork.ET_2L_2CE}_l_LOC_max",
]

table_4_data = [
    [0.0, 0.3, 0.117, 130, 165, 718, 179, 732, 877, np.nan, 1200, np.nan],
    [0.3, 0.38, 0.122, 171, 83, 395, 104, 400, 479, np.nan, 634, np.nan],
    [0.38, 0.47, 0.128, 214, 63, 399, 91, 413, 345, np.nan, 471, np.nan],
    [0.47, 0.55, 0.135, 263, 52, 287, 73, 308, 327, 822, 445, np.nan],
    [0.55, 0.63, 0.142, 315, 51, 207, 76, 224, 270, 751, 374, 935],
    [0.63, 0.72, 0.150, 373, 51, 224, 73, 229, 256, 697, 345, 861],
    [0.72, 0.8, 0.158, 431, 40, 241, 68, 255, 223, 625, 299, 756],
    [0.8, 0.9, 0.166, 495, 39, 196, 63, 209, 192, 551, 268, 679],
    [0.9, 1.0, 0.176, 568, 37, 184, 57, 215, 172, 487, 239, 612],
    [1.0, 1.1, 0.187, 654, 33, 161, 57, 182, 159, 462, 219, 546],
    [1.1, 1.22, 0.200, 750, 29, 141, 53, 162, 149, 414, 197, 497],
    [1.22, 1.41, 0.217, 880, 26, 135, 53, 169, 127, 355, 175, 441],
    [1.41, 2.5, 0.241, 1068, 20, 105, 49, 135, 94, 268, 125, 324],
    [2.5, 3.2, np.nan, np.nan, 15, 87, 49, 116, 70, 190, 92, 226],
    [3.2, 4.2, np.nan, np.nan, 13, 78, 48, 110, 58, 154, 75, 180],
    [4.2, 8.0, np.nan, np.nan, 9, 58, 46, 89, 43, 117, 56, 138],
]

df_table_4 = pd.DataFrame(table_4_data, columns=table_4_columns)

gw_data_df = df_table_3 if settings.network.is_delta() else df_table_4

binning_df = gw_data_df[["z_min", "z_max"]].copy()
binning_df.loc[binning_df["z_min"] < settings.zmin, "z_min"] = settings.zmin
binning_df.set_index(
    pd.RangeIndex(start=1, stop=len(binning_df) + 1, name="Distance bin"), inplace=True
)
binning_df["ell_damp"] = gw_data_df[f"{settings.network}_l_damp"].to_numpy()
binning_df["ell_LOC_max"] = gw_data_df[f"{settings.network}_l_LOC_max"].to_numpy()
binning_df["ell_NL_max"] = gw_data_df["l_NL_max"].to_numpy()
binning_df["ell_max_bbh"] = binning_df[["ell_LOC_max", "ell_NL_max"]].min(
    axis=1, skipna=True
)
binning_df.drop(columns=["ell_LOC_max", "ell_NL_max"], inplace=True)
binning_df.style.format(precision=2)

# %% [markdown]
# #### Assigning values of $\ell_\mathrm{min}$ and distance uncertainty


# %%
_gw_ell_min_redshift = np.array([0.5, 0.75, 1.25])
_gw_ell_min_values = np.array([5, 10, 15, 20])
_gw_redshift_bin_centers = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
_gw_ell_min_indices = np.searchsorted(_gw_ell_min_redshift, _gw_redshift_bin_centers)
_gw_ell_min_values_for_bins = _gw_ell_min_values[_gw_ell_min_indices]
binning_df["ell_min"] = _gw_ell_min_values_for_bins

# GW distance uncertainty (rough estimates from paper Figure 9)
_gw_distance_plot_edges = np.array([1_000, 5_000, 15_000])
_gw_distance_plot_uncertainties = np.array([0.001, 0.01, 0.03, 0.1])

_gw_redshift_bin_centers = 0.5 * (
    gw_data_df["z_min"].to_numpy() + gw_data_df["z_max"].to_numpy()
)
_gw_distance_bin_centers = cosmology.luminosity_distance(_gw_redshift_bin_centers)
_gw_uncertainty_indices = np.searchsorted(
    _gw_distance_plot_edges, _gw_distance_bin_centers
)
_gw_distance_bin_uncertainties = _gw_distance_plot_uncertainties[
    _gw_uncertainty_indices
]
binning_df["relative_uncertainty_distance"] = _gw_distance_bin_uncertainties

z_gw = np.linspace(settings.zmin, binning_df["z_max"].max(), settings.n_z_gw)

binning_df.style.format(precision=3)


# %% [markdown]
# ## Window function


# %%
@dataclass
class LogNormalWindowFunction:
    """
    Implements the log-normal window function in Eq. (2.17) of the paper.
    """

    sigma_relative: float
    _SQRT_2 = np.sqrt(2.0)

    def u(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.log(x) - np.log(y)) / self.sigma_relative / self._SQRT_2

    def __call__(self, x: np.ndarray, xmin: float, xmax: float) -> np.ndarray:
        xmin_as_arr = np.array(xmin)
        xmax_as_arr = np.array(xmax)
        u_hi = self.u(xmax_as_arr, x)
        u_lo = self.u(xmin_as_arr, x)
        pdf = 0.5 * (erf(u_hi) - erf(u_lo))
        return pdf


# %% [markdown]
# ## GW distance binning


# %%
def dndl(
    luminosity_distance: np.ndarray, a: float, scale: float, alpha: float, beta: float
) -> np.ndarray:
    """
    dN/dd_L for gravitational-wave sources.

    Implements Eq. (3.1) of the paper.
    """
    x = luminosity_distance / scale
    return a * np.power(x, alpha) * np.exp(-np.power(x, beta))


@dataclass
class BBHNumberDensity:
    a: float
    scale: float
    alpha: float
    beta: float
    observation_time_years: float

    def dndl(self, luminosity_distance: np.ndarray) -> np.ndarray:
        return self.observation_time_years * dndl(
            luminosity_distance,
            a=self.a,
            scale=self.scale,
            alpha=self.alpha,
            beta=self.beta,
        )

    def __call__(self, redshift: np.ndarray, cosmology: BaseCosmology) -> np.ndarray:
        dl = cosmology.luminosity_distance(redshift)
        dndl = self.dndl(dl)
        ddl_dz = np.gradient(dl, redshift)
        return dndl * ddl_dz

    def total_number_of_sources(
        self, redshift: np.ndarray, cosmology: BaseCosmology
    ) -> float:
        dl = cosmology.luminosity_distance(redshift)
        dndl = self.dndl(dl)
        return np.trapezoid(dndl, x=dl).item()


# %% [markdown]
# Bias for GWs:


# %%
def bias_gw(z: np.ndarray, a: float, gamma: float) -> np.ndarray:
    """
    Bias parameter for gravitational-wave sources.

    Implements Eq. (C.2) of the paper.
    """
    return a * (1.0 + z) ** gamma


@dataclass
class BBHBias:
    a: float
    gamma: float

    def __call__(self, redshift: np.ndarray) -> np.ndarray:
        return bias_gw(redshift, a=self.a, gamma=self.gamma)


# %% [markdown]
# Binning:


# %%
def sky_area_uncertainty_deg2_from_ell_damp(ell_damp: float) -> float:
    """See Eq. (D.11) of paper."""
    area_sr = np.pi**1.5 / ell_damp**2
    return float(area_sr / (np.pi / 180.0) ** 2)


@dataclass
class BBHBin:
    index: int
    z_min: float
    z_max: float
    ell_min: int
    ell_max: int
    ell_damp: float
    number_density: BBHNumberDensity
    bias: BBHBias
    window_function: LogNormalWindowFunction

    @property
    def z_center(self) -> float:
        return 0.5 * (self.z_min + self.z_max)

    def bias_parameter(self) -> Parameter:
        z_center = np.asarray(self.z_center)
        return Parameter(
            name=f"b_bin{self.index}",
            latex_label=f"b_{{bin {self.index}}}",
            value=self.bias(z_center).item(),
            bounds=(0.0, np.inf),
            parameter_type="bias",
        )

    def windowed_dndl(
        self, z: np.ndarray, cosmology: BaseCosmology, normalize: bool = True
    ) -> tuple[np.ndarray, np.ndarray]:
        dl = cosmology.luminosity_distance(z)
        dndl = self.number_density.dndl(dl)
        window = self.window_function(
            x=dl,
            xmin=cosmology.luminosity_distance(self.z_min).item(),
            xmax=cosmology.luminosity_distance(self.z_max).item(),
        )
        dndl *= window
        if normalize:
            norm = np.trapezoid(dndl, x=dl)
            if norm > 0:
                dndl /= norm
        return dndl, np.gradient(dl, z)

    def windowed_nz(
        self, z: np.ndarray, cosmology: BaseCosmology, normalize: bool = True
    ) -> np.ndarray:
        dndl, ddl_dz = self.windowed_dndl(z, cosmology, normalize=normalize)
        nz_windowed = dndl * ddl_dz
        return nz_windowed

    def to_kernel(
        self, z: np.ndarray, cosmology: BaseCosmology, bias: Parameter | None = None
    ) -> DensityKernel:
        nz_windowed = self.windowed_nz(z, cosmology, normalize=False)
        if bias is None:
            bias = self.bias_parameter()
        return DensityKernel(z, nz_windowed, bias)

    def to_observable(
        self,
        z: np.ndarray,
        cosmology: BaseCosmology,
        bias: Parameter | None = None,
        include_rsd: bool = False,
        include_galaxy_lensing: bool = False,
        s: Parameter | None = None,
    ) -> BinaryBlackHoleClustering:
        nz = self.windowed_nz(z, cosmology, normalize=False)
        kernel = self.to_kernel(z, cosmology, bias=bias)
        kernels = cast(list[Kernel], [kernel])
        sky_area = sky_area_uncertainty_deg2_from_ell_damp(self.ell_damp)
        survey = NumberCountsSurvey(
            name=f"BBH bin {self.index}",
            z=z,
            nz=nz,
            sky_area=4.0 * np.pi,
        )
        if include_rsd:
            kernels.append(RSDKernel.from_survey(survey))
        if include_galaxy_lensing:
            if s is None:
                raise ValueError("s is required when include_galaxy_lensing is True.")
            kernels.append(GalaxyLensingKernel.from_survey(survey, s=s))
        return BinaryBlackHoleClustering(
            survey,
            kernels,
            ell_min=self.ell_min,
            ell_max=self.ell_max,
            sky_area_uncertainty=sky_area,
        )


# %% [markdown]
# ### Creating GW observables


# %%
def create_binary_black_hole_observables(
    z: np.ndarray,
    z_min: np.ndarray,
    z_max: np.ndarray,
    cosmology: BaseCosmology,
    number_density: BBHNumberDensity,
    bias: BBHBias,
    relative_distance_uncertainty_per_bin: np.ndarray,
    ell_min: np.ndarray,
    ell_max: np.ndarray,
    ell_damp: np.ndarray,
    network: DetectorNetwork,
    include_rsd: bool = False,
    include_galaxy_lensing: bool = False,
) -> tuple[list[BBHBin], list[Parameter], list[BinaryBlackHoleClustering]]:
    z_center = 0.5 * (z_min + z_max)
    nbins = z_center.shape[0]

    bbh_bins: list[BBHBin] = []
    iter = zip(range(nbins), z_min, z_max, ell_min, ell_max, ell_damp)
    for i, z_min_i, z_max_i, ell_min_i, ell_max_i, ell_damp_i in iter:
        window_function = LogNormalWindowFunction(
            sigma_relative=relative_distance_uncertainty_per_bin[i].item()
        )
        bbh_bins.append(
            BBHBin(
                index=i,
                z_min=z_min_i,
                z_max=z_max_i,
                ell_min=ell_min_i,
                ell_max=ell_max_i,
                ell_damp=ell_damp_i,
                number_density=number_density,
                bias=bias,
                window_function=window_function,
            )
        )

    bias_parameters = [bin.bias_parameter() for bin in bbh_bins]
    s_gw = s_gw_z(network)
    s_parameters: list[Parameter] | None = None
    if include_galaxy_lensing:
        s_parameters = [
            Parameter(
                name=f"s_bbh_{bin.index}",
                latex_label=rf"s^{{\mathrm{{GW}}}}_{{{bin.index}}}",
                value=float(s_gw(np.array([bin.z_center]))[0]),
                parameter_type="bias",
                is_active=False,
            )
            for bin in bbh_bins
        ]
    observables = [
        bin.to_observable(
            z,
            cosmology=cosmology,
            bias=param,
            include_rsd=include_rsd,
            include_galaxy_lensing=include_galaxy_lensing,
            s=s_parameters[i] if s_parameters is not None else None,
        )
        for i, (bin, param) in enumerate(zip(bbh_bins, bias_parameters))
    ]

    return bbh_bins, bias_parameters, observables


# %%
bias_bbh = BBHBias(a=GW_BIAS_A, gamma=GW_BIAS_GAMMA)
number_density_bbh = BBHNumberDensity(
    a=GW_DNDL_A,
    scale=GW_DNDL_SCALE,
    alpha=GW_DNDL_ALPHA,
    beta=GW_DNDL_BETA,
    observation_time_years=settings.observation_time_years,
)
bins_bbh, bias_parameters_bbh, observables_bbh = create_binary_black_hole_observables(
    z=z_gw,
    z_min=binning_df["z_min"].to_numpy(),
    z_max=binning_df["z_max"].to_numpy(),
    cosmology=cosmology,
    number_density=number_density_bbh,
    bias=bias_bbh,
    relative_distance_uncertainty_per_bin=binning_df[
        "relative_uncertainty_distance"
    ].to_numpy(),
    ell_min=binning_df["ell_min"].to_numpy(),
    ell_max=binning_df["ell_max_bbh"].to_numpy(),
    ell_damp=binning_df["ell_damp"].to_numpy(),
    network=settings.network,
    include_rsd=settings.include_rsd,
    include_galaxy_lensing=settings.include_galaxy_lensing,
)

_total_number_gw_sources = number_density_bbh.total_number_of_sources(z_gw, cosmology)
print(f"Total number of GW sources: {_total_number_gw_sources:.3e}")


# %% [markdown]
# ## CMB lensing tracer


# %%
z_star = cosmology.z_star
z_arr_cmb = np.geomspace(settings.zmin, z_star, settings.n_z_cmb)
chi_arr_cmb = cosmology.comoving_radial_distance(z_arr_cmb)

survey_k = CMBLensingSurvey.from_noise_file(
    settings.cmb_survey,
    input_dir=settings.input_dir,
)
kernel_k = CMBLensingKernel(z_star=z_star, fftlog_high_chi_taper_width=0.04)
tracer_k = CMBLensing(
    survey=survey_k,
    z_star=z_star,
    zmin=float(z_arr_cmb[0]),
    npoints=len(z_arr_cmb),
)

_noise_spectrum_k = tracer_k.noise_spectrum(np.array([100.0]), cosmology)
print(f"CMB lensing: z_star={z_star:.2f}, Noise(L=100)={_noise_spectrum_k[0]:.2e}")

fig, ax = plt.subplots(1, 1, figsize=(6, 4))
ax.semilogx(chi_arr_cmb, tracer_k.window_function(cosmology, chi_arr_cmb))
ax.set_xlabel(r"$\chi$ (Mpc)")
ax.set_ylabel(r"$W(\chi)$")
ax.set_title("CMB lensing window")
fig.tight_layout()


# %% [markdown]
# ## Visualizing GW bins


# %%
def plot_gw_bins(
    z_gw: np.ndarray,
    gw_bins: list[BBHBin],
    cosmology: BaseCosmology,
    *,
    output_file: Path | None = None,
):
    fig, ax = plt.subplots(1, 1, figsize=(8, 5))

    dl_gw = cosmology.luminosity_distance(z_gw)
    dl_gw_gpc = 1e-3 * dl_gw
    gw_dndl = gw_bins[0].number_density.dndl(dl_gw)

    ax.set_xscale("log")
    ax.semilogx(
        dl_gw_gpc, gw_dndl, color="black", lw=2, label="overall dN/dd_L", ls="--"
    )

    ngw_window = 0.0
    for gw_bin in gw_bins:
        windowed, _ = gw_bin.windowed_dndl(z_gw, cosmology, normalize=False)
        ngw_window += np.trapezoid(windowed, x=dl_gw).item()
        ax.semilogx(dl_gw_gpc, windowed, alpha=0.85)

        dl_edge = cosmology.luminosity_distance(np.array([gw_bin.z_min]))[0]
        ax.axvline(dl_edge * 1e-3, color="0.8", lw=0.8, ls="--")

    def dl_to_z(dl: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(dl), dl_gw_gpc, z_gw)

    def z_to_dl(z: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(z), z_gw, dl_gw_gpc)

    ax_z = ax.secondary_xaxis("top", functions=(dl_to_z, z_to_dl))
    ax_z.set_xlabel(r"$z$")

    ax.set(
        xlabel=r"$d_L \, \mathrm{[Gpc]}$",
        ylabel=r"$dN/dd_L$",
        title="GW bins with distance smearing",
    )
    ax.set_xlim(left=4e-1, right=1e2)

    ax.legend()
    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, dpi=300)

    ngw = gw_bins[0].number_density.total_number_of_sources(z_gw, cosmology)
    print(f"GW total sources: {ngw:.3e}")
    print(f"GW windowed sources: {ngw_window:.3e}")


plot_gw_bins(
    z_gw=z_gw,
    gw_bins=bins_bbh,
    cosmology=cosmology,
)


# %% [markdown]
# ## Angular power spectra


# %%
observables = observables_bbh + [tracer_k]

kernel_integrator = FFTLogSourceTermIntegrator(bias=0.1, lowring=True, padding_factor=3)
angular_cl_integrator = AngularClIntegrator(
    observables, ells, k, cosmology, integrator=kernel_integrator
)
cl_matrix_full = angular_cl_integrator.angular_cl_matrix(include_noise=True)
cl_matrix_full_no_noise = angular_cl_integrator.angular_cl_matrix(include_noise=False)
cl_kernel_matrix_full_no_noise = angular_cl_integrator.angular_cl_kernel_matrix()
f_sky_per_observable = np.array([obs.f_sky for obs in observables])
covariance_full = cl_matrix_covariance(
    cl_matrix_full, ells, f_sky_per_observable=f_sky_per_observable
)
covariance_full_no_noise = cl_matrix_covariance(
    cl_matrix_full_no_noise, ells, f_sky_per_observable=f_sky_per_observable
)


# %% [markdown]
# #### Plotting $C_\ell$


# %%
def plot_cells(
    cl_matrix: np.ndarray,
    cl_kernel_matrix: np.ndarray,
    covariance_matrix: np.ndarray,
    ells: np.ndarray,
    i: int,
    j: int,
    title: str,
    *,
    kernels: Sequence[Kernel],
    kernel_to_observable_mapping: np.ndarray,
    ell_max: float | None = None,
) -> None:
    def kernel_name(kernel: Kernel) -> str:
        if isinstance(kernel, CMBLensingKernel):
            return "CMB lensing"
        if isinstance(kernel, DensityKernel):
            return "density"
        return kernel.__class__.__name__

    def observable_kernel_indices(observable_index: int) -> np.ndarray:
        return np.flatnonzero(kernel_to_observable_mapping == observable_index)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    plot_specs = [
        (r"$C_\ell^{bb}$", i, i),
        (r"$C_\ell^{\kappa\kappa}$", j, j),
        (r"$C_\ell^{b\kappa}$", i, j),
    ]

    for ax, (panel_title, i_obs, j_obs) in zip(axes, plot_specs, strict=True):
        left_indices = observable_kernel_indices(i_obs)
        right_indices = observable_kernel_indices(j_obs)
        for ka in left_indices:
            for kb in right_indices:
                contribution = cl_kernel_matrix[:, ka, kb]
                label = f"{kernel_name(kernels[ka])} - {kernel_name(kernels[kb])}"
                ax.semilogy(ells, np.abs(contribution), lw=1.5, label=label)

        signal = cl_matrix[:, i_obs, j_obs]
        sigma = np.sqrt(covariance_matrix[:, i_obs, j_obs, i_obs, j_obs])
        up, down = signal + sigma, signal - sigma
        ax.fill_between(
            ells,
            up,
            down,
            color="tab:orange",
            alpha=0.25,
            label="1 sigma error (total)",
        )
        ax.set_title(panel_title)
        ax.set_xlabel(r"$\ell$")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel(r"$C_\ell$")
    if ell_max is not None:
        axes[0].set_xlim(left=0, right=ell_max)

    handles, labels = [], []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        handles.extend(ax_handles)
        labels.extend(ax_labels)

    unique_handles = []
    unique_labels = []
    seen: set[str] = set()
    for handle, label in zip(handles, labels):
        if label in seen:
            continue
        seen.add(label)
        unique_handles.append(handle)
        unique_labels.append(label)

    fig.legend(
        unique_handles,
        unique_labels,
        loc="upper center",
        ncol=4,
        fontsize="small",
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.90))


# %%
_i_bbh = 9
_i_cmb = len(observables_bbh)
plot_cells(
    cl_matrix_full_no_noise,
    cl_kernel_matrix_full_no_noise,
    covariance_full,
    ells,
    _i_bbh,
    _i_cmb,
    f"BBH bin {_i_bbh} cross CMB lensing",
    kernels=angular_cl_integrator.kernels,
    kernel_to_observable_mapping=angular_cl_integrator.kernel_to_observable_mapping,
    ell_max=300,
)


# %% [markdown]
# ## SNR


# %%
def compute_per_bin_snr_squared(
    cl_matrix: np.ndarray,
    covariance_matrix: np.ndarray,
) -> np.ndarray:
    cl_matrix_sq = cl_matrix**2
    cl_covariance_diag = np.einsum("...ijij->...ij", covariance_matrix)
    return cl_matrix_sq / cl_covariance_diag


def sum_snr_multipoles(
    per_bin_snr_squared: np.ndarray,
    binning_df: pd.DataFrame,
    ells: np.ndarray,
    *,
    lmin: int,
    lmax: int,
) -> np.ndarray:
    # BBH bins first, then CMB lensing at the last index
    ell_min_bbh = binning_df["ell_min"].to_numpy()
    ell_max_bbh = binning_df["ell_max_bbh"].to_numpy()
    ell_min_all = np.concatenate([ell_min_bbh, [float(lmin)]])
    ell_max_all = np.concatenate([ell_max_bbh, [float(lmax)]])
    mask = np.logical_and(
        ells[:, None] >= ell_min_all[None, :], ells[:, None] <= ell_max_all[None, :]
    )
    square_mask = mask[..., np.newaxis] * mask[:, np.newaxis, :]
    return (per_bin_snr_squared * square_mask).sum(axis=0)


# %%
def plot_per_bin_snr(
    snr_squared: np.ndarray,
    binning_df: pd.DataFrame,
    cosmology: BaseCosmology,
    *,
    output_file: Path | None = None,
):
    fig, (ax_bb, ax_bk, ax_kk) = plt.subplots(1, 3, figsize=(24, 6))
    cmap_choice = "hot"

    n_bbh = len(binning_df)
    i_cmb = n_bbh

    snr_bb_bb = snr_squared[:n_bbh, :n_bbh]
    snr_bb_cmb = snr_squared[:n_bbh, i_cmb]
    snr_cmb_cmb = snr_squared[i_cmb, i_cmb]

    snr_tot_bb = np.sqrt(snr_bb_bb.sum())
    snr_tot_bk = np.sqrt(snr_bb_cmb.sum())
    snr_tot_kk = np.sqrt(snr_cmb_cmb)

    snr_bb_bb = np.sqrt(snr_bb_bb)

    z_center = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
    dl_bins_mpc = cosmology.luminosity_distance(z_center.to_numpy())
    dl_bins_gpc = dl_bins_mpc / 1.0e3

    # --- LEFT: BBH-BBH ---
    im0 = ax_bb.imshow(snr_bb_bb, origin="lower", cmap=cmap_choice, aspect="auto")
    ax_bb.set_title("BBH - BBH", fontsize=14, pad=10)
    ax_bb.set_xlabel("$d_L$ [Gpc]", fontsize=12)
    ax_bb.set_ylabel("$d_L$ [Gpc]", fontsize=12)
    ax_bb.set_xticks(np.arange(n_bbh))
    ax_bb.set_xticklabels(np.round(dl_bins_gpc, 2), rotation=45)
    ax_bb.set_yticks(np.arange(n_bbh))
    ax_bb.set_yticklabels(np.round(dl_bins_gpc, 2))
    cbar0 = fig.colorbar(im0, ax=ax_bb, fraction=0.046, pad=0.04)
    cbar0.set_label("SNR", fontsize=12)
    ax_bb.text(
        0.05,
        0.95,
        f"$\\mathrm{{SNR}}_{{\\mathrm{{total}}}} = {snr_tot_bb:.2f}$",
        transform=ax_bb.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"),
    )

    # --- CENTER: BBH-CMB ---
    im1 = ax_bk.imshow(
        snr_bb_cmb[:, None], origin="lower", cmap=cmap_choice, aspect="auto"
    )
    ax_bk.set_title("BBH - CMB $\\kappa$", fontsize=14, pad=10)
    ax_bk.set_xlabel("CMB $\\kappa$", fontsize=12)
    ax_bk.set_ylabel("$d_L$ [Gpc]", fontsize=12)
    ax_bk.set_xticks([0])
    ax_bk.set_xticklabels(["$\\kappa$"])
    ax_bk.set_yticks(np.arange(n_bbh))
    ax_bk.set_yticklabels(np.round(dl_bins_gpc, 2))
    cbar1 = fig.colorbar(im1, ax=ax_bk, fraction=0.046, pad=0.04)
    cbar1.set_label("SNR", fontsize=12)
    ax_bk.text(
        0.05,
        0.95,
        f"$\\mathrm{{SNR}}_{{\\mathrm{{total}}}} = {snr_tot_bk:.2f}$",
        transform=ax_bk.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"),
    )

    # --- RIGHT: CMB-CMB ---
    ax_kk.text(
        0.5,
        0.5,
        f"CMB $\\kappa$ auto SNR = {snr_tot_kk:.2f}",
        transform=ax_kk.transAxes,
        fontsize=14,
        ha="center",
        va="center",
    )
    ax_kk.set_title("CMB $\\kappa$ - CMB $\\kappa$", fontsize=14, pad=10)
    ax_kk.axis("off")

    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, bbox_inches="tight", dpi=300)


# %%
_snr_squared = compute_per_bin_snr_squared(cl_matrix_full_no_noise, covariance_full)
_snr_squared_summed = sum_snr_multipoles(
    _snr_squared, binning_df, ells, lmin=settings.lmin, lmax=settings.lmax
)
plot_per_bin_snr(
    snr_squared=_snr_squared_summed,
    binning_df=binning_df,
    cosmology=cosmology,
)


# %% [markdown]
# ## Fisher matrix analyses


# %%
def make_cosmology_context(
    base_params: CosmologyParams,
) -> Callable[[str, float], AbstractContextManager[CAMBCosmology]]:
    @contextmanager
    def with_cosmology(param_name: str, param_value: float) -> Iterator[CAMBCosmology]:
        if param_name not in CosmologyParams.param_names():
            raise ValueError(f"Unknown cosmological parameter {param_name!r}.")
        elif param_name == "A_s":
            param = base_params.A_s
            clipped = float(
                np.clip(
                    1e-9 * param_value,
                    param.bounds[0],
                    param.bounds[1],
                )
            )
        else:
            param = getattr(base_params, param_name)
            clipped = float(np.clip(param_value, param.bounds[0], param.bounds[1]))
        with param.with_value(clipped):
            yield CAMBCosmology.from_params(
                base_params,
                zmin=settings.zmin,
                zmax=max(settings.zmax, settings.zmax_camb),
                kmax=settings.kmax,
                lmax=settings.lmax,
                npoints=settings.n_k,
            )

    return with_cosmology


# %%
def compute_multitracer_fisher_results(
    parameters: list[Parameter],
    observables: Sequence[Observable],
    angular_cl_integrator: AngularClIntegrator,
    cl_matrix: np.ndarray,
    ells: np.ndarray,
    context: Callable[[str, float], AbstractContextManager[CAMBCosmology]],
    relative_finite_difference: float,
) -> dict[str, FisherResult]:
    _, cl_derivatives = angular_cl_derivatives(
        parameters,
        integrator=angular_cl_integrator,
        delta=relative_finite_difference,
        relative=True,
        cosmology_context=context,
    )

    n_bbh = len(observables) - 1
    matrices = parameter_multitracer_fisher_matrices(
        cl_matrix=cl_matrix,
        cl_derivatives=cl_derivatives,
        ells=ells,
        group_a=range(n_bbh),
        group_b=[n_bbh],
        observables=observables,
    )
    return {
        "AA": FisherResult(matrices.aa, parameters, ells),
        "AB": FisherResult(matrices.cross, parameters, ells),
        "AA+AB": FisherResult(matrices.aa_cross, parameters, ells),
    }


# %%
cosmology_context = make_cosmology_context(cosmology_params)
fisher_analyses = compute_multitracer_fisher_results(
    parameters=bias_parameters_bbh + active_cosmology_params,
    observables=observables,
    angular_cl_integrator=angular_cl_integrator,
    cl_matrix=cl_matrix_full,
    ells=ells,
    context=cosmology_context,
    relative_finite_difference=settings.relative_finite_difference,
)
aa_analysis = fisher_analyses["AA"]
ab_analysis = fisher_analyses["AB"]
aa_ab_analysis = fisher_analyses["AA+AB"]


# %% [markdown]
# ### Visualizing Fisher matrices


# %%
def plot_fisher_matrix(
    matrix: npt.NDArray,
    parameters: Sequence[Parameter],
    *,
    title: str = "Normalized Fisher Matrix",
) -> pd.DataFrame:
    labels = [param.escaped_latex_label() for param in parameters]
    diagonals = np.diag(matrix)
    data = []
    for param, diag in zip(parameters, diagonals):
        data.append(
            {
                "Parameter": param.name,
                "Fisher Diagonal": diag,
            }
        )
    normalized = matrix / np.sqrt(np.outer(diagonals, diagonals))
    nparams = len(parameters)
    fig, ax = plt.subplots(figsize=(0.5 * nparams, 0.5 * nparams))
    im = ax.imshow(normalized, cmap="seismic", origin="lower")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.tight_layout()

    return pd.DataFrame(
        data,
        columns=["Parameter", "Fisher Diagonal"],
    )


def plot_correlation_matrix(
    covariance: np.ndarray,
    parameters: Sequence[Parameter],
    *,
    title: str = "Correlation matrix",
) -> None:
    labels = [param.escaped_latex_label() for param in parameters]
    diagonals = np.diag(covariance)
    normalized = covariance / np.sqrt(np.outer(diagonals, diagonals))
    nparams = len(parameters)
    fig, ax = plt.subplots(figsize=(0.5 * nparams, 0.5 * nparams))
    im = ax.imshow(normalized, cmap="seismic", origin="lower")
    fig.colorbar(im, ax=ax)
    ax.set_title(title)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.tight_layout()


# %% [markdown]
# AA, AB, and correlated AA+AB analyses:

# %%
for _analysis_label, _analysis in fisher_analyses.items():
    display(
        plot_fisher_matrix(
            _analysis.matrix,
            _analysis.parameters,
            title=f"{_analysis_label} normalized Fisher matrix",
        ).style.format({"Fisher Diagonal": "{:.3e}"})
    )
    plot_correlation_matrix(
        _analysis.covariance(),
        _analysis.parameters,
        title=f"{_analysis_label} covariance",
    )


# %% [markdown]
# ### Marginalized one-sigma errors


# %%
def uncertainties_table(analyses: dict[str, FisherResult]) -> pd.DataFrame:
    table_data = []
    for spectrum, fisher_result in analyses.items():
        fixed_sigma = np.sqrt(1 / np.diag(fisher_result.matrix))
        marg_sigma = np.sqrt(np.diag(fisher_result.covariance()))
        for param, fixed, marginalized in zip(
            fisher_result.parameters, fixed_sigma, marg_sigma, strict=True
        ):
            table_data.append(
                {
                    "Spectrum": spectrum,
                    "Parameter": param.name,
                    "Value": param.value,
                    "Fixed uncertainty": fixed,
                    "Marginalized uncertainty": marginalized,
                }
            )
    return pd.DataFrame(table_data, index=None)


# %%
multitracer_uncertainties_df = uncertainties_table(fisher_analyses)
multitracer_uncertainties_df.to_csv(
    settings.output_dir / "uncertainties_multitracer.csv", index=False
)

aa_analysis.to_file(settings.output_dir / "analysis_aa.hdf5")
ab_analysis.to_file(settings.output_dir / "analysis_ab.hdf5")
aa_ab_analysis.to_file(settings.output_dir / "analysis_aa_ab.hdf5")

# %%
display(multitracer_uncertainties_df.style.format(precision=3))


# %% [markdown]
# ### Bias-marginalized corner plot


# %%
def plot_corner(
    fisher_results: list[FisherResult],
    labels: list[str],
    *,
    output_file: Path | None = None,
    num_samples: int = 32_768,
) -> None:
    from getdist import plots
    from getdist.mcsamples import MCSamples

    if len(fisher_results) != len(labels):
        raise ValueError("Number of Fisher results and labels must match.")

    rng = np.random.default_rng()
    samples_to_plot = []
    for result, label in zip(fisher_results, labels, strict=True):
        cov = result.covariance()
        cov = 0.5 * (cov + cov.T)
        mean = np.asarray([param.value for param in result.parameters], dtype=float)
        samples_array = rng.multivariate_normal(
            mean, cov, size=(num_samples,), method="svd"
        )
        samples_to_plot.append(
            MCSamples(
                samples=samples_array,
                names=[param.name for param in result.parameters],
                labels=[param.latex_label for param in result.parameters],
                label=label,
            )
        )

    plotter = plots.get_subplot_plotter()
    plotter.triangle_plot(
        samples_to_plot,
        filled=True,
        legend_labels=list(labels),
        legend_loc="upper right",
        title_limit=1,
    )
    if output_file is not None:
        plotter.export(fname=str(output_file), dpi=300)


# %%
fisher_analyses_no_bias = {
    label: result.marginalize_bias_parameters()
    for label, result in fisher_analyses.items()
}
aa_no_bias = fisher_analyses_no_bias["AA"]
ab_no_bias = fisher_analyses_no_bias["AB"]
aa_ab_no_bias = fisher_analyses_no_bias["AA+AB"]

# %%
_parameter_order = tuple(param.name for param in aa_analysis.parameters)
for _analysis_label, _analysis in fisher_analyses.items():
    if tuple(param.name for param in _analysis.parameters) != _parameter_order:
        raise ValueError(f"{_analysis_label} has inconsistent parameter ordering.")

_uncertainty_columns = [
    "Fixed uncertainty",
    "Marginalized uncertainty",
]
if not np.all(
    np.isfinite(multitracer_uncertainties_df[_uncertainty_columns].to_numpy())
):
    raise ValueError("Multitracer uncertainty table contains non-finite values.")

for _analysis_label, _analysis in fisher_analyses_no_bias.items():
    if not np.all(np.isfinite(_analysis.covariance())):
        raise ValueError(
            f"{_analysis_label} bias-marginalized covariance contains non-finite values."
        )

# %%
plot_corner(
    [aa_no_bias, ab_no_bias, aa_ab_no_bias],
    ["AA: BBH auto", "AB: BBH-CMB cross", "AA+AB: correlated"],
    output_file=settings.output_dir / "corner_aa_vs_ab_vs_aa_ab.png",
)


# %% [markdown]
# ### Schur-Complement Diagnostic


# %%
def covariance_subblock_for_cosmology(
    fisher_result: FisherResult,
) -> tuple[tuple[Parameter, ...], np.ndarray]:
    keep = tuple(
        i
        for i, param in enumerate(fisher_result.parameters)
        if param.is_cosmological_parameter or param.parameter_type == "fnl"
    )
    if not keep:
        raise ValueError("No cosmological/f_NL parameters found in FisherResult.")

    cov_full = fisher_result.covariance()
    cov_subblock = cov_full[np.ix_(keep, keep)]
    params = tuple(fisher_result.parameters[i] for i in keep)
    return params, cov_subblock


def schur_complement_diagnostic(
    fisher_result: FisherResult,
    label: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    schur = fisher_result.marginalize_bias_parameters()
    cov_params, cov_subblock = covariance_subblock_for_cosmology(fisher_result)

    schur_names = [param.name for param in schur.parameters]
    cov_names = [param.name for param in cov_params]
    if schur_names != cov_names:
        raise ValueError(
            f"Parameter ordering mismatch for {label}: {schur_names} != {cov_names}"
        )

    cov_schur = schur.covariance()
    cov_diff = cov_schur - cov_subblock
    rel_cov_diff = np.abs(cov_diff) / np.maximum(
        np.abs(cov_subblock), np.finfo(np.float64).tiny
    )

    rows = []
    sigma_schur = np.sqrt(np.diag(cov_schur))
    sigma_cov = np.sqrt(np.diag(cov_subblock))
    for param, schur_sigma, cov_sigma in zip(
        schur.parameters, sigma_schur, sigma_cov, strict=True
    ):
        rows.append(
            {
                "analysis": label,
                "parameter": param.name,
                "sigma_schur": schur_sigma,
                "sigma_cov_subblock": cov_sigma,
                "rel_sigma_diff_pct": 100.0
                * abs(schur_sigma - cov_sigma)
                / max(abs(cov_sigma), np.finfo(np.float64).tiny),
            }
        )

    summary = {
        "analysis": label,
        "cond_full_fisher": float(np.linalg.cond(fisher_result.matrix)),
        "cond_schur_fisher": float(np.linalg.cond(schur.matrix)),
        "cond_cov_subblock": float(np.linalg.cond(cov_subblock)),
        "max_abs_cov_diff": float(np.max(np.abs(cov_diff))),
        "max_rel_cov_diff": float(np.max(rel_cov_diff)),
    }
    return pd.DataFrame(rows), summary


# %%
schur_tables = {}
schur_summary_rows = []
for analysis_label, result in fisher_analyses.items():
    table, summary = schur_complement_diagnostic(result, analysis_label)
    schur_tables[analysis_label] = table
    schur_summary_rows.append(summary)

schur_summary_df = pd.DataFrame(schur_summary_rows)
schur_parameter_df = pd.concat(schur_tables.values(), ignore_index=True)

display(
    schur_summary_df.style.format(
        {
            "cond_full_fisher": "{:.3e}",
            "cond_schur_fisher": "{:.3e}",
            "cond_cov_subblock": "{:.3e}",
            "max_abs_cov_diff": "{:.3e}",
            "max_rel_cov_diff": "{:.3e}",
        }
    )
)
display(
    schur_parameter_df.style.format(
        {
            "sigma_schur": "{:.6e}",
            "sigma_cov_subblock": "{:.6e}",
            "rel_sigma_diff_pct": "{:.3e}",
        }
    )
)

schur_summary_df.to_csv(
    settings.output_dir / "schur_complement_summary.csv", index=False
)
schur_parameter_df.to_csv(
    settings.output_dir / "schur_complement_parameter_comparison.csv",
    index=False,
)


# %%
plot_corner(
    [aa_no_bias],
    ["AA: BBH auto"],
    output_file=settings.output_dir / "corner_aa.png",
)

# %%
plot_corner(
    [ab_no_bias],
    ["AB: BBH-CMB cross"],
    output_file=settings.output_dir / "corner_ab.png",
)

# %%
plot_corner(
    [aa_ab_no_bias],
    ["AA+AB: correlated"],
    output_file=settings.output_dir / "corner_aa_ab.png",
)

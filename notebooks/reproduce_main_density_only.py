# %% [markdown]
# # Density-Only Baseline Reproduction for `main.tex`
#
# This notebook implements an approximate, density-only reproduction of the
# paper baseline in [main.tex](../main.tex):
#
# - Euclid photometric galaxies
# - ET 2L + 2 CE gravitational-wave catalog
# - 5 years of observing time
# - Limber angular power spectra
# - density-only `gg`, `bb`, and full `(g+b)(g+b)`
# - shot noise, GW angular damping, Gaussian covariance, and Fisher forecasts
#
# The notebook intentionally omits the full methodology used in the paper:
#
# - no galaxy RSD
# - no GW luminosity-distance-space terms
# - no magnification/lensing number-count contributions
#
# The result should be interpreted as a qualitative baseline reproduction of
# the main trends, not as a line-by-line implementation of the full analysis.

# %%
from __future__ import annotations

import logging
import os
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Callable, Iterator

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from scipy.interpolate import CubicSpline
from scipy.special import erf

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import BaseCosmology, CAMBCosmology
from corrtracers.covariance import cl_matrix_covariance
from corrtracers.derivatives import angular_cl_derivatives
from corrtracers.fisher import FisherResult
from corrtracers.integrator import LimberSourceTermIntegrator
from corrtracers.kernel import DensityKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    GalaxyClustering,
    Observable,
)
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import NumberCountsSurvey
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
#
# The fiducial choices below are taken from `main.tex` and its appendices. Where
# the paper relies on external Euclid flagship splines or `gwfast` summaries
# unavailable in this repository, this notebook uses documented local
# approximations.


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


# %%
def get_current_dir() -> Path:
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()


@dataclass(frozen=True)
class NotebookSettings:
    output_dir: Path = get_current_dir().parent / "outputs_reproduce_main_density_only"
    zmin: float = 1.0e-3
    zmax: float = 8.0
    n_z_gal: int = 1024
    n_z_gw: int = 1536
    lmin: int = 5
    lmax: int = 1100
    kmin: float = 1.0e-4
    kmax: float = 20.0
    n_k: int = 512
    euclid_sky_area_deg2: float = 15_000.0
    euclid_total_galaxies: float = 1.6e9
    photoz_sigma_ln_z: float = 0.05
    observation_time_years: float = 5.0
    gw_sigma_ln_dL_floor: float = 0.05
    gw_sigma_ln_dL_slope: float = 0.025
    gw_sigma_ln_dL_cap: float = 0.14
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE

    @property
    def euclid_sky_area_sr(self) -> float:
        return self.euclid_sky_area_deg2 * (np.pi / 180.0) ** 2


settings = NotebookSettings()
settings.output_dir.mkdir(parents=True, exist_ok=True)


GALAXY_BIN_EDGES = np.array(
    [
        settings.zmin,
        0.3,
        0.38,
        0.47,
        0.55,
        0.63,
        0.72,
        0.8,
        0.9,
        1.0,
        1.1,
        1.22,
        1.41,
        2.5,
    ],
    dtype=float,
)
GW_BIN_EDGES = np.array(
    [
        settings.zmin,
        0.3,
        0.38,
        0.47,
        0.55,
        0.63,
        0.72,
        0.8,
        0.9,
        1.0,
        1.1,
        1.22,
        1.41,
        2.5,
        3.2,
        4.2,
        8.0,
    ],
    dtype=float,
)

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
    zmax=settings.zmax,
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

z_gal = np.linspace(settings.zmin, GALAXY_BIN_EDGES[-1], settings.n_z_gal)
z_gw = np.linspace(settings.zmin, GW_BIN_EDGES[-1], settings.n_z_gw)
ells = np.arange(settings.lmin, settings.lmax + 1, dtype=int)
k = np.geomspace(settings.kmin, settings.kmax, settings.n_k)


# %% [markdown]
# ## Creating galaxy and GW tracers

# %% [markdown]
# ### EUCLID data
#
# We extract fitted $n(z)$ data for photometric bins from Table 1 of https://arxiv.org/pdf/2110.05435, which is extracted from the EUCLID flagship simulations.

# %%
# Data for Table 1: Summary of Euclid specifics from Flagship
# n_z is given in (gal/bin/arcmin^2)
euclid_table_1_columns = ["z_bar", "n_z (gal/bin/arcmin^2)", "b_z", "s_z"]

euclid_table_1_data = [
    [0.0, 0.0, 0.0, 0.0],  # Added for more precise interpolation at low z
    [0.14, 0.758, 0.624, 0.023],
    [0.26, 2.607, 0.921, 0.135],
    [0.39, 4.117, 1.116, 0.248],
    [0.53, 3.837, 1.350, 0.253],
    [0.69, 3.861, 1.539, 0.227],
    [0.84, 3.730, 1.597, 0.280],
    [1.0, 3.000, 1.836, 0.392],
    [1.14, 2.827, 1.854, 0.481],
    [1.3, 1.800, 2.096, 0.603],
    [1.44, 1.078, 2.270, 0.787],
    [1.62, 0.522, 2.481, 1.057],
    [1.78, 0.360, 2.193, 1.138],
    [1.91, 0.251, 2.160, 1.094],
    [2.5, 0.0, 0.0, 0.0],  # Added for more precise interpolation at high z
]

df_table_1 = pd.DataFrame(euclid_table_1_data, columns=euclid_table_1_columns)
arcmin2_to_sr = (1.0 / 60.0) ** 2 * (np.pi / 180.0) ** 2

galaxy_clustering_df = df_table_1
galaxy_clustering_df["n_z"] = (
    galaxy_clustering_df["n_z (gal/bin/arcmin^2)"]
    * settings.euclid_sky_area_sr
    / arcmin2_to_sr
)
total_galaxies = galaxy_clustering_df["n_z"].sum()
print(f"Total galaxies after conversion: {total_galaxies:.2e}")
galaxy_clustering_df.style.format(precision=2)


# %%
def plot_galazy_nz_and_bias(
    df: pd.DataFrame,
    *,
    output_file: Path | None = None,
) -> None:
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    ax1.plot(df["z_bar"], df["n_z"], marker="o", color="tab:blue", label="n(z)")
    ax2.plot(df["z_bar"], df["b_z"], marker="s", color="tab:orange", label="b(z)")

    ax1.set_xlabel(r"$\bar{z}$")
    ax1.set_ylabel(r"$n(z) \, \mathrm{[gal/bin]}$", color="tab:blue")
    ax2.set_ylabel(r"$b(z)$", color="tab:orange")

    ax1.tick_params(axis="y", labelcolor="tab:blue")
    ax2.tick_params(axis="y", labelcolor="tab:orange")

    ax1.set_title("Galaxy number density and bias")

    fig.tight_layout()
    if output_file is not None:
        fig.savefig(output_file, dpi=300)


plot_galazy_nz_and_bias(galaxy_clustering_df)

# %% [markdown]
# The first and last data points are artificially set to zero to help with interpolating the quantities onto larger redshift grids.

# %% [markdown]
# ### GW data
#
# We extract the redshift binning and angular scale cuts from tables 3 and 4 of the paper.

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
binning_df["Redshift bin"] = np.concatenate(
    [binning_df.index[:-3].to_numpy(), 3 * [np.nan]]
)
binning_df = binning_df[["Redshift bin", "z_min", "z_max"]]
binning_df["ell_damp"] = gw_data_df[f"{settings.network}_l_damp"].to_numpy()
binning_df["ell_LOC_max"] = gw_data_df[f"{settings.network}_l_LOC_max"].to_numpy()
binning_df["ell_NL_max"] = gw_data_df["l_NL_max"].to_numpy()
binning_df["ell_max_gal"] = binning_df["ell_NL_max"]
binning_df["ell_max_bbh"] = binning_df[["ell_LOC_max", "ell_NL_max"]].min(
    axis=1, skipna=True
)
binning_df.drop(columns=["ell_LOC_max", "ell_NL_max"], inplace=True)
binning_df.style.format(precision=2)

# %% [markdown]
# #### Assigning values of $\ell_\mathrm{min}$ for each redshift and distance bin

# %%
_gw_ell_min_redshift = np.array([0.5, 0.75, 1.25])
_gw_ell_min_values = np.array([5, 10, 15, 20])
_gw_redshift_bin_centers = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
_gw_ell_min_indices = np.searchsorted(_gw_ell_min_redshift, _gw_redshift_bin_centers)
_gw_ell_min_values_for_bins = _gw_ell_min_values[_gw_ell_min_indices]
binning_df["ell_min"] = _gw_ell_min_values_for_bins
binning_df.style.format(precision=2)

# %% [markdown]
# #### GW distance uncertainty

# %%
# These values are very rough estimates looking at Figure 9 of the paper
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
binning_df.style.format(precision=3)


# %% [markdown]
# ### EUCLID redshift binning


# %%
@dataclass
class LogNormalWindowFunction:
    """
    Implements the log-normal window function in Eq. (2.17) of the paper.
    """

    sigma_relative: float
    _SQRT_2 = np.sqrt(2.0)

    def u(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        See u(x,y) in Eq. (2.17).
        """
        return (np.log(x) - np.log(y)) / self.sigma_relative / self._SQRT_2

    def __call__(self, x: np.ndarray, xmin: float, xmax: float) -> np.ndarray:
        xmin_as_arr = np.array(xmin)
        xmax_as_arr = np.array(xmax)
        u_hi = self.u(xmax_as_arr, x)
        u_lo = self.u(xmin_as_arr, x)
        pdf = 0.5 * (erf(u_hi) - erf(u_lo))
        return pdf


# %%
@dataclass
class RedshiftInterp:
    z: np.ndarray
    values: np.ndarray
    fill_value: float = 0.0

    def __post_init__(self) -> None:
        if self.z.shape != self.values.shape:
            raise ValueError("z and values arrays must have the same shape.")
        if np.any(self.values < 0):
            raise ValueError("Values cannot be negative.")
        self._spline = CubicSpline(
            self.z, self.values, bc_type="periodic", extrapolate="periodic"
        )

    def __call__(self, z: np.ndarray) -> np.ndarray:
        value = self._spline(z)
        value_no_nan = np.nan_to_num(
            value, nan=self.fill_value, posinf=self.fill_value, neginf=self.fill_value
        )
        value_no_nan = np.clip(value_no_nan, 0.0, None)
        return value_no_nan


class NumberDensityInterp(RedshiftInterp):
    """
    Interpolator for the cumulative number density n(z) of galaxies.
    The dN/dz can be obtained by taking the gradient of n(z).
    """

    def number_of_sources(self) -> float:
        return self.values.sum()

    def __call__(self, z: np.ndarray) -> np.ndarray:
        nz = super().__call__(z)
        nz_norm = np.trapezoid(nz, x=z)
        rescale = self.number_of_sources() / nz_norm
        return nz * rescale


class PolynomialBias:
    bg0 = 0.5125
    bg1 = 1.377
    bg2 = 0.222
    bg3 = -0.249

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.bg0 + self.bg1 * z + self.bg2 * z**2 + self.bg3 * z**3


@dataclass
class GalaxyBin:
    index: int
    z_min: float
    z_max: float
    ell_min: float
    ell_max: float
    number_density: NumberDensityInterp
    bias: RedshiftInterp | PolynomialBias
    window_function: LogNormalWindowFunction

    @property
    def z_center(self) -> float:
        return 0.5 * (self.z_min + self.z_max)

    def bias_parameter(self) -> Parameter:
        z_center = np.asarray(self.z_center)
        return Parameter(
            name=f"b_gal_{self.index}",
            latex_label=f"b_{{gal}}_{self.index}",
            value=self.bias(z_center).item(),
            bounds=(0, np.inf),
            parameter_type="bias",
        )

    def windowed_nz(self, z: np.ndarray, normalize: bool = True) -> np.ndarray:
        nz = self.number_density(z)
        window = self.window_function(
            x=z,
            xmin=self.z_min,
            xmax=self.z_max,
        )
        nz_windowed = nz * window
        if normalize:
            norm = np.trapezoid(nz_windowed, x=z)
            if norm > 0:
                nz_windowed /= norm

        return nz_windowed

    def to_kernel(self, z: np.ndarray, bias: Parameter | None = None) -> DensityKernel:
        nz_windowed = self.windowed_nz(z, normalize=False)

        if bias is None:
            bias = self.bias_parameter()
        return DensityKernel(z, nz_windowed, bias)

    def to_observable(
        self, z: np.ndarray, sky_area: float, bias: Parameter | None = None
    ) -> GalaxyClustering:
        nz = self.windowed_nz(z, normalize=False)
        kernel = self.to_kernel(z, bias=bias)
        survey = NumberCountsSurvey(
            name=f"Galaxy bin {self.index}",
            z=z,
            nz=nz,
            sky_area=sky_area,
        )
        return GalaxyClustering(
            survey=survey,
            kernels=[kernel],
            ell_min=self.ell_min,
            ell_max=self.ell_max,
        )


# %% [markdown]
# ### Creating galaxy clustering observables


# %%
def create_galaxy_clustering_observables(
    z: np.ndarray,
    z_min: np.ndarray,
    z_max: np.ndarray,
    number_density_interp: NumberDensityInterp,
    bias_interp: RedshiftInterp | PolynomialBias,
    sky_area: float,
    window_function: LogNormalWindowFunction,
    ell_min: np.ndarray,
    ell_max: np.ndarray,
) -> tuple[list[GalaxyBin], list[Parameter], list[GalaxyClustering]]:
    z_center = 0.5 * (z_min + z_max)
    nbins = z_center.shape[0]

    galaxy_bins: list[GalaxyBin] = []
    iter = zip(range(nbins), z_min, z_max, ell_min, ell_max)
    for i, z_min_i, z_max_i, ell_min_i, ell_max_i in iter:
        galaxy_bins.append(
            GalaxyBin(
                index=i,
                z_min=z_min_i,
                z_max=z_max_i,
                ell_min=ell_min_i,
                ell_max=ell_max_i,
                number_density=number_density_interp,
                bias=bias_interp,
                window_function=window_function,
            )
        )

    bias_parameters = [bin.bias_parameter() for bin in galaxy_bins]
    observables = [
        bin.to_observable(z, sky_area=sky_area, bias=param)
        for bin, param in zip(galaxy_bins, bias_parameters)
    ]

    return galaxy_bins, bias_parameters, observables


# %%
number_density_interp = NumberDensityInterp(
    galaxy_clustering_df["z_bar"].to_numpy(), galaxy_clustering_df["n_z"].to_numpy()
)
bias_interp = RedshiftInterp(
    galaxy_clustering_df["z_bar"].to_numpy(), galaxy_clustering_df["b_z"].to_numpy()
)
bias_poly = PolynomialBias()
window_function = LogNormalWindowFunction(sigma_relative=settings.photoz_sigma_ln_z)
# survey_galaxy = NumberCountsSurvey(
#     name="Euclid-like survey",
#     z=z_gal,
#     nz=number_density_interp(z_gal),
#     sky_area=settings.euclid_sky_area_sr,
# )
_galaxy_binning_df = binning_df.dropna(
    subset=["z_min", "z_max", "ell_min", "ell_max_gal"]
)
bins_galaxy, bias_parameters_galaxy, observables_galaxy = (
    create_galaxy_clustering_observables(
        z=z_gal,
        z_min=_galaxy_binning_df["z_min"].to_numpy(),
        z_max=_galaxy_binning_df["z_max"].to_numpy(),
        number_density_interp=number_density_interp,
        bias_interp=bias_poly,
        sky_area=settings.euclid_sky_area_sr,
        window_function=window_function,
        ell_min=_galaxy_binning_df["ell_min"].to_numpy(),
        ell_max=_galaxy_binning_df["ell_max_gal"].to_numpy(),
    )
)

# %%
galaxy_bin_diagnostic_df = pd.DataFrame(
    [
        {
            "bin": bin.index + 1,
            "z_min": bin.z_min,
            "z_max": bin.z_max,
            "expected_count": float(galaxy_clustering_df.iloc[bin.index]["n_z"]),
            "actual_count": float(obs.survey.total_number),
            "count_ratio": float(
                obs.survey.total_number / galaxy_clustering_df.iloc[bin.index]["n_z"]
            ),
            "expected_shot_noise": float(
                settings.euclid_sky_area_sr
                / galaxy_clustering_df.iloc[bin.index]["n_z"]
            ),
            "actual_shot_noise": float(obs.shot_noise),
            "shot_noise_ratio": float(
                obs.shot_noise
                / (
                    settings.euclid_sky_area_sr
                    / galaxy_clustering_df.iloc[bin.index]["n_z"]
                )
            ),
        }
        for bin, obs in zip(bins_galaxy, observables_galaxy, strict=True)
    ]
)
galaxy_bin_diagnostic_df

if np.any(galaxy_bin_diagnostic_df["shot_noise_ratio"] > 1.2):
    print("Galaxy bins with noticeably elevated shot noise:")
    display(
        galaxy_bin_diagnostic_df.loc[
            galaxy_bin_diagnostic_df["shot_noise_ratio"] > 1.2,
            [
                "bin",
                "z_min",
                "z_max",
                "count_ratio",
                "shot_noise_ratio",
            ],
        ]
    )


# %% [markdown]
# ### GW distance binning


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
# Bias for gravitational-wave sources:


# %%
def bias_gw(z: np.ndarray, a: float, gamma: float) -> np.ndarray:
    """
    Bias parameter for gravitational-wave sources.

    Implements Eq. (C.2) of the paper.

    Notes
    -----
    Fiducial parameters:
    - a: 1.20
    - gamma: 0.59
    """
    return a * (1.0 + z) ** gamma


@dataclass
class BBHBias:
    a: float
    gamma: float

    def __call__(self, redshift: np.ndarray) -> np.ndarray:
        return bias_gw(redshift, a=self.a, gamma=self.gamma)


# %%
def sky_area_uncertainty_deg2_from_ell_damp(ell_damp: float) -> float:
    """
    See Eq. (D.11) of paper.
    """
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
    ) -> tuple[np.ndarray, np.npdarray]:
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
    ) -> BinaryBlackHoleClustering:
        nz = self.windowed_nz(z, cosmology, normalize=False)
        kernel = self.to_kernel(z, cosmology, bias=bias)
        sky_area = sky_area_uncertainty_deg2_from_ell_damp(self.ell_damp)
        survey = NumberCountsSurvey(
            name=f"BBH bin {self.index}",
            z=z,
            nz=nz,
            sky_area=4.0 * np.pi,
        )
        return BinaryBlackHoleClustering(
            survey,
            [kernel],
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
    observables = [
        bin.to_observable(z, cosmology=cosmology, bias=param)
        for bin, param in zip(bbh_bins, bias_parameters)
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
# survey_bbh = NumberCountsSurvey(
#     name="GW survey",
#     z=z_gw,
#     nz=number_density_bbh(z_gw, cosmology),
#     sky_area=4.0 * np.pi,
# )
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
)

_total_number_gw_sources = number_density_bbh.total_number_of_sources(z_gw, cosmology)
print(f"Total number of GW sources: {_total_number_gw_sources:.3e}")


# %% [markdown]
# ### Approximate survey windows
#
# Compare the plot with Fig. 3.


# %%
def plot_survey_bins(
    z_gal: np.ndarray,
    z_gw: np.ndarray,
    galaxy_bins: list[GalaxyBin],
    gw_bins: list[BBHBin],
    cosmology: BaseCosmology,
    *,
    output_file: Path | None = None,
):
    fig, (ax_gal, ax_gw) = plt.subplots(1, 2, figsize=(12, 4.5))

    galaxy_number_density = galaxy_bins[0].number_density(z_gal)
    ngal_tot = np.trapezoid(galaxy_number_density, x=z_gal).item()
    dl_gw = cosmology.luminosity_distance(z_gw)
    gw_dndl = gw_bins[0].number_density.dndl(dl_gw)

    ax_gal.plot(
        z_gal, galaxy_number_density, color="black", lw=2, label="overall n(z)", ls="--"
    )
    ngal_window = 0.0
    for galaxy_bin in galaxy_bins:
        windowed = galaxy_bin.windowed_nz(z_gal, normalize=False)
        ngal_window += np.trapezoid(windowed, x=z_gal).item()
        ax_gal.plot(z_gal, windowed, alpha=0.85)
        ax_gal.axvline(galaxy_bin.z_min, color="0.8", lw=0.8, ls="--")
    ax_gal.set(xlabel=r"$z$", ylabel=r"$dN/dz$", title="Euclid photo-z bins")

    ax_gw.set_xscale("log")
    ax_gw.semilogx(
        dl_gw, gw_dndl, color="black", lw=2, label="overall dN/dd_L", ls="--"
    )

    ngw_window = 0.0
    for gw_bin in gw_bins:
        windowed, _ = gw_bin.windowed_dndl(z_gw, cosmology, normalize=False)
        ngw_window += np.trapezoid(windowed, x=dl_gw).item()
        ax_gw.semilogx(dl_gw, windowed, alpha=0.85)

        dl_edge = cosmology.luminosity_distance(np.array([gw_bin.z_min]))[0]
        ax_gw.axvline(dl_edge, color="0.8", lw=0.8, ls="--")

    def dl_to_z(dl: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(dl), dl_gw, z_gw)

    def z_to_dl(z: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(z), z_gw, dl_gw)

    ax_gw_z = ax_gw.secondary_xaxis("top", functions=(dl_to_z, z_to_dl))
    ax_gw_z.set_xlabel(r"$z$")

    ax_gw.set(
        xlabel=r"$d_L \, \mathrm{[Mpc]}$",
        ylabel=r"$dN/dd_L$",
        title="GW bins with distance smearing",
    )
    ax_gw.set_xlim(left=4e2, right=1e5)

    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, dpi=300)

    ngw = gw_bins[0].number_density.total_number_of_sources(z_gw, cosmology)
    print(f"GW total sources: {ngw:.3e}")
    print(f"GW windowed sources: {ngw_window:.3e}")
    print(f"Galaxy total sources: {ngal_tot:.3e}")
    print(f"Galaxy windowed sources: {ngal_window:.3e}")


plot_survey_bins(
    z_gal=z_gal,
    z_gw=z_gw,
    galaxy_bins=bins_galaxy,
    gw_bins=bins_bbh,
    cosmology=cosmology,
)


# %% [markdown]
# ## Angular power spectra

# %%
limber_integrator = LimberSourceTermIntegrator()

observables = observables_galaxy + observables_bbh
angular_cl_integrator = AngularClIntegrator(
    observables, ells, k, cosmology, integrator=limber_integrator
)
cl_matrix_full = angular_cl_integrator.angular_cl_matrix(include_noise=True)
cl_matrix_full_no_noise = angular_cl_integrator.angular_cl_matrix(include_noise=False)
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
    covariance_matrix: np.ndarray,
    ells: np.ndarray,
    i: int,
    j: int,
    title: str,
    *,
    outfile: Path | None = None,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharex=True, sharey=True)
    plot_specs = [
        ("$C_\\ell^{gg}$", i, i),
        ("$C_\\ell^{bb}$", j, j),
        ("$C_\\ell^{bg}$", i, j),
    ]

    for ax, (title, i, j) in zip(axes, plot_specs, strict=True):
        signal = cl_matrix[:, i, j]
        sigma = np.sqrt(covariance_matrix[:, i, j, i, j])
        up, down = signal + sigma, signal - sigma
        ax.semilogy(ells, signal, color="tab:blue", lw=2, label="signal")
        ax.fill_between(
            ells, up, down, color="tab:orange", alpha=0.3, label="1 sigma error"
        )
        ax.set_title(title)
        ax.set_xlabel(r"$\ell$")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel(r"$C_\ell$")
    axes[0].set_ylim(bottom=1e-10, top=1e-4)
    fig.tight_layout()
    if outfile is not None:
        fig.savefig(outfile, dpi=300)


_i_gal = 9
_j_gw = _i_gal + len(observables_galaxy)
plot_cells(
    cl_matrix_full_no_noise,
    covariance_full,
    ells,
    _i_gal,
    _j_gw,
    f"Auto and cross angular power spectra for bin {_i_gal} (galaxy) and bin {_j_gw} (GW)",
)


# %% [markdown]
# ## SNR plot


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
) -> np.ndarray:
    # mask = np.zeros_like(per_bin_snr_squared)
    gal_mask = binning_df["Redshift bin"].notna()
    ell_min_bbh = binning_df["ell_min"].to_numpy()
    ell_min_gal = binning_df.loc[gal_mask, "ell_min"].to_numpy()
    ell_max_gal = binning_df["ell_max_gal"].dropna().to_numpy()
    ell_max_bbh = binning_df["ell_max_bbh"].to_numpy()
    ell_min = np.concatenate([ell_min_gal, ell_min_bbh])
    ell_max = np.concatenate([ell_max_gal, ell_max_bbh])
    mask = np.logical_and(
        ells[:, None] >= ell_min[None, :], ells[:, None] <= ell_max[None, :]
    )
    square_mask = mask[..., np.newaxis] * mask[:, np.newaxis, :]
    return (per_bin_snr_squared * square_mask).sum(axis=0)


# %%
def plot_per_bin_snr(
    snr_squared: np.ndarray,
    ells: np.ndarray,
    binning_df: pd.DataFrame,
    cosmology: BaseCosmology,
    *,
    output_file: Path | None = None,
):
    fig, (ax_gg, ax_gwgw, ax_ggw) = plt.subplots(1, 3, figsize=(24, 6))
    cmap_choice = "hot"  # dark-to-bright scale close to paper style

    n_gal = int(binning_df["Redshift bin"].nunique())
    n_gw = snr_squared.shape[0] - n_gal

    snr_gal_gal = snr_squared[:n_gal, :n_gal]
    snr_gw_gw = snr_squared[n_gal:, n_gal:]
    snr_gal_gw = snr_squared[:n_gal, n_gal:]

    snr_tot_gal_gal = snr_gal_gal.sum()
    snr_tot_gw_gw = snr_gw_gw.sum()
    snr_tot_gal_gw = snr_gal_gw.sum()

    snr_tot_gal_gal = np.sqrt(snr_tot_gal_gal)
    snr_tot_gw_gw = np.sqrt(snr_tot_gw_gw)
    snr_tot_gal_gw = np.sqrt(snr_tot_gal_gw)

    snr_gal_gal = np.sqrt(snr_gal_gal)
    snr_gw_gw = np.sqrt(snr_gw_gw)
    snr_gal_gw = np.sqrt(snr_gal_gw)

    gal_mask = binning_df["Redshift bin"].notna()
    z_center = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
    z_bins = z_center[gal_mask].to_numpy()
    dl_bins_mpc = cosmology.luminosity_distance(z_center.to_numpy())
    dl_bins_gpc = dl_bins_mpc / 1.0e3

    # --- LEFT PANEL: Galaxy-Galaxy auto-correlation ---
    im0 = ax_gg.imshow(snr_gal_gal, origin="lower", cmap=cmap_choice, aspect="auto")
    ax_gg.set_title("Galaxy - Galaxy", fontsize=14, pad=10)
    ax_gg.set_xlabel("$z$", fontsize=12)
    ax_gg.set_ylabel("$z$", fontsize=12)

    ax_gg.set_xticks(np.arange(n_gal))
    ax_gg.set_xticklabels(np.round(z_bins, 2), rotation=45)
    ax_gg.set_yticks(np.arange(n_gal))
    ax_gg.set_yticklabels(np.round(z_bins, 2))

    cbar0 = fig.colorbar(im0, ax=ax_gg, fraction=0.046, pad=0.04)
    cbar0.set_label("SNR", fontsize=12)
    ax_gg.text(
        0.05,
        0.95,
        f"$\\mathrm{{SNR}}_{{\\mathrm{{total}}}} = {snr_tot_gal_gal:.2f}$",
        transform=ax_gg.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"),
    )

    # --- CENTER PANEL: GW-GW auto-correlation ---
    im1 = ax_gwgw.imshow(snr_gw_gw, origin="lower", cmap=cmap_choice, aspect="auto")
    ax_gwgw.set_title("GW - GW", fontsize=14, pad=10)
    ax_gwgw.set_xlabel("$d_L$ [Gpc]", fontsize=12)
    ax_gwgw.set_ylabel("$d_L$ [Gpc]", fontsize=12)

    ax_gwgw.set_xticks(np.arange(n_gw))
    ax_gwgw.set_xticklabels(np.round(dl_bins_gpc, 2), rotation=45)
    ax_gwgw.set_yticks(np.arange(n_gw))
    ax_gwgw.set_yticklabels(np.round(dl_bins_gpc, 2))

    cbar1 = fig.colorbar(im1, ax=ax_gwgw, fraction=0.046, pad=0.04)
    cbar1.set_label("SNR", fontsize=12)
    ax_gwgw.text(
        0.05,
        0.95,
        f"$\\mathrm{{SNR}}_{{\\mathrm{{total}}}} = {snr_tot_gw_gw:.2f}$",
        transform=ax_gwgw.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"),
    )

    # --- RIGHT PANEL: Galaxy-GW cross-correlation ---
    # y-axis is distance (GW), x-axis is redshift (galaxies).
    im2 = ax_ggw.imshow(snr_gal_gw.T, origin="lower", cmap=cmap_choice, aspect="auto")
    ax_ggw.set_title("Galaxy - GW", fontsize=14, pad=10)
    ax_ggw.set_xlabel("$z$", fontsize=12)
    ax_ggw.set_ylabel("$d_L$ [Gpc]", fontsize=12)

    ax_ggw.set_xticks(np.arange(n_gal))
    ax_ggw.set_xticklabels(np.round(z_bins, 2), rotation=45)
    ax_ggw.set_yticks(np.arange(n_gw))
    ax_ggw.set_yticklabels(np.round(dl_bins_gpc, 2))

    cbar2 = fig.colorbar(im2, ax=ax_ggw, fraction=0.046, pad=0.04)
    cbar2.set_label("SNR", fontsize=12)
    ax_ggw.text(
        0.05,
        0.95,
        f"$\\mathrm{{SNR}}_{{\\mathrm{{total}}}} = {snr_tot_gal_gw:.2f}$",
        transform=ax_ggw.transAxes,
        fontsize=12,
        verticalalignment="top",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray"),
    )

    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, bbox_inches="tight", dpi=300)


# %%
_snr_squared = compute_per_bin_snr_squared(cl_matrix_full_no_noise, covariance_full)
_snr_squared_summed = sum_snr_multipoles(_snr_squared, binning_df, ells)
plot_per_bin_snr(
    snr_squared=_snr_squared_summed,
    ells=ells,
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
                zmax=settings.zmax,
                kmax=settings.kmax,
                lmax=settings.lmax,
                npoints=settings.n_k,
            )

    return with_cosmology


# %%
def compute_fisher_matrix(
    parameters: list[Parameter],
    observables: list[Observable],
    cosmology: CAMBCosmology,
    ells: np.ndarray,
    k: np.ndarray,
    context: Callable[[str, float], AbstractContextManager[CAMBCosmology]],
) -> FisherResult:
    angular_cl_integrator = AngularClIntegrator(
        observables, ells, k, cosmology, integrator="limber"
    )
    cl_matrix_full = angular_cl_integrator.angular_cl_matrix(include_noise=True)
    _, cl_derivatives = angular_cl_derivatives(
        parameters, integrator=angular_cl_integrator, cosmology_context=context
    )
    return FisherResult.from_derivatives(
        cl_derivatives=cl_derivatives,
        cl_matrix=cl_matrix_full,
        parameters=parameters,
        ells=ells,
        observables=observables,
    )


# %%
cosmology_context = make_cosmology_context(cosmology_params)

gg_analysis = compute_fisher_matrix(
    parameters=bias_parameters_galaxy + active_cosmology_params,
    observables=observables_galaxy,
    cosmology=cosmology,
    ells=ells,
    k=k,
    context=cosmology_context,
)
bb_analysis = compute_fisher_matrix(
    parameters=bias_parameters_bbh + active_cosmology_params,
    observables=observables_bbh,
    cosmology=cosmology,
    ells=ells,
    k=k,
    context=cosmology_context,
)

full_analysis = compute_fisher_matrix(
    parameters=bias_parameters_galaxy + bias_parameters_bbh + active_cosmology_params,
    observables=observables,
    cosmology=cosmology,
    ells=ells,
    k=k,
    context=cosmology_context,
)


# %% [markdown]
# ### Marginalized one-sigma errors


# %%
def uncertainties_table(fisher_result: FisherResult) -> pd.DataFrame:
    params = fisher_result.parameters
    fixed_sigma = np.sqrt(1 / np.diag(fisher_result.matrix))
    cov = fisher_result.covariance()
    marg_sigma = np.sqrt(np.diag(cov))
    table_data = []
    for i, param in enumerate(params):
        table_data.append(
            {
                "Parameter": param.name,
                "Value": param.value,
                "Fixed uncertainty": fixed_sigma[i],
                "Marginalized uncertainty": marg_sigma[i],
            }
        )
    return pd.DataFrame(table_data, index=None)


# %%
gg_uncertainties_df = uncertainties_table(gg_analysis)
bb_uncertainties_df = uncertainties_table(bb_analysis)
full_uncertainties_df = uncertainties_table(full_analysis)

# %% [markdown]
# #### Galaxy-galaxy only

# %%
gg_uncertainties_df.style.format(precision=3)

# %% [markdown]
# #### GW-GW only

# %%
bb_uncertainties_df.style.format(precision=3)

# %% [markdown]
# #### (Galaxy + GW)-(Galaxy + GW)

# %%
full_uncertainties_df.style.format(precision=3)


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
        # eigvals, eigvecs = np.linalg.eigh(cov)
        # cov = eigvecs @ np.diag(np.clip(eigvals, 0.0, None)) @ eigvecs.T
        # mean = np.asarray([param.value for param in result.parameters], dtype=float)
        # samples_array = rng.multivariate_normal(mean, cov, size=(num_samples,))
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
gg_no_bias = gg_analysis.marginalize_bias_parameters()
bb_no_bias = bb_analysis.marginalize_bias_parameters()
full_no_bias = full_analysis.marginalize_bias_parameters()


# %%
plot_corner(
    [gg_no_bias],
    ["Galaxy-Galaxy"],
    output_file=settings.output_dir / "corner_gg.png",
)

# %%
plot_corner(
    [bb_no_bias],
    ["GW-GW"],
    output_file=settings.output_dir / "corner_bb.png",
)

# %%
plot_corner(
    [gg_no_bias, full_no_bias],
    ["Galaxy-Galaxy", "Full"],
    output_file=settings.output_dir / "corner_gg_vs_full.png",
)

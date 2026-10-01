# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Peculiar velocities, CMB lensing, and black holes
#

# %%
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal, Sequence, TypeAlias, cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import erf

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import BaseCosmology, CAMBCosmology
from corrtracers.covariance import cl_matrix_covariance
from corrtracers.integrator import FFTLogSourceTermIntegrator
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
    PeculiarVelocity,
)
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import (
    CMBLensingNoiseData,
    CMBLensingSurvey,
    NumberCountsSurvey,
)

# %config InlineBackend.figure_format = 'retina'

# %% [markdown]
# ## Notebook configuration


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


def s_gw_z(network: DetectorNetwork):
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


SurveyName: TypeAlias = Literal["DESI", "LSST", "4HS"]


@dataclass(frozen=True)
class NotebookSettings:
    output_dir: Path = get_current_dir().parent.parent / "outputs_pvcmbbbh"
    input_dir: Path = get_current_dir().parent.parent / "inputs"
    zmin: float = 1.0e-3
    zmax: float = 8.0
    zmax_camb: float = 1200.0
    n_z_gal: int = 1024
    n_z_cmb: int = 1024
    n_z_gw: int = 1536
    lmin: int = 5
    lmax: int = 1100
    kmin: float = 1.0e-4
    kmax: float = 20.0
    n_k: int = 2048
    euclid_sky_area_deg2: float = 15_000.0
    euclid_total_galaxies: float = 1.6e9
    photoz_sigma_ln_z: float = 0.05
    observation_time_years: float = 5.0
    gw_sigma_ln_dL_floor: float = 0.05
    gw_sigma_ln_dL_slope: float = 0.025
    gw_sigma_ln_dL_cap: float = 0.14
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE
    include_relativistic_counts: bool = True
    surveys: Sequence[SurveyName] = field(default_factory=lambda: ["DESI"])
    cmb_survey: CMBLensingNoiseData = CMBLensingNoiseData.PLANCK

    @property
    def euclid_sky_area_sr(self) -> float:
        return self.euclid_sky_area_deg2 * (np.pi / 180.0) ** 2


settings = NotebookSettings(
    surveys=["DESI", "LSST", "4HS"],
    observation_time_years=5.0,
    include_relativistic_counts=False,
    cmb_survey=CMBLensingNoiseData.SO,
)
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
ALPHA_PER_SURVEY = {"DESI": 0.2, "LSST": 0.05, "4HS": 0.2}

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

z_gal = np.linspace(settings.zmin, GALAXY_BIN_EDGES[-1], settings.n_z_gal)
z_gw = np.linspace(settings.zmin, GW_BIN_EDGES[-1], settings.n_z_gw)
ells = np.arange(settings.lmin, settings.lmax + 1, dtype=int)
k = np.geomspace(settings.kmin, settings.kmax, settings.n_k)

# %% [markdown]
# ## CMB lensing tracer
#
# Planck noise file and `CMBLensing` setup as in `angular_power_spectra_camb.ipynb`.
#

# %%
z_star = cosmology.z_star
z_arr_cmb = np.geomspace(settings.zmin, z_star, settings.n_z_cmb)
chi_arr_cmb = cosmology.comoving_radial_distance(z_arr_cmb)

survey_k = CMBLensingSurvey.from_noise_file(
    settings.cmb_survey,
    input_dir=settings.input_dir,
)
kernel = CMBLensingKernel(z_star=z_star, fftlog_high_chi_taper_width=0.04)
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
# ### Window function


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


# %% [markdown]
# Binning:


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
        include_relativistic_counts: bool = False,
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
        if include_relativistic_counts and s is not None:
            kernels.append(RSDKernel.from_survey(survey))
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
    include_relativistic_counts: bool = False,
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
    if include_relativistic_counts:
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
            include_relativistic_counts=include_relativistic_counts,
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
    network=settings.network,
    include_relativistic_counts=settings.include_relativistic_counts,
)

_total_number_gw_sources = number_density_bbh.total_number_of_sources(z_gw, cosmology)
print(f"Total number of GW sources: {_total_number_gw_sources:.3e}")


# %% [markdown]
# ## Creating peculiar velocity observables


# %%
def create_peculiar_velocity_observable(
    survey_names: Sequence[SurveyName],
    cosmology: BaseCosmology,
    input_dir: Path,
    alpha: float | dict[str, float] = 0.2,
) -> tuple[NumberCountsSurvey, PeculiarVelocity]:
    surveys = {
        survey_name: NumberCountsSurvey.from_file(
            survey_name,
            cosmology,
            input_dir=input_dir,
        )
        for survey_name in survey_names
    }
    obs = {}
    for survey_name in survey_names:
        alpha_value = alpha[survey_name] if isinstance(alpha, dict) else alpha
        obs[survey_name] = PeculiarVelocity(
            survey=surveys[survey_name], alpha=alpha_value
        )
    for survey_name in survey_names:
        obs[survey_name].add_peculiar_velocity_kernel()
    return surveys, obs


surveys_pv, observables_pv = create_peculiar_velocity_observable(
    survey_names=settings.surveys,
    cosmology=cosmology,
    input_dir=settings.input_dir,
    alpha=ALPHA_PER_SURVEY,
)


# %% [markdown]
# ## Visualizing survey binning


# %%
def plot_survey_bins(
    z_gw: np.ndarray,
    observables_pv: dict[SurveyName, PeculiarVelocity],
    gw_bins: list[BBHBin],
    cosmology: BaseCosmology,
    *,
    output_file: Path | None = None,
):
    fig, (ax_pv, ax_gw) = plt.subplots(1, 2, figsize=(12, 4.5))

    for survey, observable_pv in observables_pv.items():
        ax_pv.plot(observable_pv.survey.z, observable_pv.survey.nz, label=survey)

    ax_pv.set(xlabel=r"$z$", ylabel=r"$n(z)$", title="Peculiar velocity surveys")
    ax_pv.legend()

    dl_gw = cosmology.luminosity_distance(z_gw)
    gw_dndl = gw_bins[0].number_density.dndl(dl_gw)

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


plot_survey_bins(
    z_gw=z_gw,
    observables_pv=observables_pv,
    gw_bins=bins_bbh,
    cosmology=cosmology,
)

# %% [markdown]
# ## Angular power spectra

# %%
integrator = FFTLogSourceTermIntegrator(bias=0.1)


@dataclass
class AngularPowerSpectraResult:
    cl_matrix: np.ndarray
    cl_matrix_no_noise: np.ndarray
    covariance: np.ndarray
    covariance_no_noise: np.ndarray


def compute_angular_power_spectra_and_covariance(
    observables_pv: dict[SurveyName, PeculiarVelocity],
    observables_bbh: list[BinaryBlackHoleClustering],
    ells: np.ndarray,
    k: np.ndarray,
    cosmology: BaseCosmology,
    integrator: FFTLogSourceTermIntegrator,
    observable_cmb: CMBLensing,
) -> dict[str, AngularPowerSpectraResult]:
    results: dict[str, AngularPowerSpectraResult] = {}
    for survey_name, observable_pv in observables_pv.items():
        print(f"Computing angular power spectra for PV survey: {survey_name}")
        observables = [observable_pv] + observables_bbh + [observable_cmb]
        angular_cl_integrator = AngularClIntegrator(
            observables, ells, k, cosmology, integrator=integrator
        )
        cl_matrix_full = angular_cl_integrator.angular_cl_matrix(include_noise=True)
        cl_matrix_full_no_noise = angular_cl_integrator.angular_cl_matrix(
            include_noise=False
        )
        f_sky_per_observable = np.array([obs.f_sky for obs in observables])
        covariance_full = cl_matrix_covariance(
            cl_matrix_full, ells, f_sky_per_observable=f_sky_per_observable
        )
        covariance_full_no_noise = cl_matrix_covariance(
            cl_matrix_full_no_noise, ells, f_sky_per_observable=f_sky_per_observable
        )
        results[survey_name] = AngularPowerSpectraResult(
            cl_matrix=cl_matrix_full,
            cl_matrix_no_noise=cl_matrix_full_no_noise,
            covariance=covariance_full,
            covariance_no_noise=covariance_full_no_noise,
        )
    return results


results_per_survey = compute_angular_power_spectra_and_covariance(
    observables_pv=observables_pv,
    observables_bbh=observables_bbh,
    ells=ells,
    k=k,
    cosmology=cosmology,
    integrator=integrator,
    observable_cmb=tracer_k,
)


# %%
def plot_angular_cl(cl_matrix: np.ndarray, ells: np.ndarray, *, n_bbh: int) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    i_cmb = 1 + n_bbh
    for i in range(1, 1 + n_bbh):
        ax.semilogx(ells, ells**2 * cl_matrix[:, 0, i], label=f"GW bin {i}")
    ax.semilogx(
        ells,
        ells**2 * cl_matrix[:, 0, i_cmb],
        color="k",
        ls="--",
        label=r"PV $\times$ CMB $\kappa$",
    )

    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$\ell^2 C_\ell$")
    ax.legend()
    ax.set_title("Angular power spectrum (PV cross-correlations)")
    fig.tight_layout()


plot_angular_cl(results_per_survey["LSST"].cl_matrix, ells, n_bbh=len(observables_bbh))


# %%
def plot_pv_cmb_all_surveys(
    results_per_survey: dict[str, AngularPowerSpectraResult],
    ells: np.ndarray,
    *,
    n_bbh: int,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))
    i_cmb = 1 + n_bbh
    cmb_noise_plotted = False

    for survey_name, result in results_per_survey.items():
        signal = ells**2 * result.cl_matrix_no_noise[:, 0, i_cmb]
        pv_noise = ells**2 * (
            result.cl_matrix[:, 0, 0] - result.cl_matrix_no_noise[:, 0, 0]
        )
        cmb_noise = ells**2 * (
            result.cl_matrix[:, i_cmb, i_cmb]
            - result.cl_matrix_no_noise[:, i_cmb, i_cmb]
        )

        signal_mask = signal > 0.0
        pv_noise_mask = pv_noise > 0.0
        cmb_noise_mask = cmb_noise > 0.0

        signal_line = ax.loglog(
            ells[signal_mask], signal[signal_mask], label=survey_name
        )[0]
        ax.loglog(
            ells[pv_noise_mask],
            pv_noise[pv_noise_mask],
            ls="--",
            color=signal_line.get_color(),
            alpha=0.9,
        )

        if not cmb_noise_plotted:
            ax.loglog(
                ells[cmb_noise_mask],
                cmb_noise[cmb_noise_mask],
                ls=":",
                color="black",
                alpha=0.9,
            )
            cmb_noise_plotted = True

    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$\ell^2 C_\ell$")
    ax.legend(ncol=1)
    ax.set_title(r"PV $\times$ CMB $\kappa$ (all surveys)")
    fig.tight_layout()


plot_pv_cmb_all_surveys(results_per_survey, ells, n_bbh=len(observables_bbh))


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


def compute_per_bin_snr_squared_for_result(
    result: AngularPowerSpectraResult,
) -> np.ndarray:
    return compute_per_bin_snr_squared(
        cl_matrix=result.cl_matrix_no_noise,
        covariance_matrix=result.covariance,
    )


def sum_snr_multipoles(
    per_bin_snr_squared: np.ndarray,
    binning_df: pd.DataFrame,
    ells: np.ndarray,
) -> np.ndarray:
    # mask = np.zeros_like(per_bin_snr_squared)
    ell_min_bbh = binning_df["ell_min"].to_numpy()
    ell_max_bbh = binning_df["ell_max_bbh"].to_numpy()
    ell_min = np.concatenate([[-np.inf], ell_min_bbh, [float(settings.lmin)]])
    ell_max = np.concatenate([[np.inf], ell_max_bbh, [float(settings.lmax)]])
    mask = np.logical_and(
        ells[:, None] >= ell_min[None, :], ells[:, None] <= ell_max[None, :]
    )
    square_mask = mask[..., np.newaxis] * mask[:, np.newaxis, :]
    return (per_bin_snr_squared * square_mask).sum(axis=0)


# %%
def build_snr_summary_table(
    snr_squared_dict: dict[str, np.ndarray],
    *,
    n_bbh: int,
) -> pd.DataFrame:
    """One row per survey: total SNR for each block (same multipole masking as summed SNR²)."""
    n_pv = 1
    i_cmb = n_pv + n_bbh
    rows: list[dict[str, object]] = []
    for survey_name, snr_squared in snr_squared_dict.items():
        snr_pv_pv = snr_squared[:n_pv, :n_pv]
        snr_pv_bbh = snr_squared[n_pv - 1, n_pv : n_pv + n_bbh]
        snr_pv_cmb = snr_squared[n_pv - 1, i_cmb]
        snr_bbh_bbh = snr_squared[n_pv : n_pv + n_bbh, n_pv : n_pv + n_bbh]
        snr_cmb_cmb = snr_squared[i_cmb, i_cmb]
        snr_cmb_bbh = snr_squared[i_cmb, n_pv : n_pv + n_bbh]
        rows.append(
            {
                "survey": survey_name,
                "snr_pv_pv": float(np.sqrt(snr_pv_pv.sum())),
                "snr_pv_bbh": float(np.sqrt(snr_pv_bbh.sum())),
                "snr_pv_cmb": float(np.sqrt(snr_pv_cmb)),
                "snr_bbh_bbh": float(np.sqrt(snr_bbh_bbh.sum())),
                "snr_cmb_cmb": float(np.sqrt(snr_cmb_cmb)),
                "snr_cmb_bbh": float(np.sqrt(snr_cmb_bbh.sum())),
            }
        )
    return pd.DataFrame(rows)


def plot_per_bin_snr(
    snr_squared_dict: dict[str, np.ndarray],
    binning_df: pd.DataFrame,
    cosmology: BaseCosmology,
    *,
    n_bbh: int,
    output_file: Path | None = None,
) -> None:
    fig, ax = plt.subplots(1, 1, figsize=(8, 6))

    z_center = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
    z_bins = z_center.to_numpy()
    dl_bins_mpc = cosmology.luminosity_distance(z_bins)
    dl_bins_gpc = dl_bins_mpc / 1.0e3

    n_pv = 1
    for survey_name, snr_squared in snr_squared_dict.items():
        snr_pv_bbh = snr_squared[n_pv - 1, n_pv : n_pv + n_bbh]
        ax.scatter(dl_bins_gpc, np.sqrt(snr_pv_bbh), label=survey_name)
        ax.set_xscale("log")

    ax.legend()
    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, bbox_inches="tight", dpi=300)


# %%
snr_squared_summed_dict: dict[str, np.ndarray] = {}
for survey, result in results_per_survey.items():
    _snr_squared = compute_per_bin_snr_squared_for_result(result)
    _snr_squared_summed = sum_snr_multipoles(_snr_squared, binning_df, ells)
    snr_squared_summed_dict[survey] = _snr_squared_summed

snr_summary_table = build_snr_summary_table(
    snr_squared_summed_dict,
    n_bbh=len(observables_bbh),
)

plot_per_bin_snr(
    snr_squared_dict=snr_squared_summed_dict,
    binning_df=binning_df,
    cosmology=cosmology,
    n_bbh=len(observables_bbh),
)

# %%
snr_summary_table.style.format(precision=2)

# %%

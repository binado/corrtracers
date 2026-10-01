# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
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
# # Reproducing $C_\ell^{gg}$ for EUCLID photometric sample
#
# This notebook uses the EUCLID photometric sample used in [2504.10482](https://arxiv.org/pdf/2504.10482).
# It computes the galaxy-galaxy angular power spectra with CAMB.

# %%
from __future__ import annotations

import logging
import os
import platform
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLAS_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")

import camb  # noqa: E402
import camb.model  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from camb.sources import SplinedSourceWindow  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.special import erf  # noqa: E402

# %config InlineBackend.figure_format = "retina"
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] (%(name)s): %(message)s",
)
logger = logging.getLogger(__name__)


# %% [markdown]
# ## Reproducibility
#
# Required Python packages: `camb`, `numpy`, `pandas`, `scipy`, and
# `matplotlib`.


# %%
runtime_info = pd.Series(
    {
        "python": platform.python_version(),
        "camb": camb.__version__,
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
)
runtime_info


# %% [markdown]
# ## Settings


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


@dataclass(frozen=True)
class NotebookSettings:
    zmin: float = 1.0e-3
    zmax: float = 8.0
    n_z_gal: int = 1024
    lmin: int = 5
    lmax: int = 1000
    kmax: float = 20.0
    n_k: int = 512
    euclid_sky_area_deg2: float = 15_000.0
    photoz_sigma_ln_z: float = 0.05
    include_rsd: bool = True
    include_mag: bool = True
    integration_method: str = "limber"
    plot_bin_number: int = 10
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE
    matter_power_spectrum: str = "nonlinear"

    @property
    def euclid_sky_area_sr(self) -> float:
        return self.euclid_sky_area_deg2 * (np.pi / 180.0) ** 2

    @property
    def resolved_integration_method(self) -> str:
        if self.include_rsd and self.integration_method == "limber":
            return "fftlog"
        return self.integration_method

    @property
    def plot_bin_index(self) -> int:
        return self.plot_bin_number - 1


settings = NotebookSettings(lmax=300)
settings


# %% [markdown]
# ## Fiducial Cosmology and Grids


# %%
@dataclass(frozen=True)
class Cosmology:
    h: float = 0.674
    Omega_b_h2: float = 0.02237
    Omega_c_h2: float = 0.1200
    A_s: float = 2.10e-9
    n_s: float = 0.965
    N_eff: float = 3.046
    m_nu: float = 0.06
    Omega_k: float = 0.0
    w0: float = -1.0
    wa: float = 0.0

    @property
    def H0(self) -> float:
        return 100.0 * self.h

    def to_camb_params(self) -> dict[str, float]:
        params = {
            "H0": self.H0,
            "ombh2": self.Omega_b_h2,
            "omch2": self.Omega_c_h2,
            "omk": self.Omega_k,
            "nnu": self.N_eff,
            "mnu": self.m_nu,
        }
        if self.w0 != -1.0 or self.wa != 0.0:
            params["w"] = self.w0
            params["wa"] = self.wa
        return params


cosmology = Cosmology()
ells = np.arange(settings.lmin, settings.lmax + 1, dtype=int)
cosmology


# %% [markdown]
# ## EUCLID photometric data and sampling


# %%
# Data for Table 1: Summary of Euclid specifics from Flagship.
# n_z is given in gal/bin/arcmin^2 in the paper table.
euclid_table_1_columns = ["z_bar", "n_z (gal/bin/arcmin^2)", "b_z", "s_z"]
euclid_table_1_data = [
    [0.0, 0.0, 0.0, 0.0],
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
    [2.5, 0.0, 0.0, 0.0],
]

galaxy_clustering_df = pd.DataFrame(euclid_table_1_data, columns=euclid_table_1_columns)
arcmin2_to_sr = (1.0 / 60.0) ** 2 * (np.pi / 180.0) ** 2
galaxy_clustering_df["n_z"] = (
    galaxy_clustering_df["n_z (gal/bin/arcmin^2)"]
    * settings.euclid_sky_area_sr
    / arcmin2_to_sr
)
galaxy_clustering_df


# %% [markdown]
# ### Number density and bias interpolation


# %%
@dataclass
class LogNormalWindowFunction:
    """Log-normal photometric-redshift bin window from Eq. (2.17)."""

    sigma_relative: float
    _SQRT_2 = np.sqrt(2.0)

    def u(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        return (np.log(x) - np.log(y)) / self.sigma_relative / self._SQRT_2

    def __call__(self, x: np.ndarray, xmin: float, xmax: float) -> np.ndarray:
        xmin_as_arr = np.array(xmin)
        xmax_as_arr = np.array(xmax)
        u_hi = self.u(xmax_as_arr, x)
        u_lo = self.u(xmin_as_arr, x)
        return 0.5 * (erf(u_hi) - erf(u_lo))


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
        return np.clip(value_no_nan, 0.0, None)


class NumberDensityInterp(RedshiftInterp):
    def number_of_sources(self) -> float:
        return float(self.values.sum())

    def __call__(self, z: np.ndarray) -> np.ndarray:
        nz = super().__call__(z)
        nz_norm = np.trapezoid(nz, x=z)
        return nz * self.number_of_sources() / nz_norm


# %%
class PolynomialBias:
    bg0 = 0.5125
    bg1 = 1.377
    bg2 = 0.222
    bg3 = -0.249

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.bg0 + self.bg1 * z + self.bg2 * z**2 + self.bg3 * z**3


class PolynomialMagnificationBias:
    """Cubic s_g(z) from main.tex Appendix popdetails for Euclid photometric galaxies."""

    sg0 = 0.0842
    sg1 = 0.0532
    sg2 = 0.298
    sg3 = -0.0113

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.sg0 + self.sg1 * z + self.sg2 * z**2 + self.sg3 * z**3


# %%
def plot_galazy_nz_and_bias(
    df: pd.DataFrame,
    *,
    output_file: Path | None = None,
) -> None:
    fig, (ax_nz, ax_bz, ax_sz) = plt.subplots(3, 1, figsize=(8, 3 * 5))
    # ax2 = ax1.twinx()
    zbar = df["z_bar"].to_numpy()
    nz = df["n_z"].to_numpy()
    b_z = df["b_z"].to_numpy()
    s_z = df["s_z"].to_numpy()

    nz_interp = RedshiftInterp(zbar, nz)
    b_z_interp = PolynomialBias()
    s_z_interp = PolynomialMagnificationBias()

    z_interp = np.linspace(zbar.min(), zbar.max(), 128)

    ax_nz.scatter(zbar, nz, marker="o", color="tab:blue", label="n(z)")
    ax_bz.scatter(zbar, b_z, marker="s", color="tab:orange", label="b(z)")
    ax_sz.scatter(zbar, s_z, marker="^", color="tab:green", label="s(z)")

    ax_nz.plot(z_interp, nz_interp(z_interp), color="tab:blue", label="n(z) interp")
    ax_bz.plot(z_interp, b_z_interp(z_interp), color="tab:orange", label="b(z) poly")
    ax_sz.plot(z_interp, s_z_interp(z_interp), color="tab:green", label="s(z) poly")

    ax_nz.set_xlabel(r"$\bar{z}$")
    ax_nz.set_ylabel(r"$n(z)$")
    ax_bz.set_ylabel(r"$b(z)$")
    ax_sz.set_ylabel(r"$s(z)$")
    ax_sz.set_xlabel(r"$z$")

    # ax_nz.tick_params(axis="y", labelcolor="tab:blue")
    # ax_bz.tick_params(axis="y", labelcolor="tab:orange")
    # ax_sz.tick_params(axis="y", labelcolor="tab:green")

    ax_nz.set_title("Galaxy number density and bias from EUCLID sample")

    fig.tight_layout()
    if output_file is not None:
        fig.savefig(output_file, dpi=300)


plot_galazy_nz_and_bias(galaxy_clustering_df)

# %% [markdown]
# ## Redshift binning

# %%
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
binning_df["redshift_bin_id"] = np.concatenate(
    [binning_df.index[:-3].to_numpy(), 3 * [np.nan]]
)
binning_df["is_galaxy_bin"] = binning_df["redshift_bin_id"].notna()
binning_df["ell_NL_max"] = gw_data_df["l_NL_max"].to_numpy()
binning_df["ell_max_gal"] = binning_df["ell_NL_max"].where(
    binning_df["is_galaxy_bin"], np.nan
)

_gw_ell_min_redshift = np.array([0.5, 0.75, 1.25])
_gw_ell_min_values = np.array([5, 10, 15, 20])
_gw_redshift_bin_centers = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
_gw_ell_min_indices = np.searchsorted(_gw_ell_min_redshift, _gw_redshift_bin_centers)
binning_df["ell_min_gal"] = _gw_ell_min_values[_gw_ell_min_indices]

_galaxy_binning_df = binning_df.loc[binning_df["is_galaxy_bin"]].dropna(
    subset=["z_min", "z_max", "ell_min_gal", "ell_max_gal"]
)
z_gal = np.linspace(settings.zmin, _galaxy_binning_df["z_max"].max(), settings.n_z_gal)

_galaxy_binning_df


# %% [markdown]
# ## Setting up the galaxy clustering tracers


# %%
@dataclass
class GalaxyBin:
    index: int
    z_min: float
    z_max: float
    ell_min: float
    ell_max: float
    number_density: NumberDensityInterp
    bias: RedshiftInterp | PolynomialBias
    magnification_bias: PolynomialMagnificationBias
    window_function: LogNormalWindowFunction

    @property
    def z_center(self) -> float:
        return 0.5 * (self.z_min + self.z_max)

    @property
    def bias_value(self) -> float:
        return float(self.bias(np.array([self.z_center]))[0])

    @property
    def magnification_bias_value(self) -> float:
        return float(self.magnification_bias(np.array([self.z_center]))[0])

    def windowed_nz(self, z: np.ndarray, normalize: bool = True) -> np.ndarray:
        nz = self.number_density(z)
        window = self.window_function(x=z, xmin=self.z_min, xmax=self.z_max)
        nz_windowed = nz * window
        if normalize:
            norm = np.trapezoid(nz_windowed, x=z)
            if norm > 0:
                nz_windowed /= norm
        return nz_windowed

    def total_number(self, z: np.ndarray) -> float:
        return float(np.trapezoid(self.windowed_nz(z, normalize=False), x=z))

    def shot_noise(self, z: np.ndarray, sky_area_sr: float) -> float:
        return sky_area_sr / self.total_number(z)

    def to_camb_source_window(
        self, z: np.ndarray, *, include_mag: bool
    ) -> SplinedSourceWindow:
        return SplinedSourceWindow(
            source_type="counts",
            z=z,
            W=self.windowed_nz(z, normalize=True),
            bias_z=np.full_like(z, self.bias_value, dtype=float),
            dlog10Ndm=self.magnification_bias_value if include_mag else 0.0,
        )


def create_galaxy_bins(
    *,
    z_min: np.ndarray,
    z_max: np.ndarray,
    ell_min: np.ndarray,
    ell_max: np.ndarray,
    number_density_interp: RedshiftInterp | NumberDensityInterp,
    bias_interp: RedshiftInterp | PolynomialBias,
    magnification_bias: PolynomialMagnificationBias,
    window_function: LogNormalWindowFunction,
) -> list[GalaxyBin]:
    bins: list[GalaxyBin] = []
    for i, (z_min_i, z_max_i, ell_min_i, ell_max_i) in enumerate(
        zip(z_min, z_max, ell_min, ell_max, strict=True)
    ):
        bins.append(
            GalaxyBin(
                index=i,
                z_min=float(z_min_i),
                z_max=float(z_max_i),
                ell_min=float(ell_min_i),
                ell_max=float(ell_max_i),
                number_density=number_density_interp,
                bias=bias_interp,
                magnification_bias=magnification_bias,
                window_function=window_function,
            )
        )
    return bins


# %%
number_density_interp = RedshiftInterp(
    galaxy_clustering_df["z_bar"].to_numpy(), galaxy_clustering_df["n_z"].to_numpy()
)
bias_poly = PolynomialBias()
s_poly_gal = PolynomialMagnificationBias()
window_function = LogNormalWindowFunction(sigma_relative=settings.photoz_sigma_ln_z)

galaxy_bins = create_galaxy_bins(
    z_min=_galaxy_binning_df["z_min"].to_numpy(),
    z_max=_galaxy_binning_df["z_max"].to_numpy(),
    ell_min=_galaxy_binning_df["ell_min_gal"].to_numpy(),
    ell_max=_galaxy_binning_df["ell_max_gal"].to_numpy(),
    number_density_interp=number_density_interp,
    bias_interp=bias_poly,
    magnification_bias=s_poly_gal,
    window_function=window_function,
)


# %%
galaxy_bin_diagnostic_df = pd.DataFrame(
    [
        {
            "bin": bin.index + 1,
            "z_min": bin.z_min,
            "z_max": bin.z_max,
            "ell_min": bin.ell_min,
            "ell_max": bin.ell_max,
            "bias": bin.bias_value,
            "s_mag": bin.magnification_bias_value,
            "total_number": bin.total_number(z_gal),
            "shot_noise": bin.shot_noise(z_gal, settings.euclid_sky_area_sr),
        }
        for bin in galaxy_bins
    ]
)
total_galaxies = galaxy_bin_diagnostic_df["total_number"].sum()
print(f"Total galaxies across all bins: {total_galaxies:.3e}")
galaxy_bin_diagnostic_df


# %% [markdown]
# ### Visualizing the EUCLID binning
#
# Compare this to the leftmost plot of Figure 3 of the paper.


# %%
def plot_survey_bins(
    z_gal: np.ndarray,
    galaxy_bins: list[GalaxyBin],
    sky_area_sr: float = settings.euclid_sky_area_sr,
    *,
    output_file: Path | None = None,
):
    fig, ax = plt.subplots(figsize=(8, 5))

    galaxy_number_density = galaxy_bins[0].number_density(z_gal) / sky_area_sr

    ax.plot(
        z_gal, galaxy_number_density, color="black", lw=2, label="overall n(z)", ls="--"
    )
    ngal_window = 0.0
    for galaxy_bin in galaxy_bins:
        windowed = galaxy_bin.windowed_nz(z_gal, normalize=False) / sky_area_sr
        ngal_window += np.trapezoid(windowed, x=z_gal).item()
        ax.plot(z_gal, windowed, alpha=0.85)
        ax.axvline(galaxy_bin.z_min, color="0.8", lw=0.8, ls="--")
    ax.set(xlabel=r"$z$", ylabel=r"$dN/dzd\Omega$", title="Euclid photo-z bins")

    fig.tight_layout()
    if output_file:
        fig.savefig(output_file, dpi=300)


plot_survey_bins(
    z_gal=z_gal,
    galaxy_bins=galaxy_bins,
)

# %% [markdown]
# ## Computing the $C_\ell$ with CAMB


# %%
def ell_mask_for_pair(bin_i: GalaxyBin, bin_j: GalaxyBin) -> np.ndarray:
    ell_min = max(bin_i.ell_min, bin_j.ell_min)
    ell_max = min(bin_i.ell_max, bin_j.ell_max)
    return (ells >= ell_min) & (ells <= ell_max)


def make_camb_params() -> camb.CAMBparams:
    camb_cosmology_kwargs = cosmology.to_camb_params()
    nonlinear = settings.matter_power_spectrum == "nonlinear"

    params = camb.CAMBparams(
        WantCls=True,
        Want_CMB_lensing=False,
        DoLensing=False,
        want_zstar=False,
        max_l=settings.lmax,
    )
    params.InitPower.set_params(As=cosmology.A_s, ns=cosmology.n_s)
    params.set_cosmology(**camb_cosmology_kwargs)
    params.set_matter_power(
        redshifts=np.linspace(settings.zmin, settings.zmax, min(settings.n_k, 256)),
        kmax=settings.kmax,
        nonlinear=nonlinear,
        silent=True,
    )
    params.NonLinear = (
        camb.model.NonLinear_both if nonlinear else camb.model.NonLinear_none
    )
    params.SourceWindows = [
        bin.to_camb_source_window(z_gal, include_mag=settings.include_mag)
        for bin in galaxy_bins
    ]
    params.SourceTerms.counts_density = True
    params.SourceTerms.counts_redshift = settings.include_rsd
    params.SourceTerms.counts_lensing = settings.include_mag
    params.SourceTerms.counts_velocity = False
    params.SourceTerms.counts_radial = False
    params.SourceTerms.counts_timedelay = False
    params.SourceTerms.counts_ISW = False
    params.SourceTerms.counts_potential = False
    params.SourceTerms.counts_evolve = False
    params.SourceTerms.line_phot_dipole = False
    params.SourceTerms.line_phot_quadrupole = False
    params.SourceTerms.line_basic = True
    params.SourceTerms.line_distortions = True
    params.SourceTerms.line_extra = False
    params.SourceTerms.line_reionization = False
    params.SourceTerms.limber_windows = settings.resolved_integration_method == "limber"
    return params


def compute_camb_gg_matrix() -> np.ndarray:
    nbins = len(galaxy_bins)
    cl = np.empty((ells.size, nbins, nbins), dtype=float)
    camb_params = make_camb_params()
    camb_results = camb.get_results(camb_params)
    source_cls = camb_results.get_source_cls_dict(
        camb_params, lmax=settings.lmax, raw_cl=True
    )
    for i in range(nbins):
        for j in range(i, nbins):
            cl_ij = np.asarray(source_cls[f"W{i + 1}xW{j + 1}"])[ells]
            cl[:, i, j] = cl_ij
            cl[:, j, i] = cl_ij
    return cl


# %%
camb_gg_cl = compute_camb_gg_matrix()
camb_gg_cl.shape

np.save("camb_gg_cl.npy", camb_gg_cl)


# %%
camb_summary = pd.Series(
    {
        "nbins": len(galaxy_bins),
        "nells": len(ells),
        "include_rsd": settings.include_rsd,
        "include_mag": settings.include_mag,
        "matter_power_spectrum": settings.matter_power_spectrum,
        "plot_bin_number": settings.plot_bin_number,
        "plot_bin_index_zero_based": settings.plot_bin_index,
    }
)
camb_summary


# %% [markdown]
# ## Selected bin plot
#
# This figure reproduces the leftmost plot of Figure 1 of the paper.


# %%
def plot_selected_auto_spectrum(bin_index: int) -> None:
    if not 0 <= bin_index < len(galaxy_bins):
        raise ValueError(
            f"plot bin index {bin_index} is out of range for {len(galaxy_bins)} bins."
        )

    galaxy_bin = galaxy_bins[bin_index]
    cl_camb = camb_gg_cl[:, bin_index, bin_index]
    ell_mask = ell_mask_for_pair(galaxy_bin, galaxy_bin)
    positive_cl_mask = ell_mask & np.isfinite(cl_camb) & (cl_camb > 0)

    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.loglog(
        ells[positive_cl_mask],
        cl_camb[positive_cl_mask],
        label="CAMB",
        lw=2.0,
    )
    ax.set_xlabel(r"$\ell$")
    ax.set_ylabel(r"$C_\ell^{gg}$")
    ax.set_title(
        f"Galaxy bin {bin_index + 1}: "
        f"{galaxy_bin.z_min:.3g} < z < {galaxy_bin.z_max:.3g}"
    )
    ax.grid(alpha=0.3)
    ax.legend()


plot_selected_auto_spectrum(settings.plot_bin_index)

# ---
# ruff: noqa: E402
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
# # Euclid GG Benchmark: corrtracers vs pyccl
#
# This notebook bridges the Euclid galaxy setup from `bbhpng_analysis.ipynb`
# with the tracer comparison machinery from `pyccl_comparison.ipynb`.
#
# It builds the same Euclid galaxy bins, log-normal photo-z windows, galaxy
# bias, and magnification bias used in the BBH/PNG analysis, then compares the
# full galaxy-galaxy `C_ell` matrix from corrtracers and pyccl, plus compact
# residual diagnostics.

# %%
from __future__ import annotations

import argparse
import logging
import os
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Literal, Sequence, cast

Path(
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/corrtracers-matplotlib")
).mkdir(parents=True, exist_ok=True)
Path(os.environ.setdefault("XDG_CACHE_HOME", "/private/tmp/corrtracers-cache")).mkdir(
    parents=True, exist_ok=True
)
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyccl as ccl
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.interpolate import CubicSpline
from scipy.special import erf

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import DensityKernel, GalaxyLensingKernel, Kernel, RSDKernel
from corrtracers.observables import GalaxyClustering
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
# ## Settings


# %%
def get_current_dir() -> Path:
    try:
        return Path(__file__).parent
    except NameError:
        return Path.cwd()


ROOT_DIR = get_current_dir().parent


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


class NotebookSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="EUCLID_GG_BENCHMARK_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    zmin: float = Field(default=1.0e-3, gt=0)
    zmax: float = Field(default=8.0, gt=0)
    n_z_gal: int = Field(default=1024, gt=8)
    lmin: int = Field(default=5, ge=0)
    lmax: int = Field(default=1100, gt=0)
    kmin: float = Field(default=1.0e-4, gt=0)
    kmax: float = Field(default=20.0, gt=0)
    n_k: int = Field(default=512, gt=8)
    euclid_sky_area_deg2: float = Field(default=15_000.0, gt=0)
    photoz_sigma_ln_z: float = Field(default=0.05, gt=0)
    include_rsd: bool = True
    include_mag: bool = True
    integration_method: Literal["limber", "fftlog"] = "limber"
    plot_bin_index: int = Field(default=9, ge=0)
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE
    matter_power_spectrum: Literal["linear", "nonlinear"] = "linear"
    fkem_chi_min_index: int = Field(default=1, ge=0)

    @property
    def euclid_sky_area_sr(self) -> float:
        return self.euclid_sky_area_deg2 * (np.pi / 180.0) ** 2

    @model_validator(mode="after")
    def validate_ranges(self) -> "NotebookSettings":
        if self.zmax <= self.zmin:
            raise ValueError("zmax must be greater than zmin.")
        if self.lmax < self.lmin:
            raise ValueError("lmax must be greater than or equal to lmin.")
        if self.kmax <= self.kmin:
            raise ValueError("kmax must be greater than kmin.")
        return self

    @property
    def resolved_integration_method(self) -> Literal["limber", "fftlog"]:
        if self.include_rsd and self.integration_method == "limber":
            return "fftlog"
        return self.integration_method

    @classmethod
    def from_toml(cls, path: str | Path) -> "NotebookSettings":
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls.model_validate(data)

    @classmethod
    def from_cli(cls, args: Sequence[str] | None = None) -> "NotebookSettings":
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", type=Path, default=None)
        parsed, _ = parser.parse_known_args(args=args)
        if parsed.config is not None:
            return cls.from_toml(parsed.config)
        return cls()


settings = NotebookSettings.from_cli()
settings


# %% [markdown]
# ## Fiducial Cosmology and Grids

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

corrtracers_cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=settings.zmin,
    zmax=settings.zmax,
    kmax=settings.kmax,
    lmax=settings.lmax,
    npoints=settings.n_k,
    matter_power_spectrum=settings.matter_power_spectrum,
)

pyccl_cosmology = ccl.Cosmology(
    Omega_c=cosmology_params.Omega_c.value,
    Omega_b=cosmology_params.Omega_b.value,
    h=cosmology_params.h.value,
    n_s=cosmology_params.n_s.value,
    A_s=cosmology_params.A_s.value,
    Omega_k=cosmology_params.Omega_k.value,
    Neff=cosmology_params.Neff.value,
    m_nu=cosmology_params.m_nu.value,
    w0=cosmology_params.w0.value,
    wa=cosmology_params.wa.value,
    transfer_function="boltzmann_camb",
    matter_power_spectrum=settings.matter_power_spectrum,
)

ells = np.arange(settings.lmin, settings.lmax + 1, dtype=int)
k = np.geomspace(settings.kmin, settings.kmax, settings.n_k)


# %% [markdown]
# ## Euclid Galaxy Data and Binning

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
# ## Euclid Galaxy Tracers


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

    def bias_parameter(self) -> Parameter:
        z_center = np.asarray(self.z_center)
        return Parameter(
            name=f"b_gal_{self.index}",
            latex_label=f"b^{{gal}}_{self.index}",
            value=self.bias(z_center).item(),
            bounds=(0, np.inf),
            parameter_type="bias",
        )

    def magnification_bias_parameter(self) -> Parameter:
        z_center = np.array([self.z_center])
        return Parameter(
            name=f"s_gal_{self.index}",
            latex_label=rf"s^{{\mathrm{{gal}}}}_{{{self.index}}}",
            value=float(self.magnification_bias(z_center)[0]),
            parameter_type="bias",
            is_active=False,
        )

    def windowed_nz(self, z: np.ndarray, normalize: bool = True) -> np.ndarray:
        nz = self.number_density(z)
        window = self.window_function(x=z, xmin=self.z_min, xmax=self.z_max)
        nz_windowed = nz * window
        if normalize:
            norm = np.trapezoid(nz_windowed, x=z)
            if norm > 0:
                nz_windowed /= norm
        return nz_windowed

    def to_survey(self, z: np.ndarray, sky_area: float) -> NumberCountsSurvey:
        return NumberCountsSurvey(
            name=f"Euclid galaxy bin {self.index}",
            z=z,
            nz=self.windowed_nz(z, normalize=False),
            sky_area=sky_area,
        )

    def to_kernel(self, z: np.ndarray, bias: Parameter | None = None) -> DensityKernel:
        if bias is None:
            bias = self.bias_parameter()
        return DensityKernel(z, self.windowed_nz(z, normalize=False), bias)

    def to_observable(
        self,
        z: np.ndarray,
        sky_area: float,
        *,
        include_rsd: bool,
        include_mag: bool,
        bias: Parameter | None = None,
        s: Parameter | None = None,
    ) -> GalaxyClustering:
        survey = self.to_survey(z, sky_area)
        density_kernel = self.to_kernel(z, bias=bias)
        kernels = cast(list[Kernel], [density_kernel])
        if include_rsd:
            kernels.append(RSDKernel.from_survey(survey))
        if include_mag:
            if s is None:
                s = self.magnification_bias_parameter()
            kernels.append(GalaxyLensingKernel.from_survey(survey, s=s))
        return GalaxyClustering(
            survey=survey,
            kernels=kernels,
            ell_min=self.ell_min,
            ell_max=self.ell_max,
        )

    def to_pyccl_tracer(
        self,
        cosmology: ccl.Cosmology,
        z: np.ndarray,
        *,
        include_rsd: bool,
        include_mag: bool,
        bias: Parameter | None = None,
        s: Parameter | None = None,
        n_samples: int | None = None,
    ) -> ccl.NumberCountsTracer:
        if bias is None:
            bias = self.bias_parameter()
        if s is None:
            s = self.magnification_bias_parameter()

        dndz = self.windowed_nz(z, normalize=False)
        bias_arg = (z, np.full_like(z, bias.value, dtype=float))
        mag_bias_arg = None
        if include_mag:
            mag_bias_arg = (z, np.full_like(z, s.value, dtype=float))

        return ccl.NumberCountsTracer(
            cosmology,
            dndz=(z, dndz),
            bias=bias_arg,
            mag_bias=mag_bias_arg,
            has_rsd=include_rsd,
            n_samples=n_samples or z.size,
        )


def create_galaxy_bins(
    *,
    z_min: np.ndarray,
    z_max: np.ndarray,
    ell_min: np.ndarray,
    ell_max: np.ndarray,
    number_density_interp: NumberDensityInterp,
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
number_density_interp = NumberDensityInterp(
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

bias_parameters = [bin.bias_parameter() for bin in galaxy_bins]
mag_bias_parameters = [bin.magnification_bias_parameter() for bin in galaxy_bins]

corrtracers_observables = [
    bin.to_observable(
        z_gal,
        settings.euclid_sky_area_sr,
        include_rsd=settings.include_rsd,
        include_mag=settings.include_mag,
        bias=bias,
        s=mag,
    )
    for bin, bias, mag in zip(
        galaxy_bins, bias_parameters, mag_bias_parameters, strict=True
    )
]

pyccl_tracers = [
    bin.to_pyccl_tracer(
        pyccl_cosmology,
        z_gal,
        include_rsd=settings.include_rsd,
        include_mag=settings.include_mag,
        bias=bias,
        s=mag,
        n_samples=settings.n_z_gal,
    )
    for bin, bias, mag in zip(
        galaxy_bins, bias_parameters, mag_bias_parameters, strict=True
    )
]


# %%
galaxy_bin_diagnostic_df = pd.DataFrame(
    [
        {
            "bin": bin.index + 1,
            "z_min": bin.z_min,
            "z_max": bin.z_max,
            "ell_min": bin.ell_min,
            "ell_max": bin.ell_max,
            "bias": bias.value,
            "s_mag": mag.value,
            "total_number": obs.survey.total_number,
            "shot_noise": obs.shot_noise,
        }
        for bin, bias, mag, obs in zip(
            galaxy_bins,
            bias_parameters,
            mag_bias_parameters,
            corrtracers_observables,
            strict=True,
        )
    ]
)
galaxy_bin_diagnostic_df


# %% [markdown]
# ## Full Matrix Benchmark


# %%
def relative_residual(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.divide(
        values - reference,
        reference,
        out=np.zeros_like(values, dtype=float),
        where=np.abs(reference) > 0,
    )


def absolute_residual(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return values - reference


def finite_pair_summary(
    values: np.ndarray,
    reference: np.ndarray,
    absolute_residual_values: np.ndarray,
    relative_residual_values: np.ndarray,
    ell_mask: np.ndarray,
) -> tuple[float, float, float, float, float]:
    mask = (
        ell_mask
        & np.isfinite(values)
        & np.isfinite(reference)
        & np.isfinite(absolute_residual_values)
        & np.isfinite(relative_residual_values)
    )
    if not np.any(mask):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    return (
        float(np.median(np.abs(absolute_residual_values[mask]))),
        float(np.max(np.abs(absolute_residual_values[mask]))),
        float(np.median(np.abs(relative_residual_values[mask]))),
        float(np.max(np.abs(relative_residual_values[mask]))),
        float(np.count_nonzero(mask) / mask.size),
    )


def ell_mask_for_pair(bin_i: GalaxyBin, bin_j: GalaxyBin) -> np.ndarray:
    ell_min = max(bin_i.ell_min, bin_j.ell_min)
    ell_max = min(bin_i.ell_max, bin_j.ell_max)
    return (ells >= ell_min) & (ells <= ell_max)


def compute_corrtracers_gg_matrix() -> np.ndarray:
    integrator = (
        FFTLogSourceTermIntegrator(bias=-0.3, lowring=True)
        if settings.resolved_integration_method == "fftlog"
        else LimberSourceTermIntegrator()
    )
    return AngularClIntegrator(
        observables=corrtracers_observables,
        ells=ells,
        k=k,
        cosmology=corrtracers_cosmology,
        integrator=integrator,
    ).angular_cl_matrix(include_noise=False)


def compute_pyccl_gg_matrix() -> np.ndarray:
    nbins = len(pyccl_tracers)
    cl = np.empty((ells.size, nbins, nbins), dtype=float)
    if settings.resolved_integration_method == "limber":
        kwargs: dict[str, int | float] = {"l_limber": -1}
    else:
        chi = corrtracers_cosmology.comoving_radial_distance(z_gal)
        chi_min = float(chi[min(settings.fkem_chi_min_index, chi.size - 1)])
        kwargs = {
            "l_limber": int(ells[-1] + 10),
            "fkem_chi_min": chi_min,
            "fkem_Nchi": settings.n_z_gal,
        }

    for i, tracer_i in enumerate(pyccl_tracers):
        for j in range(i, nbins):
            logger.info("Computing pyccl C_ell for galaxy bins %s x %s", i + 1, j + 1)
            cl_ij = ccl.angular_cl(
                pyccl_cosmology,
                tracer_i,
                pyccl_tracers[j],
                ells,
                p_of_k_a="delta_matter:delta_matter",
                **kwargs,
            )
            cl[:, i, j] = cl_ij
            cl[:, j, i] = cl_ij
    return cl


def summarize_matrix_residuals(
    corrtracers_cl: np.ndarray, pyccl_cl: np.ndarray
) -> pd.DataFrame:
    abs_residual = absolute_residual(corrtracers_cl, pyccl_cl)
    rel_residual = relative_residual(corrtracers_cl, pyccl_cl)
    rows = []
    for i in range(corrtracers_cl.shape[1]):
        for j in range(i, corrtracers_cl.shape[2]):
            ell_mask = ell_mask_for_pair(galaxy_bins[i], galaxy_bins[j])
            (
                median_abs_residual,
                max_abs_residual,
                median_abs_relative_residual,
                max_abs_relative_residual,
                finite_fraction,
            ) = finite_pair_summary(
                corrtracers_cl[:, i, j],
                pyccl_cl[:, i, j],
                abs_residual[:, i, j],
                rel_residual[:, i, j],
                ell_mask,
            )
            rows.append(
                {
                    "bin_i": i + 1,
                    "bin_j": j + 1,
                    "ell_min": max(galaxy_bins[i].ell_min, galaxy_bins[j].ell_min),
                    "ell_max": min(galaxy_bins[i].ell_max, galaxy_bins[j].ell_max),
                    "n_ells_used": int(np.count_nonzero(ell_mask)),
                    "median_abs_residual": median_abs_residual,
                    "max_abs_residual": max_abs_residual,
                    "median_abs_relative_residual": median_abs_relative_residual,
                    "max_abs_relative_residual": max_abs_relative_residual,
                    "finite_fraction": finite_fraction,
                }
            )
    return pd.DataFrame(rows)


# %%
corrtracers_gg_cl = compute_corrtracers_gg_matrix()
pyccl_gg_cl = compute_pyccl_gg_matrix()
residual_summary_df = summarize_matrix_residuals(corrtracers_gg_cl, pyccl_gg_cl)

aggregate_residual_summary = pd.Series(
    {
        "nbins": len(galaxy_bins),
        "nells": len(ells),
        "include_rsd": settings.include_rsd,
        "include_mag": settings.include_mag,
        "integration_method": settings.resolved_integration_method,
        "median_pair_median_abs_residual": residual_summary_df[
            "median_abs_residual"
        ].median(),
        "max_pair_max_abs_residual": residual_summary_df["max_abs_residual"].max(),
        "median_pair_median_abs_relative_residual": residual_summary_df[
            "median_abs_relative_residual"
        ].median(),
        "max_pair_max_abs_relative_residual": residual_summary_df[
            "max_abs_relative_residual"
        ].max(),
        "min_finite_fraction": residual_summary_df["finite_fraction"].min(),
    }
)
aggregate_residual_summary


# %%
residual_summary_df


# %% [markdown]
# ## Residual Plots


# %%
def plot_residual_metric_summary(residual_summary: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    pair_index = np.arange(len(residual_summary))

    axes[0].plot(
        pair_index,
        residual_summary["median_abs_residual"],
        marker=".",
        lw=1.2,
        label="median",
    )
    axes[0].plot(
        pair_index,
        residual_summary["max_abs_residual"],
        marker=".",
        lw=1.2,
        label="max",
    )
    axes[0].set_yscale("log")
    axes[0].set_xlabel("bin-pair index")
    axes[0].set_ylabel(r"$|C_\ell^\mathrm{corrtracers} - C_\ell^\mathrm{pyccl}|$")
    axes[0].set_title("Absolute residuals")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(
        pair_index,
        residual_summary["median_abs_relative_residual"],
        marker=".",
        lw=1.2,
        label="median",
    )
    axes[1].plot(
        pair_index,
        residual_summary["max_abs_relative_residual"],
        marker=".",
        lw=1.2,
        label="max",
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("bin-pair index")
    axes[1].set_ylabel(r"$|\Delta C_\ell / C_\ell^\mathrm{pyccl}|$")
    axes[1].set_title("Relative residuals")
    axes[1].grid(alpha=0.3)
    axes[1].legend()


plot_residual_metric_summary(residual_summary_df)


# %%
def plot_selected_auto_spectrum(bin_index: int) -> None:
    if not 0 <= bin_index < len(galaxy_bins):
        raise ValueError(
            f"plot_bin_index={bin_index} is out of range for {len(galaxy_bins)} bins."
        )

    cl_corr = corrtracers_gg_cl[:, bin_index, bin_index]
    cl_pyccl = pyccl_gg_cl[:, bin_index, bin_index]
    residual = relative_residual(cl_corr, cl_pyccl)
    positive_cl_mask = np.isfinite(cl_corr) & np.isfinite(cl_pyccl)
    positive_cl_mask &= (cl_corr > 0) & (cl_pyccl > 0)
    residual_mask = np.isfinite(residual) & (np.abs(residual) > 0)

    fig, (ax_cl, ax_residual) = plt.subplots(
        2,
        1,
        figsize=(8, 7),
        sharex=True,
        gridspec_kw={"height_ratios": [2, 1]},
        constrained_layout=True,
    )

    ax_cl.loglog(
        ells[positive_cl_mask],
        cl_corr[positive_cl_mask],
        label="corrtracers",
        lw=2.0,
    )
    ax_cl.loglog(
        ells[positive_cl_mask],
        cl_pyccl[positive_cl_mask],
        label="pyccl",
        lw=1.8,
        ls="--",
    )
    ax_cl.set_ylabel(r"$C_\ell^{gg}$")
    ax_cl.set_title(f"Galaxy bin {bin_index}: auto spectrum")
    ax_cl.grid(alpha=0.3)
    ax_cl.legend()

    ax_residual.loglog(
        ells[residual_mask],
        np.abs(residual[residual_mask]),
        color="black",
        lw=1.8,
    )
    ax_residual.set_xlabel(r"$\ell$")
    ax_residual.set_ylabel(r"$|\Delta C_\ell / C_\ell^\mathrm{pyccl}|$")
    ax_residual.grid(alpha=0.3)


plot_selected_auto_spectrum(settings.plot_bin_index)

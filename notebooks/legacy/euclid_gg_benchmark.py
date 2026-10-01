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
import subprocess
import sys
import tempfile
import textwrap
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
import camb
import camb.model
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyccl as ccl
from camb.sources import SplinedSourceWindow
from corrtracers.correlations import AngularClIntegrator
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import DensityKernel, GalaxyLensingKernel, Kernel, RSDKernel
from corrtracers.observables import GalaxyClustering
from corrtracers.surveys import NumberCountsSurvey
from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.interpolate import CubicSpline
from scipy.special import erf

from corrtracers.cosmology import CAMBCosmology
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.utils import configure_logging

# %config InlineBackend.figure_format = "retina"
# %matplotlib inline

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


ROOT_DIR = get_current_dir().parent.parent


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


settings = NotebookSettings(lmax=300, matter_power_spectrum="linear")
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

ccl_pk = "halofit" if settings.matter_power_spectrum == "nonlinear" else "linear"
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
    matter_power_spectrum=ccl_pk,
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

    def to_camb_source_window(
        self,
        z: np.ndarray,
        *,
        include_mag: bool,
        bias: Parameter | None = None,
        s: Parameter | None = None,
    ) -> SplinedSourceWindow:
        if bias is None:
            bias = self.bias_parameter()
        if s is None:
            s = self.magnification_bias_parameter()

        return SplinedSourceWindow(
            source_type="counts",
            z=z,
            W=self.windowed_nz(z, normalize=True),
            bias_z=np.full_like(z, bias.value, dtype=float),
            dlog10Ndm=s.value if include_mag else 0.0,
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


def compute_corrtracers_gg_matrix() -> tuple[np.ndarray, np.ndarray]:
    integrator = (
        FFTLogSourceTermIntegrator(bias=-0.3, lowring=True)
        if settings.resolved_integration_method == "fftlog"
        else LimberSourceTermIntegrator()
    )
    cl_integrator = AngularClIntegrator(
        observables=corrtracers_observables,
        ells=ells,
        k=k,
        cosmology=corrtracers_cosmology,
        integrator=integrator,
    )
    cl_matrix = cl_integrator.angular_cl_matrix(include_noise=False)
    cl_kernel_matrix = cl_integrator.angular_cl_kernel_matrix()
    return cl_matrix, cl_kernel_matrix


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


def compute_camb_gg_matrix() -> np.ndarray:
    window_matrix = np.stack(
        [bin.windowed_nz(z_gal, normalize=True) for bin in galaxy_bins], axis=0
    )
    bias_values = np.asarray([parameter.value for parameter in bias_parameters])
    s_values = np.asarray([parameter.value for parameter in mag_bias_parameters])
    camb_cosmology_kwargs = cosmology_params.to_camb_params()
    camb_scalar_settings = {
        "lmax": settings.lmax,
        "zmin": settings.zmin,
        "zmax": settings.zmax,
        "kmax": settings.kmax,
        "n_transfer_redshifts": min(settings.n_k, 256),
        "include_rsd": int(settings.include_rsd),
        "include_mag": int(settings.include_mag),
        "limber_windows": int(settings.resolved_integration_method == "limber"),
        "nonlinear": int(settings.matter_power_spectrum == "nonlinear"),
    }

    worker_code = r"""
import sys
import numpy as np
import camb
import camb.model
from camb.sources import SplinedSourceWindow

input_path, output_path = sys.argv[1], sys.argv[2]
data = np.load(input_path)
z = data["z"]
ells = data["ells"].astype(int)
window_matrix = data["window_matrix"]
bias_values = data["bias_values"]
s_values = data["s_values"]
nbins = window_matrix.shape[0]
settings = {name: data[name].item() for name in data.files if name.startswith("setting_")}
cosmology = {name.removeprefix("cosmo_"): data[name].item() for name in data.files if name.startswith("cosmo_")}

windows = [
    SplinedSourceWindow(
        source_type="counts",
        z=z,
        W=window_matrix[index],
        bias_z=np.full_like(z, bias_values[index], dtype=float),
        dlog10Ndm=s_values[index] if settings["setting_include_mag"] else 0.0,
    )
    for index in range(nbins)
]

primordial_as = cosmology.pop("As")
primordial_ns = cosmology.pop("ns")
params = camb.CAMBparams(
    WantCls=True,
    Want_CMB_lensing=False,
    DoLensing=False,
    want_zstar=False,
    max_l=int(settings["setting_lmax"]),
)
params.InitPower.set_params(As=primordial_as, ns=primordial_ns)
params.set_cosmology(**cosmology)
params.set_matter_power(
    redshifts=np.linspace(
        settings["setting_zmin"],
        settings["setting_zmax"],
        int(settings["setting_n_transfer_redshifts"]),
    ),
    kmax=settings["setting_kmax"],
    nonlinear=bool(settings["setting_nonlinear"]),
    silent=True,
)
params.NonLinear = camb.model.NonLinear_both if settings["setting_nonlinear"] else camb.model.NonLinear_none
params.SourceWindows = windows

params.SourceTerms.counts_density = True
params.SourceTerms.counts_redshift = bool(settings["setting_include_rsd"])
params.SourceTerms.counts_lensing = bool(settings["setting_include_mag"])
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
params.SourceTerms.limber_windows = bool(settings["setting_limber_windows"])

results = camb.get_results(params)
source_cls = results.get_source_cls_dict(params, lmax=int(settings["setting_lmax"]), raw_cl=True)
cl = np.empty((ells.size, nbins, nbins), dtype=float)
for i in range(nbins):
    for j in range(i, nbins):
        cl_ij = np.asarray(source_cls[f"W{i + 1}xW{j + 1}"])[ells]
        cl[:, i, j] = cl_ij
        cl[:, j, i] = cl_ij
np.save(output_path, cl)
"""

    with tempfile.TemporaryDirectory(prefix="euclid-gg-camb-") as tempdir:
        tempdir_path = Path(tempdir)
        input_path = tempdir_path / "input.npz"
        output_path = tempdir_path / "output.npy"
        np.savez(
            input_path,
            z=z_gal,
            ells=ells,
            window_matrix=window_matrix,
            bias_values=bias_values,
            s_values=s_values,
            **{f"cosmo_{key}": value for key, value in camb_cosmology_kwargs.items()},
            **{f"setting_{key}": value for key, value in camb_scalar_settings.items()},
        )
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                textwrap.dedent(worker_code),
                input_path,
                output_path,
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if process.returncode != 0:
            raise RuntimeError(
                "CAMB source-window worker failed with "
                f"exit code {process.returncode}.\n"
                f"stdout:\n{process.stdout}\n"
                f"stderr:\n{process.stderr}"
            )
        return np.load(output_path)


def compute_camb_gg_matrix_direct() -> np.ndarray:
    camb_source_windows = [
        bin.to_camb_source_window(
            z_gal,
            include_mag=settings.include_mag,
            bias=bias,
            s=mag,
        )
        for bin, bias, mag in zip(
            galaxy_bins, bias_parameters, mag_bias_parameters, strict=True
        )
    ]
    nbins = len(camb_source_windows)
    cl = np.empty((ells.size, nbins, nbins), dtype=float)
    camb_cosmology_kwargs = cosmology_params.to_camb_params()
    primordial_as = camb_cosmology_kwargs.pop("As")
    primordial_ns = camb_cosmology_kwargs.pop("ns")
    nonlinear = settings.matter_power_spectrum == "nonlinear"

    camb_params = camb.CAMBparams(
        WantCls=True,
        Want_CMB_lensing=False,
        DoLensing=False,
        want_zstar=False,
        max_l=settings.lmax,
    )
    camb_params.InitPower.set_params(As=primordial_as, ns=primordial_ns)
    camb_params.set_cosmology(**camb_cosmology_kwargs)
    camb_params.set_matter_power(
        redshifts=np.linspace(settings.zmin, settings.zmax, min(settings.n_k, 256)),
        kmax=settings.kmax,
        nonlinear=nonlinear,
        silent=True,
    )
    camb_params.NonLinear = (
        camb.model.NonLinear_both if nonlinear else camb.model.NonLinear_none
    )
    camb_params.SourceWindows = camb_source_windows
    camb_params.SourceTerms.counts_density = True
    camb_params.SourceTerms.counts_redshift = settings.include_rsd
    camb_params.SourceTerms.counts_lensing = settings.include_mag
    camb_params.SourceTerms.counts_velocity = False
    camb_params.SourceTerms.counts_radial = False
    camb_params.SourceTerms.counts_timedelay = False
    camb_params.SourceTerms.counts_ISW = False
    camb_params.SourceTerms.counts_potential = False
    camb_params.SourceTerms.counts_evolve = False
    camb_params.SourceTerms.line_basic = True
    camb_params.SourceTerms.line_distortions = True
    camb_params.SourceTerms.limber_windows = (
        settings.resolved_integration_method == "limber"
    )

    camb_results = camb.get_results(camb_params)
    source_cls = camb_results.get_source_cls_dict(
        camb_params, lmax=settings.lmax, raw_cl=True
    )
    for i in range(nbins):
        for j in range(i, nbins):
            key = f"W{i + 1}xW{j + 1}"
            cl_ij = np.asarray(source_cls[key])[ells]
            cl[:, i, j] = cl_ij
            cl[:, j, i] = cl_ij
    return cl


def summarize_matrix_residuals(
    values_cl: np.ndarray, reference_cl: np.ndarray
) -> pd.DataFrame:
    abs_residual = absolute_residual(values_cl, reference_cl)
    rel_residual = relative_residual(values_cl, reference_cl)
    rows = []
    for i in range(values_cl.shape[1]):
        for j in range(i, values_cl.shape[2]):
            ell_mask = ell_mask_for_pair(galaxy_bins[i], galaxy_bins[j])
            (
                median_abs_residual,
                max_abs_residual,
                median_abs_relative_residual,
                max_abs_relative_residual,
                finite_fraction,
            ) = finite_pair_summary(
                values_cl[:, i, j],
                reference_cl[:, i, j],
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
integrator = (
    FFTLogSourceTermIntegrator(bias=-0.3, lowring=True)
    if settings.resolved_integration_method == "fftlog"
    else LimberSourceTermIntegrator()
)
cl_integrator = AngularClIntegrator(
    observables=corrtracers_observables,
    ells=ells,
    k=k,
    cosmology=corrtracers_cosmology,
    integrator=integrator,
)
corrtracers_gg_cl = cl_integrator.angular_cl_matrix(include_noise=False)
corrtracers_gg_kernel_cl = cl_integrator.angular_cl_kernel_matrix()
# corrtracers_gg_cl, corrtracers_gg_kernel_cl = compute_corrtracers_gg_matrix()
pyccl_gg_cl = compute_pyccl_gg_matrix()
camb_gg_cl = compute_camb_gg_matrix()
corrtracers_pyccl_residual_summary_df = summarize_matrix_residuals(
    corrtracers_gg_cl, pyccl_gg_cl
)
corrtracers_camb_residual_summary_df = summarize_matrix_residuals(
    corrtracers_gg_cl, camb_gg_cl
)
pyccl_camb_residual_summary_df = summarize_matrix_residuals(pyccl_gg_cl, camb_gg_cl)

aggregate_residual_summary = pd.Series(
    {
        "nbins": len(galaxy_bins),
        "nells": len(ells),
        "include_rsd": settings.include_rsd,
        "include_mag": settings.include_mag,
        "integration_method": settings.resolved_integration_method,
        "corrtracers_pyccl_median_pair_median_abs_residual": corrtracers_pyccl_residual_summary_df[
            "median_abs_residual"
        ].median(),
        "corrtracers_pyccl_max_pair_max_abs_residual": corrtracers_pyccl_residual_summary_df[
            "max_abs_residual"
        ].max(),
        "corrtracers_pyccl_median_pair_median_abs_relative_residual": corrtracers_pyccl_residual_summary_df[
            "median_abs_relative_residual"
        ].median(),
        "corrtracers_pyccl_max_pair_max_abs_relative_residual": corrtracers_pyccl_residual_summary_df[
            "max_abs_relative_residual"
        ].max(),
        "corrtracers_camb_median_pair_median_abs_relative_residual": corrtracers_camb_residual_summary_df[
            "median_abs_relative_residual"
        ].median(),
        "pyccl_camb_median_pair_median_abs_relative_residual": pyccl_camb_residual_summary_df[
            "median_abs_relative_residual"
        ].median(),
        "min_finite_fraction": min(
            corrtracers_pyccl_residual_summary_df["finite_fraction"].min(),
            corrtracers_camb_residual_summary_df["finite_fraction"].min(),
            pyccl_camb_residual_summary_df["finite_fraction"].min(),
        ),
    }
)
aggregate_residual_summary


# %%
corrtracers_pyccl_residual_summary_df


# %%
corrtracers_camb_residual_summary_df


# %%
pyccl_camb_residual_summary_df


# %% [markdown]
# ## Residual Plots


# %%
def plot_residual_metric_summary(residual_summary: pd.DataFrame, *, title: str) -> None:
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
    axes[0].set_ylabel(r"$|\Delta C_\ell|$")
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
    fig.suptitle(title)


plot_residual_metric_summary(
    corrtracers_pyccl_residual_summary_df, title="corrtracers vs pyccl"
)
plot_residual_metric_summary(
    corrtracers_camb_residual_summary_df, title="corrtracers vs CAMB"
)
plot_residual_metric_summary(pyccl_camb_residual_summary_df, title="pyccl vs CAMB")
plt.show()


# %%
def plot_selected_auto_spectrum(bin_index: int) -> None:
    if not 0 <= bin_index < len(galaxy_bins):
        raise ValueError(
            f"plot_bin_index={bin_index} is out of range for {len(galaxy_bins)} bins."
        )

    cl_corr = corrtracers_gg_cl[:, bin_index, bin_index]
    cl_pyccl = pyccl_gg_cl[:, bin_index, bin_index]
    cl_camb = camb_gg_cl[:, bin_index, bin_index]
    corrtracers_camb_residual = relative_residual(cl_corr, cl_camb)
    pyccl_camb_residual = relative_residual(cl_pyccl, cl_camb)
    positive_cl_mask = np.isfinite(cl_corr) & np.isfinite(cl_pyccl)
    positive_cl_mask &= np.isfinite(cl_camb)
    positive_cl_mask &= (cl_corr > 0) & (cl_pyccl > 0) & (cl_camb > 0)
    corrtracers_residual_mask = np.isfinite(corrtracers_camb_residual)
    corrtracers_residual_mask &= np.abs(corrtracers_camb_residual) > 0
    pyccl_residual_mask = np.isfinite(pyccl_camb_residual)
    pyccl_residual_mask &= np.abs(pyccl_camb_residual) > 0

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
    ax_cl.loglog(
        ells[positive_cl_mask],
        cl_camb[positive_cl_mask],
        label="CAMB",
        lw=1.8,
        ls=":",
    )
    ax_cl.set_ylabel(r"$C_\ell^{gg}$")
    ax_cl.set_title(f"Galaxy bin {bin_index + 1}: auto spectrum")
    ax_cl.grid(alpha=0.3)
    ax_cl.legend()

    ax_residual.loglog(
        ells[corrtracers_residual_mask],
        np.abs(corrtracers_camb_residual[corrtracers_residual_mask]),
        lw=1.8,
        label="corrtracers / CAMB",
    )
    ax_residual.loglog(
        ells[pyccl_residual_mask],
        np.abs(pyccl_camb_residual[pyccl_residual_mask]),
        lw=1.8,
        ls="--",
        label="pyccl / CAMB",
    )
    ax_residual.set_xlabel(r"$\ell$")
    ax_residual.set_ylabel(r"$|\Delta C_\ell / C_\ell^\mathrm{CAMB}|$")
    ax_residual.grid(alpha=0.3)
    ax_residual.legend()


plot_selected_auto_spectrum(settings.plot_bin_index)
plt.show()


# %%
def plot_cells(
    cl_matrix: np.ndarray,
    cl_kernel_matrix: np.ndarray,
    # covariance_matrix: np.ndarray,
    ells: np.ndarray,
    i: int,
    *,
    kernels: Sequence[Kernel],
    kernel_to_observable_mapping: np.ndarray,
    ell_max: float | None = None,
    outfile: Path | None = None,
    output_dir: Path | None = None,
) -> None:
    def kernel_name(kernel: Kernel) -> str:
        if isinstance(kernel, DensityKernel):
            return "density"
        if isinstance(kernel, RSDKernel):
            return "RSD"
        if isinstance(kernel, GalaxyLensingKernel):
            return "lensing"
        return kernel.__class__.__name__

    def kernel_pair_label(kernel1: Kernel, kernel2: Kernel) -> str:
        name1 = kernel_name(kernel1)
        name2 = kernel_name(kernel2)
        return name1 if name1 == name2 else f"{name1}-{name2}"

    def observable_kernel_indices(observable_index: int) -> np.ndarray:
        return np.flatnonzero(kernel_to_observable_mapping == observable_index)

    def unique_kernel_pairs(
        i_obs: int,
        j_obs: int,
    ) -> list[tuple[str, np.ndarray]]:
        left_indices = observable_kernel_indices(i_obs)
        right_indices = observable_kernel_indices(j_obs)
        pairs: list[tuple[str, np.ndarray]] = []
        seen_labels: set[str] = set()

        if i_obs == j_obs:
            for offset, ka in enumerate(left_indices):
                for kb in left_indices[offset:]:
                    contribution = cl_kernel_matrix[:, ka, kb]
                    label = kernel_pair_label(kernels[ka], kernels[kb])
                    if label in seen_labels:
                        continue
                    seen_labels.add(label)
                    if ka != kb:
                        contribution = 2.0 * contribution
                    pairs.append((label, contribution))
            return pairs

        for ka in left_indices:
            for kb in right_indices:
                label = kernel_pair_label(kernels[ka], kernels[kb])
                if label in seen_labels:
                    continue
                seen_labels.add(label)
                contribution = cl_kernel_matrix[:, ka, kb]
                pairs.append((label, contribution))
        return pairs

    def cell_file_stem(kind: str, kernel_pair_label: str) -> str:
        kernel_slug = (
            kernel_pair_label.lower()
            .replace(" ", "_")
            .replace("/", "_")
            .replace("\\", "_")
        )
        return f"cells_{kind}_{kernel_slug}"

    def save_cells(kind: str, kernel_pair_label: str, cells: np.ndarray) -> None:
        if output_dir is None:
            return
        output_dir.mkdir(parents=True, exist_ok=True)
        cells_df = pd.DataFrame({"ell": ells, "cell": cells})
        cells_df.to_csv(
            output_dir / f"{cell_file_stem(kind, kernel_pair_label)}.csv",
            index=False,
        )

    fig, axes = plt.subplots(1, 1, figsize=(8, 5), squeeze=True)
    axes = [axes]
    plot_specs = [
        ("gg", r"$C_\ell^{gg}$", i, i),
    ]

    for ax, (kind, panel_title, i_obs, j_obs) in zip(axes, plot_specs, strict=True):
        for label, contribution in unique_kernel_pairs(
            i_obs,
            j_obs,
        ):
            kwargs = {}
            if np.any(contribution < 0):
                contribution = np.abs(contribution)
                kwargs["ls"] = "--"
            ax.semilogy(ells, contribution, lw=1.5, label=label, **kwargs)
            save_cells(kind, label, contribution)

        # signal = cl_matrix[:, i_obs, j_obs]
        # sigma = np.sqrt(covariance_matrix[:, i_obs, j_obs, i_obs, j_obs])
        # up, down = signal + sigma, signal - sigma
        # ax.fill_between(
        #     ells,
        #     up,
        #     down,
        #     color='tab:orange',
        #     alpha=0.25,
        #     label='1 sigma error (total)',
        # )
        ax.set_title(panel_title)
        ax.set_xlabel(r"$\ell$")
        ax.grid(alpha=0.2)

    axes[0].set_ylabel(r"$C_\ell$")
    axes[0].set_ylim(bottom=1e-10, top=1e-4)
    if ell_max is not None:
        axes[0].set_xlim(left=0, right=ell_max)
    # fig.suptitle(title)

    handles, labels = [], []
    for ax in axes:
        ax_handles, ax_labels = ax.get_legend_handles_labels()
        handles.extend(ax_handles)
        labels.extend(ax_labels)

    unique_handles = []
    unique_labels = []
    seen_labels: set[str] = set()
    for handle, label in zip(handles, labels, strict=True):
        if label in seen_labels:
            continue
        seen_labels.add(label)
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
    if outfile is not None:
        fig.savefig(outfile, dpi=300)


# %%
_i_gal = 9
plot_cells(
    corrtracers_gg_cl,
    corrtracers_gg_kernel_cl,
    # covariance_full,
    ells,
    settings.plot_bin_index - 1,
    # title=f'Auto and cross angular power spectra for bin {_i_gal} (galaxy) and bin {settings.plot_bin_index - 1} (GW)',
    kernels=cl_integrator.kernels,
    kernel_to_observable_mapping=cl_integrator.kernel_to_observable_mapping,
    ell_max=300,
    output_dir=None,
)

# %%

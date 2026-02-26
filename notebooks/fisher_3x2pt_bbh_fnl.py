# %% [markdown]
# # 3x2pt + BBH Fisher Forecasting for f_NL
#
# This notebook computes Fisher matrix forecasts combining:
# - **3x2pt analysis**: Galaxy clustering (g×g), weak lensing (wl×wl), and galaxy-galaxy lensing (g×wl)
# - **BBH clustering**: Binary black hole auto-correlation (b×b) and cross-correlation with CMB lensing (b×k)
#
# We forecast constraints on primordial non-Gaussianity (f_NL) and cosmological parameters.

# %%
import argparse
import logging
import os
import tomllib
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Literal, Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.cosmology.base import BaseCosmology
from corrtracers.derivatives import angular_cl_derivatives
from corrtracers.fisher import FisherResult
from corrtracers.kernel import (
    DensityKernel,
    DensityPNGKernel,
    WeakLensingKernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    WeakLensing,
)
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey
from corrtracers.utils import configure_logging
from corrtracers.windows import GaussianWindow

configure_logging()
logger = logging.getLogger(__name__)

# Limit threading from BLAS/OpenMP libraries to 1 to avoid oversubscription
# when Numba's own thread pool is active. NUMBA_NUM_THREADS is intentionally
# left unset so Numba uses all available cores.
for _var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLAS_NUM_THREADS",
):
    os.environ.setdefault(_var, "1")


def compute_cl_matrix(
    observables,
    *,
    cosmology: BaseCosmology,
    ells: np.ndarray,
    k_arr: np.ndarray,
    include_noise: bool = True,
) -> np.ndarray:
    integrator = AngularClIntegrator(
        observables=observables,
        cosmology=cosmology,
        ells=ells,
        k=k_arr,
        method="limber",
    )
    return integrator.angular_cl_matrix(include_noise=include_noise)


# %% [markdown]
# ## Configuration
#
# All parameters are defined here for easy modification.


# %%
class PathsSettings(BaseModel):
    input_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parent.parent / "inputs"
    )
    output_dir: Path = Field(
        default_factory=lambda: (
            Path(__file__).resolve().parent.parent / "outputs_3x2pt_bbh_fnl"
        )
    )


class CosmologySettings(BaseModel):
    h: float = 0.7
    n_s: float = 0.96
    A_s: float = 2.145e-9
    Omega_c_h2: float = 0.11662
    Omega_b_h2: float = 0.02352
    Omega_k: float = 0.0
    m_nu: float = 0.0
    N_eff: float = 3.046
    universality_relation_p: float = 1.0
    f_nl_fiducial: float = 0.0


class IntegrationSettings(BaseModel):
    lmin: int = 2
    lmax: int = 500
    kmin: float = 1e-4
    kmax: float = 100.0
    npoints: int = 1024
    zmin: float = 1e-3
    zmax_lens_galaxies: float = 1.5
    zmax_source_galaxies: float = 4.0
    zmax_bbh: float = 3.0


class SurveySettings(BaseModel):
    survey_3x2pt: str = "LSST"
    cmb_survey: str = "SO"
    include_cmb_lensing: bool = False
    survey_sky_fraction: float = 0.3466


class WeakLensingSettings(BaseModel):
    shape_noise: float = 0.3


class BBHSettings(BaseModel):
    n_events: float | None = Field(default=None, gt=0)
    distance_uncertainty: float = 0.05
    sky_area_uncertainty_deg2: float = 200.0
    apply_damping: bool = True


class FisherSettings(BaseModel):
    delta_f_nl: float = 1e-3
    delta_f_nl_relative: bool = False
    delta_h: float = 1e-3
    delta_h_relative: bool = True
    omega_b_active: bool = True
    omega_c_active: bool = True
    a_s_active: bool = True
    n_s_active: bool = True
    use_log_1e9_a_s: bool = True
    delta_b_g: float = 1e-3
    delta_b_g_relative: bool = True
    delta_b_bbh: float = 1e-3
    delta_b_bbh_relative: bool = True


class NotebookSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="FISHER_3X2PT_BBH_FNL_",
        env_nested_delimiter="__",
        extra="ignore",
    )

    paths: PathsSettings = Field(default_factory=PathsSettings)
    cosmology: CosmologySettings = Field(default_factory=CosmologySettings)
    integration: IntegrationSettings = Field(default_factory=IntegrationSettings)
    survey: SurveySettings = Field(default_factory=SurveySettings)
    weak_lensing: WeakLensingSettings = Field(default_factory=WeakLensingSettings)
    bbh: BBHSettings = Field(default_factory=BBHSettings)
    fisher: FisherSettings = Field(default_factory=FisherSettings)

    @classmethod
    def from_toml(cls, path: str | Path) -> "NotebookSettings":
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls.model_validate(data)

    @classmethod
    def from_cli(cls, args: Sequence[str] | None = None) -> "NotebookSettings":
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument(
            "--config",
            type=Path,
            default=Path(__file__).resolve().parent.parent
            / "config"
            / "fisher_3x2pt_bbh_fnl.toml",
            help="Path to TOML config file.",
        )
        parsed, _ = parser.parse_known_args(args=args)
        if parsed.config.exists():
            logger.info("Loading settings from %s", parsed.config)
            return cls.from_toml(parsed.config)
        logger.info("Config file %s not found. Using default settings.", parsed.config)
        return cls()


settings = NotebookSettings.from_cli()
settings.paths.output_dir.mkdir(parents=True, exist_ok=True)

# Shared tracer parameter across all relevant kernels.
f_nl_param = Parameter(
    name="f_NL",
    value=settings.cosmology.f_nl_fiducial,
    parameter_type="fnl",
    latex_label=r"$f_{\mathrm{NL}}$",
    is_active=True,
    finite_differencing_step=settings.fisher.delta_f_nl,
    finite_differencing_is_relative=settings.fisher.delta_f_nl_relative,
)


def a_s_to_log_1e9_a_s(a_s: float) -> float:
    """Convert A_s to log(1e9 * A_s)."""
    return float(np.log(1e9 * a_s))


def log_1e9_a_s_to_a_s(log_1e9_a_s: float) -> float:
    """Convert log(1e9 * A_s) back to A_s."""
    return float(np.exp(log_1e9_a_s) / 1e9)


# %% [markdown]
# ## Cosmology Setup

# %%
logger.info(
    "Initializing cosmology with params: %s",
    settings.cosmology.model_dump(exclude={"universality_relation_p", "f_nl_fiducial"}),
)
cosmology_params = CosmologyParams.from_dict(
    settings.cosmology.model_dump(exclude={"universality_relation_p", "f_nl_fiducial"})
)
cosmology_params.h.is_active = True
cosmology_params.Omega_b.is_active = settings.fisher.omega_b_active
cosmology_params.Omega_c.is_active = settings.fisher.omega_c_active
cosmology_params.A_s.is_active = settings.fisher.a_s_active
cosmology_params.n_s.is_active = settings.fisher.n_s_active

log_1e9_a_s_bounds = (
    a_s_to_log_1e9_a_s(cosmology_params.A_s.bounds[0]),
    a_s_to_log_1e9_a_s(cosmology_params.A_s.bounds[1]),
)
log_1e9_a_s_param = Parameter(
    name="log_1e9_A_s",
    value=a_s_to_log_1e9_a_s(cosmology_params.A_s.value),
    parameter_type="cosmology",
    latex_label=r"$\log(10^9 A_s)$",
    bounds=log_1e9_a_s_bounds,
    is_active=settings.fisher.a_s_active,
)

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=settings.integration.zmin,
    zmax=settings.integration.zmax_bbh,
    kmax=settings.integration.kmax,
    lmax=settings.integration.lmax,
    npoints=settings.integration.npoints,
)

ells = np.arange(settings.integration.lmin, settings.integration.lmax + 1)
k_arr = np.geomspace(
    settings.integration.kmin, settings.integration.kmax, settings.integration.npoints
)

z_lens = np.linspace(
    settings.integration.zmin,
    settings.integration.zmax_lens_galaxies,
    settings.integration.npoints,
)
z_source = np.linspace(
    settings.integration.zmin,
    settings.integration.zmax_source_galaxies,
    settings.integration.npoints,
)
z_bbh = np.linspace(
    settings.integration.zmin,
    settings.integration.zmax_bbh,
    settings.integration.npoints,
)

# %% [markdown]
# ## Observable Setup
#
# Create observables for galaxy clustering, weak lensing, BBH clustering, and CMB lensing.

# %%
logger.info("Loading '%s' number counts survey", settings.survey.survey_3x2pt)
survey = NumberCountsSurvey.from_file(
    settings.survey.survey_3x2pt, cosmology, input_dir=settings.paths.input_dir
)

if settings.survey.include_cmb_lensing:
    logger.info("Loading '%s' CMB lensing survey", settings.survey.cmb_survey)
    cmb_survey = CMBLensingSurvey.from_noise_file(
        settings.survey.cmb_survey, input_dir=settings.paths.input_dir
    )
else:
    cmb_survey = None

# %% [markdown]
# ## Defining number density for LSST sources


# %%
def lsst_number_density(z: np.ndarray, z0: float, alpha: float) -> np.ndarray:
    """Example LSST-like galaxy number density distribution."""
    pdf_no_norm = z**2 * np.exp(-((z / z0) ** alpha))
    norm = np.trapezoid(pdf_no_norm, x=z)
    if norm > 0:
        np.divide(pdf_no_norm, norm, out=pdf_no_norm)
    return pdf_no_norm


lens_number_density = lsst_number_density(z_lens, z0=0.26, alpha=0.9)
source_number_density = lsst_number_density(z_source, z0=0.11, alpha=0.68)


# %% [markdown]
# ## Window functions


# %%
def lsst_gaussian_window(
    zc: float, galaxy_type: Literal["source", "lens"]
) -> GaussianWindow:
    """Example LSST-like Gaussian window function for source or lens galaxies.

    References
    ----------
    - https://arxiv.org/pdf/2312.16289 (Eq. 9)
    """
    if galaxy_type == "source":
        sigma_z = 0.05 * (1 + zc)
    elif galaxy_type == "lens":
        sigma_z = 0.03 * (1 + zc)
    else:
        raise ValueError("galaxy_type must be 'source' or 'lens'")
    return GaussianWindow(z_center=zc, sigma=sigma_z)


@dataclass
class LSSTRedshiftBin:
    bin: int
    zc: float
    bias: float
    number_density: float  # arcmin2
    ell_min: float
    ell_max: float
    galaxy_type: Literal["source", "lens"]

    @property
    def number_density_per_sr(self) -> float:
        """Convert number density from arcmin^2 to sr^-1."""
        arcmin2_to_sr = (np.pi / 180 / 60) ** 2
        return self.number_density / arcmin2_to_sr

    def number_of_sources(self, fsky: float) -> float:
        return self.number_density_per_sr * 4 * np.pi * fsky

    @property
    def gaussian_window(self) -> GaussianWindow:
        return lsst_gaussian_window(self.zc, self.galaxy_type)

    def to_density_kernel(
        self,
        z: np.ndarray,
        nz: np.ndarray,
        fsky: float,
        bias: Parameter | None = None,
    ):
        nz_with_norm = nz * self.number_of_sources(fsky)
        bias_param = bias or Parameter(
            name=f"b_lsst_{self.bin}",
            value=self.bias,
            parameter_type="bias",
            latex_label=rf"$b_{{\mathrm{{LSST}},{self.bin}}}$",
        )
        return DensityKernel(z, nz_with_norm, bias_param).apply_window(
            self.gaussian_window
        )

    def to_weak_lensing_kernel(self, z: np.ndarray, nz: np.ndarray, fsky: float):
        nz_with_norm = nz * self.number_of_sources(fsky)
        return WeakLensingKernel(z, nz_with_norm).apply_window(self.gaussian_window)


# Extracting data from Table 1 of paper
# --- LENS DATA ---
# Columns: Bin, z_peak, n_density, bias, l_min, l_max
lens_data = np.array(
    [
        [1, 0.255, 2.63, 1.09, 50, 217],
        [2, 0.355, 3.54, 1.15, 50, 294],
        [3, 0.455, 4.10, 1.21, 50, 369],
        [4, 0.545, 4.32, 1.27, 50, 432],
        [5, 0.645, 4.29, 1.33, 50, 499],
        [6, 0.745, 4.08, 1.40, 50, 562],
        [7, 0.845, 3.76, 1.46, 50, 622],
        [8, 0.945, 3.39, 1.53, 50, 679],
        [9, 1.045, 2.99, 1.60, 50, 732],
        [10, 1.145, 2.60, 1.67, 50, 783],
    ]
)

lsst_lens_samples_bins = [
    LSSTRedshiftBin(
        bin=int(row[0]),
        zc=row[1],
        number_density=row[2],
        bias=row[3],
        ell_min=row[4],
        ell_max=row[5],
        galaxy_type="lens",
    )
    for row in lens_data
]

# --- SOURCE DATA ---
# Columns: Bin, z_peak, shape_noise, bias, l_min, l_max
# Note: n_density (5.4) and noise (0.26) are constant based on the ditto marks
source_data = np.array(
    [
        [1, 0.335, 5.4, 0.26, 50, 500],
        [2, 0.585, 5.4, 0.26, 50, 500],
        [3, 0.855, 5.4, 0.26, 50, 500],
        [4, 1.195, 5.4, 0.26, 50, 500],
        [5, 1.675, 5.4, 0.26, 50, 500],
    ]
)

lsst_source_samples_bins = [
    LSSTRedshiftBin(
        bin=int(row[0]),
        zc=row[1],
        number_density=row[2],
        bias=row[3],
        ell_min=row[4],
        ell_max=row[5],
        galaxy_type="source",
    )
    for row in source_data
]
num_lens_bins = len(lsst_lens_samples_bins)
num_source_bins = len(lsst_source_samples_bins)

galaxy_bias_params_lens = [
    Parameter(
        name=f"b_g_lens_{bin.bin}",
        value=bin.bias,
        parameter_type="bias",
        latex_label=rf"$b_{{g,\mathrm{{lens}}}}^{{{bin.bin}}}$",
        is_active=True,
        finite_differencing_step=settings.fisher.delta_b_g,
        finite_differencing_is_relative=settings.fisher.delta_b_g_relative,
    )
    for bin in lsst_lens_samples_bins
]


# %% [markdown]
# ## Creating 3x2pt kernels and observables

# %%

# Kernels for galaxy clustering (density + PNG)
logger.info(
    "Building 3x2pt kernels: %d lens bins, %d source bins",
    num_lens_bins,
    num_source_bins,
)
wl_kernels_source = [
    bin.to_weak_lensing_kernel(
        z_source, source_number_density, settings.survey.survey_sky_fraction
    )
    for bin in lsst_source_samples_bins
]

density_kernels_lens = [
    bin.to_density_kernel(
        z_lens,
        lens_number_density,
        settings.survey.survey_sky_fraction,
        bias=bias_param,
    )
    for bin, bias_param in zip(
        lsst_lens_samples_bins, galaxy_bias_params_lens, strict=True
    )
]
density_kernels_png_lens = [
    DensityPNGKernel.from_density_kernel(
        kernel,
        f_nl_param,
        p=settings.cosmology.universality_relation_p,
    )
    for kernel in density_kernels_lens
]


# %% [markdown]
# ### Plotting the galaxy clustering and weak lensing window functions


# %%
def plot_kernels(
    ax: Axes,
    kernels: Sequence[DensityKernel | WeakLensingKernel],
    **kwargs,
):
    for kernel in kernels:
        ax.plot(kernel.z, kernel.nz)
    ax.set(**kwargs)


fig, (ax_lens, ax_source) = plt.subplots(1, 2)
plot_kernels(
    ax_lens,
    density_kernels_lens,
    xlabel=r"$z$",
    ylabel=r"$n(z)$",
    title="LSST lens galaxies",
)
plot_kernels(
    ax_source,
    wl_kernels_source,
    xlabel=r"$z$",
    ylabel=r"$n(z)$",
    title="LSST source galaxies",
)
fig.tight_layout()
plt.show()


# Observables
obs_wl_source = [
    WeakLensing(
        survey,
        kernels=[wl_kernel],
        shape_noise=settings.weak_lensing.shape_noise,
        ell_min=bin.ell_min,
        ell_max=bin.ell_max,
    )
    for wl_kernel, bin in zip(wl_kernels_source, lsst_source_samples_bins, strict=True)
]
# Lens galaxies have only position information
obs_g_lens = [
    GalaxyClustering(
        survey,
        kernels=[density_kernel, density_kernel_png],
        ell_min=bin.ell_min,
        ell_max=bin.ell_max,
    )
    for density_kernel, density_kernel_png, bin in zip(
        density_kernels_lens,
        density_kernels_png_lens,
        lsst_lens_samples_bins,
        strict=True,
    )
]

logger.info(
    "Created %d LSST observables (%d WL, %d GC lens)",
    len(obs_wl_source) + len(obs_g_lens),
    len(obs_wl_source),
    len(obs_g_lens),
)
obs_lsst = obs_wl_source + obs_g_lens
logger.info("Computing LSST C_ell matrix (shape check)")
cls_lsst = compute_cl_matrix(
    obs_lsst, cosmology=cosmology, ells=ells, k_arr=k_arr, include_noise=False
)
print(cls_lsst.shape)


# %%
def plot_3x2pt_cls_for_observable_pair(
    cls_matrix: np.ndarray, ells: np.ndarray, i: int, j: int
):
    fig, (ax_yy, ax_yg, ax_gg) = plt.subplots(1, 3)

    _i = i * 3 + j
    ax_yy.loglog(ells, cls_matrix[:, _i, _i])
    ax_yg.loglog(ells, cls_matrix[:, _i, _i + 1])
    ax_gg.loglog(ells, cls_matrix[:, _i + 1, _i + 1])
    ax_yy.set_title("gg")
    ax_yg.set_title("wlwl")
    ax_gg.set_title("gwl")
    plt.show()


# plot_3x2pt_cls_for_observable_pair(cls_lsst, ells, 5, 3)

# %% [markdown]
# ## Binary black hole clustering
#
# In the next cells, we set up the BBH clustering bins.


# %%
def star_formation_rate(z: np.ndarray) -> np.ndarray:
    num = (1 + z) ** 2.6
    denom = 1 + ((1 + z) / 3.2) ** 6.2
    return num / denom


def normalized_bbh_number_density(z: np.ndarray, cosmology: BaseCosmology):
    sfr = star_formation_rate(z)
    # Differential comoving volume (for flat spacetimes)
    chi = cosmology.comoving_radial_distance(z)
    h = cosmology.hubble_parameter(z, units="inverse_Mpc")
    dvc_dz = 4 * np.pi * chi**2 / h
    pdf_no_norm = sfr * dvc_dz / (1 + z)
    norm = np.trapezoid(pdf_no_norm, z)
    np.divide(pdf_no_norm, norm, out=pdf_no_norm)
    return pdf_no_norm


def luminosity_distance_to_redshift(dl: np.ndarray, cosmology: BaseCosmology):
    z_interp = np.linspace(1e-4, 20, 256)
    dl_interp = cosmology.luminosity_distance(z_interp)
    return np.interp(dl, dl_interp, z_interp)


@dataclass
class BBHBin:
    zc: float
    bias: float
    number_density: float  # arcmin
    ell_min: float
    ell_max: float

    @property
    def number_density_sr(self):
        """Convert number density from arcmin^2 to sr^-1."""
        arcmin2_to_sr = (np.pi / 180 / 60) ** 2
        return self.number_density / arcmin2_to_sr

    @property
    def number_of_sources(self) -> float:
        return self.number_density_sr * 4 * np.pi

    def dlc(self, cosmology: BaseCosmology) -> float:
        "Luminosity distance at the bin center"
        return cosmology.luminosity_distance(self.zc).item()

    def convolve_with_gaussian_window(
        self, z: np.ndarray, nz: np.ndarray, cosmology: BaseCosmology, sigma: float
    ) -> np.ndarray:
        """Convolve a number density with a Gaussian window function (in luminosity distance)"""
        dlc = self.dlc(cosmology)
        sigma_dl = dlc * sigma
        dl_window = GaussianWindow(dlc, sigma_dl)
        dl = cosmology.luminosity_distance(z)
        jacobian = np.gradient(dl, z)
        return nz * dl_window(dl) * jacobian

    def to_kernel(
        self,
        z: np.ndarray,
        cosmology: BaseCosmology,
        sigma: float,
        bias: Parameter | None = None,
    ):
        nz = normalized_bbh_number_density(z, cosmology) * self.number_density_sr
        convolved_nz = self.convolve_with_gaussian_window(z, nz, cosmology, sigma)
        bias_param = bias or Parameter(
            name=f"b_bbh_z{self.zc:.2f}",
            value=self.bias,
            parameter_type="bias",
            latex_label=r"$b_{\mathrm{BBH}}$",
        )
        return DensityKernel(z, convolved_nz, bias_param)


# Column Format: [Setup, Bin, n_density, l_min, l_max, z_peak, b_GW]
# Note: n_density values are in units of arcmin^-2
data_setup_1 = np.array(
    [
        [1, 1, 1.14e-05, 2, 30, 0.27, 1.31],
        [1, 2, 1.14e-05, 2, 30, 0.36, 1.44],
        [1, 3, 1.14e-05, 2, 30, 0.43, 1.48],
    ]
)
data_setup_2 = np.array(
    [
        [2, 1, 1.14e-04, 2, 60, 0.27, 1.31],
        [2, 2, 1.14e-04, 2, 60, 0.36, 1.44],
        [2, 3, 1.14e-04, 2, 60, 0.43, 1.48],
        [2, 4, 1.60e-04, 2, 60, 0.48, 1.57],
        [2, 5, 1.60e-04, 2, 60, 0.59, 1.60],
        [2, 6, 1.60e-04, 2, 60, 0.70, 1.64],
        [2, 7, 1.60e-04, 2, 60, 0.79, 1.69],
        [2, 8, 1.60e-04, 2, 60, 0.86, 1.73],
        [2, 9, 1.60e-04, 2, 60, 0.93, 1.77],
        [2, 10, 1.60e-04, 2, 60, 0.98, 1.80],
        [2, 11, 1.60e-04, 2, 60, 1.04, 1.83],
        [2, 12, 1.60e-04, 2, 60, 1.25, 1.94],
    ]
)
data_setup_3 = np.array(
    [
        [3, 1, 1.14e-03, 2, 90, 0.27, 1.31],
        [3, 2, 1.14e-03, 2, 90, 0.36, 1.44],
        [3, 3, 1.14e-03, 2, 90, 0.43, 1.48],
        [3, 4, 1.60e-03, 2, 90, 0.48, 1.57],
        [3, 5, 1.60e-03, 2, 90, 0.59, 1.60],
        [3, 6, 1.60e-03, 2, 90, 0.70, 1.64],
        [3, 7, 1.60e-03, 2, 90, 0.79, 1.69],
        [3, 8, 1.60e-03, 2, 90, 0.86, 1.73],
        [3, 9, 1.60e-03, 2, 90, 0.93, 1.77],
        [3, 10, 1.60e-03, 2, 90, 0.98, 1.80],
        [3, 11, 1.60e-03, 2, 90, 1.04, 1.83],
        [3, 12, 1.60e-03, 2, 90, 1.25, 1.94],
        [3, 13, 4.20e-03, 2, 57, 1.43, 2.03],
        [3, 14, 4.20e-03, 2, 57, 1.60, 2.11],
        [3, 15, 4.20e-03, 2, 57, 1.75, 2.19],
        [3, 16, 4.20e-03, 2, 57, 1.91, 2.26],
        [3, 17, 4.20e-03, 2, 57, 2.06, 2.33],
        [3, 18, 4.20e-03, 2, 57, 2.22, 2.50],
        [3, 19, 4.20e-03, 2, 57, 2.40, 2.58],
    ]
)
bbh_bins_setup3 = [
    BBHBin(
        zc=row[5],
        bias=row[6],
        number_density=row[2],
        ell_min=row[3],
        ell_max=row[4],
    )
    for row in data_setup_3
]

bbh_bias_params = [
    Parameter(
        name=f"b_bbh_{i + 1}",
        value=bin.bias,
        parameter_type="bias",
        latex_label=rf"$b_{{\mathrm{{BBH}}}}^{{{i + 1}}}$",
        is_active=True,
        finite_differencing_step=settings.fisher.delta_b_bbh,
        finite_differencing_is_relative=settings.fisher.delta_b_bbh_relative,
    )
    for i, bin in enumerate(bbh_bins_setup3)
]

logger.info("Building BBH kernels for %d bins (setup 3)", len(bbh_bins_setup3))
bbh_n_events_from_survey = sum(bin.number_of_sources for bin in bbh_bins_setup3)
effective_bbh_n_events = (
    settings.bbh.n_events
    if settings.bbh.n_events is not None
    else bbh_n_events_from_survey
)
logger.info("Total number of BBH sources from bins: %.6g", bbh_n_events_from_survey)
if settings.bbh.n_events is None:
    logger.info("Using BBH n_events from bins: %.6g", effective_bbh_n_events)
else:
    logger.info("Using configured BBH n_events: %.6g", effective_bbh_n_events)
bbh_kernels_setup3 = [
    bin.to_kernel(
        z_bbh,
        cosmology,
        sigma=settings.bbh.distance_uncertainty,
        bias=bias_param,
    )
    for bin, bias_param in zip(bbh_bins_setup3, bbh_bias_params, strict=True)
]
bbh_png_kernels_setup3 = [
    DensityPNGKernel.from_density_kernel(
        kernel,
        f_NL=f_nl_param,
        p=settings.cosmology.universality_relation_p,
    )
    for kernel in bbh_kernels_setup3
]

# %% [markdown]
# ### Plotting the BBH window functions


# %%
fig, ax = plt.subplots()
plot_kernels(
    ax, bbh_kernels_setup3, xlabel=r"$z$", ylabel="r$n(z)$", title="BBH setup 3"
)
fig.show()


# %% [markdown]
# ### BBH observables

# %%
nz_bbh = normalized_bbh_number_density(z_bbh, cosmology) * effective_bbh_n_events
bbh_survey = NumberCountsSurvey("BBH", z_bbh, nz_bbh, 4 * np.pi)
obs_bbh = [
    BinaryBlackHoleClustering(
        bbh_survey,
        [kernel, kernel_png],
        sky_area_uncertainty=(
            settings.bbh.sky_area_uncertainty_deg2
            if settings.bbh.apply_damping
            else None
        ),
        ell_min=bin.ell_min,
        ell_max=bin.ell_max,
    )
    for kernel, kernel_png, bin in zip(
        bbh_kernels_setup3, bbh_png_kernels_setup3, bbh_bins_setup3, strict=True
    )
]

# %% [markdown]
# ## CMB Lensing

# %%
if settings.survey.include_cmb_lensing and cmb_survey is not None:
    logger.info("Setting up CMB lensing observable")
    obs_k = CMBLensing(cmb_survey)
else:
    logger.info(
        "Skipping CMB lensing observable (settings.survey.include_cmb_lensing=False)"
    )
    obs_k = None


# %% [markdown]
# ## Compute Angular Power Spectra
#
# 3x2pt: gg, wlwl, gwl. BBH: bb, bk. Also compute kk for completeness.


# %%
def compute_pair_cl(obs_i, obs_j) -> np.ndarray:
    if obs_i is obs_j:
        integrator = AngularClIntegrator(
            observables=[obs_i],
            cosmology=cosmology,
            ells=ells,
            k=k_arr,
            method="limber",
        )
        return integrator.angular_cl_matrix(include_noise=False)[:, 0, 0]

    integrator = AngularClIntegrator(
        observables=[obs_i, obs_j],
        cosmology=cosmology,
        ells=ells,
        k=k_arr,
        method="limber",
    )
    return integrator.angular_cl_matrix(include_noise=False)[:, 0, 1]


obs_g = obs_g_lens[0]
obs_wl = obs_wl_source[0]
obs_b = obs_bbh[0]

cl_gg = compute_pair_cl(obs_g, obs_g)
cl_wlwl = compute_pair_cl(obs_wl, obs_wl)
cl_gwl = compute_pair_cl(obs_g, obs_wl)
cl_bb = compute_pair_cl(obs_b, obs_b)
if settings.survey.include_cmb_lensing and obs_k is not None:
    cl_bk = compute_pair_cl(obs_b, obs_k)
    cl_kk = compute_pair_cl(obs_k, obs_k)
else:
    cl_bk = np.full_like(ells, np.nan, dtype=float)
    cl_kk = np.full_like(ells, np.nan, dtype=float)

# %% [markdown]
# ## Fisher Matrix Computation
#
# Compute Fisher matrices for:
# - 3x2pt only (g, wl)
# - 3x2pt + BBH + CMB lensing (g, wl, b, k)


# %%
def min_f_sky(observables):
    return min(obs.f_sky for obs in observables)


# %%
def log_cl_matrix_condition_numbers(label: str, cl_matrix: np.ndarray) -> None:
    conds = np.array([np.linalg.cond(cl) for cl in cl_matrix], dtype=np.float64)
    finite = np.isfinite(conds)

    if not np.any(finite):
        logger.warning("%s C_ell condition numbers are all non-finite.", label)
        return

    finite_conds = conds[finite]
    logger.info(
        "%s C_ell condition numbers: min=%.3e, median=%.3e, max=%.3e",
        label,
        float(np.min(finite_conds)),
        float(np.median(finite_conds)),
        float(np.max(finite_conds)),
    )

    n_bad = int(np.sum(~finite))
    if n_bad > 0:
        logger.warning(
            "%s C_ell has %d/%d non-finite condition numbers.",
            label,
            n_bad,
            conds.size,
        )


# %%
def log_matrix_condition_number(label: str, matrix: np.ndarray) -> None:
    cond = float(np.linalg.cond(matrix))
    logger.info("%s condition number: %.3e", label, cond)


# %%
observables_3x2pt = obs_lsst
if settings.survey.include_cmb_lensing and obs_k is not None:
    observables_full = obs_lsst + obs_bbh + [obs_k]
else:
    observables_full = obs_lsst + obs_bbh

f_sky_3x2pt = min_f_sky(observables_3x2pt)
f_sky_full = min_f_sky(observables_full)
logger.info("f_sky: 3x2pt=%.4f, full=%.4f", f_sky_3x2pt, f_sky_full)

logger.info(
    "Active parameters: cosmology=%s, f_NL, %d galaxy bias (lens), %d BBH bias",
    [
        p.name
        for p in [
            cosmology_params.h,
            cosmology_params.Omega_b,
            cosmology_params.Omega_c,
            log_1e9_a_s_param
            if settings.fisher.use_log_1e9_a_s
            else cosmology_params.A_s,
            cosmology_params.n_s,
        ]
        if p.is_active
    ],
    len(galaxy_bias_params_lens),
    len(bbh_bias_params),
)

active_cosmology_params = [cosmology_params.h]
if settings.fisher.omega_b_active:
    active_cosmology_params.append(cosmology_params.Omega_b)
if settings.fisher.omega_c_active:
    active_cosmology_params.append(cosmology_params.Omega_c)
if settings.fisher.a_s_active:
    active_cosmology_params.append(
        log_1e9_a_s_param if settings.fisher.use_log_1e9_a_s else cosmology_params.A_s
    )
if settings.fisher.n_s_active:
    active_cosmology_params.append(cosmology_params.n_s)

# Active parameters for 3x2pt and full analyses
active_params_3x2pt = galaxy_bias_params_lens + active_cosmology_params + [f_nl_param]
active_params_full = (
    galaxy_bias_params_lens + bbh_bias_params + active_cosmology_params + [f_nl_param]
)


# %%
def make_cosmology_context(
    base_cosmology_params: CosmologyParams,
) -> Callable[[str, float], AbstractContextManager[CAMBCosmology]]:
    @contextmanager
    def with_cosmology(param_name: str, param_value: float) -> Iterator[CAMBCosmology]:
        if settings.fisher.use_log_1e9_a_s and param_name == "log_1e9_A_s":
            param = base_cosmology_params.A_s
            clipped = float(
                np.clip(
                    log_1e9_a_s_to_a_s(param_value),
                    param.bounds[0],
                    param.bounds[1],
                )
            )
            with param.with_value(clipped):
                yield CAMBCosmology.from_params(
                    base_cosmology_params,
                    zmin=settings.integration.zmin,
                    zmax=settings.integration.zmax_bbh,
                    kmax=settings.integration.kmax,
                    lmax=settings.integration.lmax,
                    npoints=settings.integration.npoints,
                )
            return

        if param_name not in CosmologyParams.param_names():
            raise ValueError(f"Unknown cosmological parameter '{param_name}'.")

        param = getattr(base_cosmology_params, param_name)
        clipped = float(np.clip(param_value, param.bounds[0], param.bounds[1]))
        with param.with_value(clipped):
            yield CAMBCosmology.from_params(
                base_cosmology_params,
                zmin=settings.integration.zmin,
                zmax=settings.integration.zmax_bbh,
                kmax=settings.integration.kmax,
                lmax=settings.integration.lmax,
                npoints=settings.integration.npoints,
            )

    return with_cosmology


cosmology_context = make_cosmology_context(cosmology_params)

integrator_3x2pt = AngularClIntegrator(
    observables=observables_3x2pt,
    cosmology=cosmology,
    ells=ells,
    k=k_arr,
    method="limber",
)
integrator_full = AngularClIntegrator(
    observables=observables_full,
    cosmology=cosmology,
    ells=ells,
    k=k_arr,
    method="limber",
)

# %%
# Compute fiducial C_ell matrices (with noise)
logger.info(
    "Computing fiducial C_ell matrix for 3x2pt (%d observables)",
    len(observables_3x2pt),
)
cl_matrix_3x2pt = integrator_3x2pt.angular_cl_matrix(include_noise=True)
logger.info("3x2pt C_ell matrix shape: %s", cl_matrix_3x2pt.shape)
if not np.all(np.isfinite(cl_matrix_3x2pt)):
    n_bad = np.sum(~np.isfinite(cl_matrix_3x2pt))
    logger.warning(
        "3x2pt C_ell matrix contains %d non-finite value(s) (NaN or Inf).", n_bad
    )
log_cl_matrix_condition_numbers("3x2pt", cl_matrix_3x2pt)
logger.info(
    "Computing fiducial C_ell matrix for full analysis (%d observables)",
    len(observables_full),
)
cl_matrix_full = integrator_full.angular_cl_matrix(include_noise=True)
logger.info("Full C_ell matrix shape: %s", cl_matrix_full.shape)
if not np.all(np.isfinite(cl_matrix_full)):
    n_bad = np.sum(~np.isfinite(cl_matrix_full))
    logger.warning(
        "Full C_ell matrix contains %d non-finite value(s) (NaN or Inf).", n_bad
    )
log_cl_matrix_condition_numbers("full", cl_matrix_full)

# %%
# Compute derivatives for Fisher parameters (3x2pt)
logger.info("Computing Fisher derivatives (3x2pt)")

_, cl_derivatives_3x2pt = angular_cl_derivatives(
    parameters=active_params_3x2pt,
    integrator=integrator_3x2pt,
    delta=settings.fisher.delta_h,
    relative=settings.fisher.delta_h_relative,
    include_noise=True,
    cosmology_context=cosmology_context,
)

logger.info("Computing 3x2pt Fisher matrix (%d parameters)", len(active_params_3x2pt))
fisher_3x2pt = FisherResult.from_derivatives(
    cl_derivatives=cl_derivatives_3x2pt,
    cl_matrix=cl_matrix_3x2pt,
    parameters=active_params_3x2pt,
    ells=ells,
    observables=observables_3x2pt,
)
log_matrix_condition_number("3x2pt Fisher matrix", fisher_3x2pt.matrix)

# %%
# Compute derivatives for Fisher parameters (full)
logger.info("Computing Fisher derivatives (full)")

_, cl_derivatives_full = angular_cl_derivatives(
    parameters=active_params_full,
    integrator=integrator_full,
    delta=settings.fisher.delta_h,
    relative=settings.fisher.delta_h_relative,
    include_noise=True,
    cosmology_context=cosmology_context,
)

# BBH damping is applied via the observable prefactor.

logger.info("Computing full Fisher matrix (%d parameters)", len(active_params_full))
fisher_full = FisherResult.from_derivatives(
    cl_derivatives=cl_derivatives_full,
    cl_matrix=cl_matrix_full,
    parameters=active_params_full,
    ells=ells,
    observables=observables_full,
)
log_matrix_condition_number("full Fisher matrix", fisher_full.matrix)

# %% [markdown]
# ## Results Comparison

# %%
logger.info("Computing marginalized errors")
marg_3x2pt = fisher_3x2pt.marginalized_errors()
marg_full = fisher_full.marginalized_errors()

print("=" * 60)
print("Marginalized 1-sigma errors (ALL parameters, before bias marginalization):")
print("-" * 60)
print(f"{'Parameter':<25} {'3x2pt':>15} {'3x2pt+BBH':>15}")
print("-" * 60)
for parameter in fisher_3x2pt.parameters:
    sigma_3x2pt = marg_3x2pt[parameter.name]
    sigma_full = marg_full.get(parameter.name)
    full_str = f"{sigma_full:.6g}" if sigma_full is not None else "N/A"
    print(f"  {parameter.name:<23} {sigma_3x2pt:>15.6g} {full_str:>15}")
# Print parameters only in full analysis (BBH bias params)
for parameter in fisher_full.parameters:
    if parameter.name not in marg_3x2pt:
        print(f"  {parameter.name:<23} {'N/A':>15} {marg_full[parameter.name]:>15.6g}")
print("=" * 60)

# %% [markdown]
# ### Diagnostic: unmarginalized vs marginalized errors
#
# Unmarginalized errors (1/sqrt(F_ii)) show the raw Fisher information on each
# parameter, ignoring correlations. Comparing with marginalized errors reveals
# how much information is lost to parameter degeneracies.

# %%
print("\n" + "=" * 70)
print("DIAGNOSTIC: Unmarginalized (1/sqrt(F_ii)) vs Marginalized errors")
print("-" * 70)
print(
    f"{'Parameter':<20} {'unmarg 3x2pt':>12} {'marg 3x2pt':>12} {'unmarg full':>12} {'marg full':>12}"
)
print("-" * 70)
for i, parameter in enumerate(fisher_3x2pt.parameters):
    unmarg_3x2pt = 1.0 / np.sqrt(fisher_3x2pt.matrix[i, i])
    j_full = next(
        k for k, p in enumerate(fisher_full.parameters) if p.name == parameter.name
    )
    unmarg_full = 1.0 / np.sqrt(fisher_full.matrix[j_full, j_full])
    print(
        f"  {parameter.name:<18} {unmarg_3x2pt:>12.6g} {marg_3x2pt[parameter.name]:>12.6g}"
        f" {unmarg_full:>12.6g} {marg_full[parameter.name]:>12.6g}"
    )
for i, parameter in enumerate(fisher_full.parameters):
    if parameter.name not in marg_3x2pt:
        unmarg_full = 1.0 / np.sqrt(fisher_full.matrix[i, i])
        print(
            f"  {parameter.name:<18} {'N/A':>12} {'N/A':>12}"
            f" {unmarg_full:>12.6g} {marg_full[parameter.name]:>12.6g}"
        )
print("=" * 70)

# %%
# Correlation matrix for the full Fisher analysis
cov_full = fisher_full.covariance()
std_full = np.sqrt(np.diag(cov_full))
corr_full = cov_full / np.outer(std_full, std_full)

fnl_idx_full = next(i for i, p in enumerate(fisher_full.parameters) if p.name == "f_NL")
print("\n" + "=" * 60)
print("DIAGNOSTIC: Correlation of f_NL with other parameters (full)")
print("-" * 60)
for i, parameter in enumerate(fisher_full.parameters):
    r = corr_full[fnl_idx_full, i]
    marker = " <-- STRONG" if abs(r) > 0.5 else ""
    print(f"  {parameter.name:<25} r = {r:+.4f}{marker}")
print("=" * 60)

# %%
# Test: full analysis with BBH biases FIXED (not active)
# This isolates whether BBH data improves f_NL when biases aren't marginalised
active_params_full_fixed_bbh_bias = (
    galaxy_bias_params_lens + active_cosmology_params + [f_nl_param]
)
fisher_full_fixed_bbh_bias = FisherResult.from_derivatives(
    cl_derivatives=np.stack(
        [
            cl_derivatives_full[i]
            for i, p in enumerate(fisher_full.parameters)
            if p.name in {pp.name for pp in active_params_full_fixed_bbh_bias}
        ],
        axis=0,
    ),
    cl_matrix=cl_matrix_full,
    parameters=active_params_full_fixed_bbh_bias,
    ells=ells,
    observables=observables_full,
)
marg_full_fixed_bbh_bias = fisher_full_fixed_bbh_bias.marginalized_errors()
print("\n" + "=" * 60)
print("DIAGNOSTIC: f_NL constraint with BBH data but BBH biases FIXED")
print("-" * 60)
print(f"  3x2pt only:                   sigma(f_NL) = {marg_3x2pt['f_NL']:.6g}")
print(
    f"  3x2pt+BBH (BBH bias fixed):   sigma(f_NL) = {marg_full_fixed_bbh_bias['f_NL']:.6g}"
)
print(f"  3x2pt+BBH (BBH bias free):    sigma(f_NL) = {marg_full['f_NL']:.6g}")
print("=" * 60)

labels = ["3x2pt", "3x2pt+BBH"]
vals = [marg_3x2pt["f_NL"], marg_full["f_NL"]]

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(labels, vals, color=["tab:blue", "tab:orange"])
ax.set_ylabel(r"$\sigma(f_{\mathrm{NL}})$")
ax.set_title("Fisher Forecast Comparison")
fig.tight_layout()
fig.savefig(settings.paths.output_dir / "sigma_fnl_comparison.png")

# %% [markdown]
# ## Save Results

# %%
np.savez(
    settings.paths.output_dir / "fisher_3x2pt_bbh_fnl_results.npz",
    include_cmb_lensing=settings.survey.include_cmb_lensing,
    ells=ells,
    cl_gg=cl_gg,
    cl_wlwl=cl_wlwl,
    cl_gwl=cl_gwl,
    cl_bb=cl_bb,
    cl_bk=cl_bk,
    cl_kk=cl_kk,
    f_sky_3x2pt=f_sky_3x2pt,
    f_sky_full=f_sky_full,
    fisher_matrix_3x2pt=fisher_3x2pt.matrix,
    fisher_matrix_full=fisher_full.matrix,
    parameter_names=np.array([parameter.name for parameter in fisher_full.parameters]),
    parameter_values=np.array(
        [parameter.value for parameter in fisher_full.parameters]
    ),
    sigma_marg_3x2pt=np.array(
        [marg_3x2pt[parameter.name] for parameter in fisher_3x2pt.parameters]
    ),
    sigma_marg_full=np.array(
        [marg_full[parameter.name] for parameter in fisher_full.parameters]
    ),
)

fisher_3x2pt_no_bias = fisher_3x2pt.marginalize_bias_parameters()
marg_3x2pt_no_bias = fisher_3x2pt_no_bias.marginalized_errors()
fisher_full_no_bias = fisher_full.marginalize_bias_parameters()
marg_full_no_bias = fisher_full_no_bias.marginalized_errors()

print("\n" + "=" * 60)
print("1-sigma errors AFTER marginalizing over bias parameters:")
print("-" * 60)
print(f"{'Parameter':<25} {'3x2pt':>15} {'3x2pt+BBH':>15}")
print("-" * 60)
for parameter in fisher_full_no_bias.parameters:
    sigma_3x2pt = marg_3x2pt_no_bias.get(parameter.name)
    sigma_full = marg_full_no_bias[parameter.name]
    s3 = f"{sigma_3x2pt:.6g}" if sigma_3x2pt is not None else "N/A"
    print(f"  {parameter.name:<23} {s3:>15} {sigma_full:>15.6g}")
print("=" * 60)

settings_dump_path = settings.paths.output_dir / "fisher_3x2pt_bbh_fnl_settings.json"
settings_dump_path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")

logger.info("Settings saved to %s", settings_dump_path)
logger.info("Results saved to %s", settings.paths.output_dir)
logger.info("Done.")

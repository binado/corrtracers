# %% [markdown]
# # 3x2pt + BBH Fisher Forecasting for $f_{\rm{NL}}$
#
# This notebook computes Fisher matrix forecasts of cosmological parameters from the angular power spectra of different tracers of matter. We largely follow the methodology outlined in
#
# Tracers:
# - 3x2pt (Galaxy clustering $gg$, cosmic shear $\gamma \gamma$, and galaxy-galaxy lensing $g \gamma$) for an LSST-like survey
# - Binary black hole (BBH) clustering for an XG detector configuration and its cross-correlations with other tracers ($bb$, $bg$, $b\gamma$)
#
# We also forecast constraints on local primordial non-Gaussianity ($f_{\rm{NL}}$).
#
# **Relativistic number counts:** With `include_relativistic_counts=True` (default), lens galaxy and BBH observables include RSD and magnification-bias lensing kernels in addition to the density (and PNG) kernels; angular $C_\ell$ use FFTLog integration. Set `include_relativistic_counts=False` for Limber integration and density-only counts.

# %%
import argparse
import logging
import os
import tomllib
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterator, Literal, Sequence, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.axes import Axes
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.special import erf

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.cosmology.base import BaseCosmology
from corrtracers.covariance import cl_matrix_covariance
from corrtracers.derivatives import angular_cl_derivatives
from corrtracers.fisher import FisherResult
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import (
    DensityKernel,
    DensityPNGKernel,
    GalaxyLensingKernel,
    Kernel,
    RSDKernel,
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

# %config InlineBackend.figure_format = "retina"


# %%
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
        integrator=angular_cl_source_integrator(),
    )
    return integrator.angular_cl_matrix(include_noise=include_noise)


# %% [markdown]
# ## Configuration
#
# All parameters are defined here for easy modification.


# %%
def get_current_dir() -> Path:
    try:
        return Path(__file__).parent
    except NameError:
        # __file__ is not defined, e.g., in interactive environments
        return Path.cwd()


class PathsSettings(BaseModel):
    input_dir: Path = Field(default_factory=lambda: get_current_dir().parent / "inputs")
    output_dir: Path = Field(
        default_factory=lambda: (get_current_dir().parent / "outputs_3x2pt_bbh_fnl")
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
    universality_relation_p: float = 1.6
    f_nl_fiducial: float = 0.0
    matter_power_spectrum: Literal["linear", "nonlinear"] = "linear"


class IntegrationSettings(BaseModel):
    lmin: int = 2
    lmax: int = 1000
    kmin: float = 1e-4
    kmax: float = 100.0
    npoints: int = 4096
    zmin: float = 1e-3
    zmax_lens_galaxies: float = 1.5
    zmax_source_galaxies: float = 4.0
    zmax_bbh: float = 3.0


class SurveySettings(BaseModel):
    survey_3x2pt: str = "LSST"
    cmb_survey: str = "SO"
    include_cmb_lensing: bool = False
    include_relativistic_counts: bool = True
    survey_sky_fraction: float = 0.3466
    ell_min: int | None = Field(default=None, gt=0)


class WeakLensingSettings(BaseModel):
    shape_noise: float = 0.26


class BBHSettings(BaseModel):
    data_setup: Literal[1, 2, 3] = 3
    n_events: float | None = Field(default=None, gt=0)
    distance_uncertainty: float | None = Field(default=None, gt=0)
    sky_area_uncertainty_deg2: float = 200.0
    apply_damping: bool = False
    network_includes_ce: bool = True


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
        toml_file=get_current_dir().parent / "config" / "fisher_3x2pt_bbh_fnl.toml",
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
            default=get_current_dir().parent / "config" / "fisher_3x2pt_bbh_fnl.toml",
            help="Path to TOML config file.",
        )
        parsed, _ = parser.parse_known_args(args=args)
        if parsed.config.exists():
            logger.info("Loading settings from %s", parsed.config)
            return cls.from_toml(parsed.config)
        logger.info("Config file %s not found. Using default settings.", parsed.config)
        return cls()


settings = NotebookSettings(
    paths=PathsSettings(output_dir=get_current_dir().parent / "fnl/test-spectroscopic"),
    survey=SurveySettings(ell_min=None, include_relativistic_counts=False),
    cosmology=CosmologySettings(
        matter_power_spectrum="linear", universality_relation_p=1.0
    ),
    bbh=BBHSettings(data_setup=3, distance_uncertainty=None, n_events=None),
    fisher=FisherSettings(omega_b_active=True, n_s_active=True),
)
settings.paths.output_dir.mkdir(parents=True, exist_ok=True)


def angular_cl_source_integrator() -> (
    LimberSourceTermIntegrator | FFTLogSourceTermIntegrator
):
    """Match reproduce_main_density_only.ipynb: FFTLog with fixed kwargs when relativistic counts are on."""
    if settings.survey.include_relativistic_counts:
        return FFTLogSourceTermIntegrator(bias=0.1, lowring=True, padding_factor=3)
    return LimberSourceTermIntegrator()


logger.info(
    "Angular C_ell integration: %s",
    "fftlog (relativistic number counts)"
    if settings.survey.include_relativistic_counts
    else "limber",
)

# Shared tracer parameter across all relevant kernels.
f_nl_param = Parameter(
    name="f_NL",
    value=settings.cosmology.f_nl_fiducial,
    parameter_type="fnl",
    latex_label="f_{\\mathrm{NL}}",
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


settings.model_dump()

# %% [markdown]
# ## Cosmology setup
#
# We set up CAMB with the fiducial cosmological parameters, as well as the redshift arrays for the tracers.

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
    name="logA_s",
    value=a_s_to_log_1e9_a_s(cosmology_params.A_s.value),
    parameter_type="cosmology",
    latex_label="\\log(10^9 A_s)",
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
    matter_power_spectrum=settings.cosmology.matter_power_spectrum,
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
# ## Survey setup
#
# We create observables for galaxy clustering, weak lensing, BBH clustering, and CMB lensing.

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
# ## Window functions for LSST galaxies
#
# In this section, we implement the assumptions outlined in Section 3 of the paper.
#
# ### Galaxy number density
#
# We implement Eq. (9) of the paper, namely
#
# $$
# n(z) \propto z^2 \exp\left[-\left(\frac{z}{z_0}\right)^\alpha\right]
# $$


# %%
def lsst_number_density(z: np.ndarray, z0: float, alpha: float) -> np.ndarray:
    r"""Example LSST-like galaxy number density distribution

    .. math::
        n(z) \propto z^2 \exp\left[-\left(\frac{z}{z_0}\right)^\alpha\right]

    Eq. (9) of the paper.
    """
    arg = (z / z0) ** alpha
    pdf_no_norm = z**2 * np.exp(-arg)
    norm = np.trapezoid(pdf_no_norm, x=z)
    if norm > 0:
        np.divide(pdf_no_norm, norm, out=pdf_no_norm)
    return pdf_no_norm


lens_nz = lsst_number_density(z_lens, z0=0.26, alpha=0.9)
source_nz = lsst_number_density(z_source, z0=0.11, alpha=0.68)


class PolynomialMagnificationBias:
    """Cubic s_g(z) from main.tex appendix (Euclid photometric); same as reproduce_main_density_only.ipynb."""

    sg0 = 0.0842
    sg1 = 0.0532
    sg2 = 0.298
    sg3 = -0.0113

    def __call__(self, z: np.ndarray) -> np.ndarray:
        return self.sg0 + self.sg1 * z + self.sg2 * z**2 + self.sg3 * z**3


def gw_magnification_bias_s(includes_ce: bool) -> Callable[[np.ndarray], np.ndarray]:
    """Fiducial s_GW(z) from main.tex Table bias_GW (coefficients are s_GW * 10^3)."""

    if includes_ce:
        c = np.array([-5.59e-3, 29.2e-3, 3.44e-3, 2.58e-3])
    else:
        c = np.array([-8.3e-3, 45.4e-3, 13.6e-3, -2.04e-3])

    def eval_s(z: np.ndarray) -> np.ndarray:
        z = np.asarray(z, dtype=float)
        return c[0] + c[1] * z + c[2] * z**2 + c[3] * z**3

    return eval_s


# %% [markdown]
# ### Window functions
#
# The number density is weighted by the probability that a galaxy at true redshift z is observed inside each photometric bin.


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


def tomographic_bin_edges(bin_centers: npt.ArrayLike) -> np.ndarray:
    """Infer contiguous bin edges from tabulated bin centers."""
    centers = np.asarray(bin_centers, dtype=float)
    if centers.ndim != 1 or len(centers) < 2:
        raise ValueError("At least two bin centers are required to infer bin edges.")
    inner_edges = 0.5 * (centers[:-1] + centers[1:])
    first_edge = max(0.0, centers[0] - 0.5 * (centers[1] - centers[0]))
    last_edge = centers[-1] + 0.5 * (centers[-1] - centers[-2])
    return np.concatenate([[first_edge], inner_edges, [last_edge]])


@dataclass
class LSSTRedshiftBin:
    """Data class representing a redshift bin for LSST lens or source galaxies.
    Used to store bin-specific properties and convert to density and weak lensing kernels.
    """

    bin: int
    zc: float
    z_min: float
    z_max: float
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

    def photoz_bin_probability(self, z: np.ndarray) -> np.ndarray:
        """Probability that true redshift z is assigned to this photo-z bin."""
        sigma = self.gaussian_window.sigma
        sqrt2_sigma = np.sqrt(2.0) * sigma
        return 0.5 * (
            erf((self.z_max - z) / sqrt2_sigma) - erf((self.z_min - z) / sqrt2_sigma)
        )

    def dn_dz_unnorm_photoz_selected(
        self,
        z: np.ndarray,
        nz: np.ndarray,
        fsky: float,
    ) -> np.ndarray:
        """Unnormalized per-bin true dn/dz after photo-z bin selection."""
        nz_with_norm = nz * self.number_of_sources(fsky)
        return self.apply_photoz_bin_selection(z, nz_with_norm)

    def apply_photoz_bin_selection(
        self,
        z: np.ndarray,
        nz: np.ndarray,
    ) -> np.ndarray:
        """Apply this bin's integrated Gaussian photo-z selection probability."""
        return nz * self.photoz_bin_probability(z)

    def to_density_kernel(
        self,
        z: np.ndarray,
        nz: np.ndarray,
        fsky: float,
        bias: Parameter | None = None,
    ):
        windowed_nz = self.dn_dz_unnorm_photoz_selected(z, nz, fsky)
        bias_param = bias or Parameter(
            name=f"b_lsst_{self.bin}",
            value=self.bias,
            parameter_type="bias",
            latex_label=f"b_{{\\mathrm{{LSST}},{self.bin}}}",
        )
        return DensityKernel(z, windowed_nz, bias_param)

    def to_weak_lensing_kernel(self, z: np.ndarray, nz: np.ndarray, fsky: float):
        windowed_nz = self.dn_dz_unnorm_photoz_selected(z, nz, fsky)
        return WeakLensingKernel(z, windowed_nz)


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

lens_edges = tomographic_bin_edges(lens_data[:, 1])
lsst_lens_samples_bins = [
    LSSTRedshiftBin(
        bin=int(row[0]),
        zc=row[1],
        z_min=edges[0],
        z_max=edges[1],
        number_density=row[2],
        bias=row[3],
        ell_min=settings.survey.ell_min
        if settings.survey.ell_min is not None
        else row[4],
        ell_max=row[5],
        galaxy_type="lens",
    )
    for row, edges in zip(lens_data, zip(lens_edges[:-1], lens_edges[1:]), strict=True)
]

# --- SOURCE DATA ---
# Columns: Bin, z_peak, number_density, shape_noise?, l_min, l_max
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

source_edges = tomographic_bin_edges(source_data[:, 1])
lsst_source_samples_bins = [
    LSSTRedshiftBin(
        bin=int(row[0]),
        zc=row[1],
        z_min=edges[0],
        z_max=edges[1],
        number_density=row[2],
        bias=row[3],
        ell_min=settings.survey.ell_min
        if settings.survey.ell_min is not None
        else row[4],
        ell_max=row[5],
        galaxy_type="source",
    )
    for row, edges in zip(
        source_data, zip(source_edges[:-1], source_edges[1:]), strict=True
    )
]
num_lens_bins = len(lsst_lens_samples_bins)
num_source_bins = len(lsst_source_samples_bins)

# Creating bias parameters for each lens bins
# They will enter the Fisher matrix calculation
galaxy_bias_params_lens = [
    Parameter(
        name=f"b_g_lens_{bin.bin}",
        value=bin.bias,
        parameter_type="bias",
        latex_label=f"b_{{\\mathrm{{g,lens}}}}^{{{bin.bin}}}",
        is_active=True,
    )
    for bin in lsst_lens_samples_bins
]


# %% [markdown]
# In the cell below, we plot the resulting per-bin number density for the source and lens galaxies. Compare this to Fig. (2) of the paper.


# %%
def plot_number_densities(
    bins: Sequence[LSSTRedshiftBin],
    z_lens: npt.NDArray[np.floating],
    z_source: npt.NDArray[np.floating],
) -> None:
    fig, (ax_lens, ax_source) = plt.subplots(1, 2, figsize=(12, 5))
    for galaxy_bin in bins:
        if galaxy_bin.galaxy_type == "lens":
            z = z_lens
            nz = galaxy_bin.apply_photoz_bin_selection(z, lens_nz)
            nz /= np.trapezoid(nz, z)
            ax_lens.plot(z, nz)
        elif galaxy_bin.galaxy_type == "source":
            z = z_source
            nz = galaxy_bin.apply_photoz_bin_selection(z, source_nz)
            nz /= np.trapezoid(nz, z)
            ax_source.plot(z, nz)
    ax_lens.set_title("LSST Lenses")
    ax_source.set_title("LSST Sources")
    fig.tight_layout()


plot_number_densities(
    lsst_lens_samples_bins + lsst_source_samples_bins, z_lens, z_source
)

# %% [markdown]
# ### Creating 3x2pt kernels and observables
#
# With the window functions and bias parameters set, we can create the 3x2pt kernels that enter the calculation of the angular power spectra.

# %%
logger.info(
    "Building 3x2pt kernels for %d lens bins, %d source bins",
    num_lens_bins,
    num_source_bins,
)
wl_kernels_source = [
    bin.to_weak_lensing_kernel(z_source, source_nz, settings.survey.survey_sky_fraction)
    for bin in lsst_source_samples_bins
]

density_kernels_lens = [
    bin.to_density_kernel(
        z_lens,
        lens_nz,
        settings.survey.survey_sky_fraction,
        bias=bias_param,
    )
    for bin, bias_param in zip(
        lsst_lens_samples_bins, galaxy_bias_params_lens, strict=True
    )
]
# Add PNG contribution to density kernels
density_kernels_png_lens = [
    DensityPNGKernel.from_density_kernel(
        kernel,
        f_nl_param,
        p=settings.cosmology.universality_relation_p,
    )
    for kernel in density_kernels_lens
]


# %%
# Observables
obs_wl_source = [
    WeakLensing(
        survey,
        kernels=[wl_kernel],
        shape_noise=settings.weak_lensing.shape_noise,
        ell_min=bin.ell_min + 1,
        ell_max=bin.ell_max - 1,
    )
    for wl_kernel, bin in zip(wl_kernels_source, lsst_source_samples_bins, strict=True)
]
# Lens galaxies: shared survey (density-only) or per-bin survey + RSD + lensing
if settings.survey.include_relativistic_counts:
    s_poly_gal = PolynomialMagnificationBias()
    sky_area_lsst = settings.survey.survey_sky_fraction * 4 * np.pi
    obs_g_lens = []
    for bin, _bias_param, density_kernel, density_kernel_png in zip(
        lsst_lens_samples_bins,
        galaxy_bias_params_lens,
        density_kernels_lens,
        density_kernels_png_lens,
        strict=True,
    ):
        dn_dz = bin.dn_dz_unnorm_photoz_selected(
            z_lens,
            lens_nz,
            settings.survey.survey_sky_fraction,
        )
        survey_lens = NumberCountsSurvey(
            f"LSST lens bin {bin.bin}",
            z_lens,
            dn_dz,
            sky_area_lsst,
        )
        s_gal = Parameter(
            name=f"s_gal_lens_{bin.bin}",
            value=float(s_poly_gal(np.array([bin.zc]))[0]),
            parameter_type="bias",
            latex_label=rf"s^{{\mathrm{{gal}}}}_{{{bin.bin}}}",
            is_active=False,
        )
        kernels_gc = cast(
            list[Kernel],
            [
                density_kernel,
                density_kernel_png,
                RSDKernel.from_survey(survey_lens),
                GalaxyLensingKernel.from_survey(survey_lens, s=s_gal),
            ],
        )
        obs_g_lens.append(
            GalaxyClustering(
                survey_lens,
                kernels=kernels_gc,
                ell_min=bin.ell_min + 1,
                ell_max=bin.ell_max - 1,
            )
        )
else:
    obs_g_lens = [
        GalaxyClustering(
            survey,
            kernels=[density_kernel, density_kernel_png],
            ell_min=bin.ell_min + 1,
            ell_max=bin.ell_max - 1,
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


# %% [markdown]
# In the cell below, we plot the impact of $f_{\mathrm{NL}}$ on the 3x2pt angular power spectrum for two representative bins. Compare the plot to Fig. (1) of the paper.


# %%
def plot_3x2pt_cls_for_observable_pair(
    fig: plt.Figure,
    axes: Sequence[Axes],
    label: str,
    galaxy_clustering_observable: GalaxyClustering,
    weak_lensing_observable: WeakLensing,
    cosmology: BaseCosmology,
    ells: npt.NDArray,
    k: npt.NDArray,
):
    ax_gg, ax_yg, ax_yy = axes
    integrator = AngularClIntegrator(
        observables=[galaxy_clustering_observable, weak_lensing_observable],
        cosmology=cosmology,
        ells=ells,
        k=k,
        integrator=angular_cl_source_integrator(),
    )
    cls_matrix = integrator.angular_cl_matrix(include_noise=False)
    f_sky = [galaxy_clustering_observable.f_sky, weak_lensing_observable.f_sky]
    cov = cl_matrix_covariance(cls_matrix, ells, f_sky_per_observable=f_sky)

    # Plot gg auto-correlation
    signal = cls_matrix[:, 0, 0]
    err = np.sqrt(cov[:, 0, 0, 0, 0])
    ax_gg.loglog(ells, signal, label=label)
    ax_gg.fill_between(ells, signal + err, signal - err, alpha=0.3)

    # Plot g\gamma cross-correlation
    signal = cls_matrix[:, 0, 1]
    err = np.sqrt(cov[:, 0, 1, 0, 1])
    ax_yg.loglog(ells, signal, label=label)
    ax_yg.fill_between(ells, signal + err, signal - err, alpha=0.3)

    # Plot \gamma-\gamma auto-correlation
    signal = cls_matrix[:, 1, 1]
    err = np.sqrt(cov[:, 1, 1, 1, 1])
    ax_yy.loglog(ells, signal, label=label)
    ax_yy.fill_between(ells, signal + err, signal - err, alpha=0.3)

    ax_yy.set(xlabel=r"$\ell$", ylabel=r"$C^{\gamma \gamma}_\ell$")
    ax_yg.set(xlabel=r"$\ell$", ylabel=r"$C^{g \gamma}_\ell$")
    ax_gg.set(xlabel=r"$\ell$", ylabel=r"$C^{g g}_\ell$")
    ax_yy.legend()
    ax_gg.legend()
    ax_yg.legend()
    fig.tight_layout()


fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fnl_values = [-500, 0, 500]
ells_plot = np.arange(10, 501)
for fnl in fnl_values:
    with f_nl_param.with_value(fnl):
        plot_3x2pt_cls_for_observable_pair(
            fig,
            axes,
            label=f"$f_{{\\mathrm{{NL}}}}={fnl}$",
            galaxy_clustering_observable=obs_g_lens[2],  # lens bin 3
            weak_lensing_observable=obs_wl_source[4],  # source bin 5
            cosmology=cosmology,
            ells=ells_plot,
            k=k_arr,
        )

# %% [markdown]
# As we can see from the above plot, the impact of the scale-dependent bias induced by $f_{\mathrm{NL}}$ is only relevant on large scales, for $\ell < 50$. Also, while the cosmic shear power spectrum $C^{\gamma \gamma}_\ell$ is unaffected by the scale-dependent bias (it traces the matter density directly), its addition is relevant in the galaxy-galaxy lensing spectra $C^{g \gamma}_\ell$ which has a different behavior for negative values of $f_{\mathrm{NL}}$ than the galaxy clustering auto-correlation $C^{gg}_\ell$.
#
# Note that our error bars are larger than those presented in the paper because we don't perform any binning over $\ell$, see Eq. (10).

# %% [markdown]
# ## Binary black hole clustering
#
# In the next cells, we set up the BBH clustering bins. We assume that the number density $n(z)$ is proportional to the star formation rate density given by the Madau-Dickinson parametrization,
#
# $$
# \frac{dn}{dz} = \frac{\mathcal{R}(z)}{1 + z}\frac{d V_c}{dz}.
# $$
#
# The number density is weighted by the probability that a BBH at true luminosity distance
# is observed inside each distance bin. The binning details are shown in Table 3 of the paper.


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


def equal_event_bin_edges(
    z: np.ndarray,
    pdf: np.ndarray,
    z_min: float,
    z_max: float,
    n_bins: int,
) -> np.ndarray:
    """Infer bin edges that split a tabulated redshift PDF into equal probability."""
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    if z_min >= z_max:
        raise ValueError("z_min must be smaller than z_max.")

    z_block = np.unique(
        np.concatenate([[z_min], z[(z > z_min) & (z < z_max)], [z_max]])
    )
    pdf_block = np.interp(z_block, z, pdf)
    area = 0.5 * (pdf_block[1:] + pdf_block[:-1]) * np.diff(z_block)
    cdf = np.concatenate([[0.0], np.cumsum(area)])
    if cdf[-1] <= 0:
        raise ValueError("Cannot infer equal-event bins from a zero-integral PDF.")
    cdf /= cdf[-1]
    return np.interp(np.linspace(0.0, 1.0, n_bins + 1), cdf, z_block)


def bbh_equal_event_edges_by_bin(
    data_setup: np.ndarray,
    z: np.ndarray,
    pdf: np.ndarray,
    setup: int,
) -> dict[int, tuple[float, float]]:
    """Build equal-event redshift edges for the BBH bins in a detector setup."""
    blocks_by_setup = {
        1: [(1, 3, 0.0, 0.5)],
        2: [(1, 3, 0.0, 0.5), (4, 12, 0.4, 1.3)],
        3: [(1, 3, 0.0, 0.5), (4, 12, 0.4, 1.3), (13, 19, 1.3, 3.0)],
    }
    edges_by_bin: dict[int, tuple[float, float]] = {}
    for first_bin, last_bin, z_min, z_max in blocks_by_setup[setup]:
        expected_bins = np.arange(first_bin, last_bin + 1)
        present_bins = data_setup[
            (data_setup[:, 1] >= first_bin) & (data_setup[:, 1] <= last_bin), 1
        ].astype(int)
        if not np.array_equal(present_bins, expected_bins):
            raise ValueError(
                f"BBH setup {setup} is missing bins in block {first_bin}-{last_bin}."
            )

        edges = equal_event_bin_edges(
            z,
            pdf,
            z_min=z_min,
            z_max=z_max,
            n_bins=len(expected_bins),
        )
        edges_by_bin.update(
            {
                int(bin_number): (float(edges[i]), float(edges[i + 1]))
                for i, bin_number in enumerate(expected_bins)
            }
        )
    return edges_by_bin


@dataclass
class BBHBin:
    bin: int
    zc: float
    z_min: float
    z_max: float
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

    def distance_bin_probability(
        self, z: np.ndarray, cosmology: BaseCosmology, sigma: float
    ) -> np.ndarray:
        """Probability that true redshift z is assigned to this BBH distance bin."""
        dl = cosmology.luminosity_distance(z)
        dl_min = cosmology.luminosity_distance(np.array([self.z_min])).item()
        dl_max = cosmology.luminosity_distance(np.array([self.z_max])).item()
        sigma_dl = self.dlc(cosmology) * sigma
        sqrt2_sigma = np.sqrt(2.0) * sigma_dl
        probability = 0.5 * (
            erf((dl_max - dl) / sqrt2_sigma) - erf((dl_min - dl) / sqrt2_sigma)
        )
        return np.clip(probability, 0.0, 1.0)

    def apply_distance_bin_selection(
        self, z: np.ndarray, nz: np.ndarray, cosmology: BaseCosmology, sigma: float
    ) -> np.ndarray:
        """Apply this bin's integrated Gaussian luminosity-distance selection."""
        return nz * self.distance_bin_probability(z, cosmology, sigma)

    def dn_dz_unnorm_distance_selected(
        self, z: np.ndarray, cosmology: BaseCosmology, sigma: float
    ) -> np.ndarray:
        """Unnormalized dn/dz for per-bin NumberCountsSurvey (same construction as to_kernel)."""
        nz = normalized_bbh_number_density(z, cosmology) * self.number_density_sr
        return self.apply_distance_bin_selection(z, nz, cosmology, sigma)

    def to_kernel(
        self,
        z: np.ndarray,
        cosmology: BaseCosmology,
        sigma: float,
        bias: Parameter | None = None,
    ):
        nz = normalized_bbh_number_density(z, cosmology) * self.number_density_sr
        windowed_nz = self.apply_distance_bin_selection(z, nz, cosmology, sigma)
        bias_param = bias or Parameter(
            name=f"b_bbh_z{self.zc:.2f}",
            value=self.bias,
            parameter_type="bias",
            latex_label=f"b_{{\\mathrm{{BBH}}}}^{{{self.bin}}}",
        )
        return DensityKernel(z, windowed_nz, bias_param)


# Column Format: [Setup, Bin, n_density, l_min, l_max, z_peak, b_GW, sigma_dl]
# Note: n_density values are in units of arcmin^-2
data_setup_1 = np.array(
    [
        [1, 1, 1.14e-05, 2, 30, 0.27, 1.31, 0.13],
        [1, 2, 1.14e-05, 2, 30, 0.36, 1.44, 0.13],
        [1, 3, 1.14e-05, 2, 30, 0.43, 1.48, 0.13],
    ]
)
data_setup_2 = np.array(
    [
        [2, 1, 1.14e-04, 2, 60, 0.27, 1.31, 0.13],
        [2, 2, 1.14e-04, 2, 60, 0.36, 1.44, 0.13],
        [2, 3, 1.14e-04, 2, 60, 0.43, 1.48, 0.13],
        [2, 4, 1.60e-04, 2, 60, 0.48, 1.57, 0.13],
        [2, 5, 1.60e-04, 2, 60, 0.59, 1.60, 0.13],
        [2, 6, 1.60e-04, 2, 60, 0.70, 1.64, 0.13],
        [2, 7, 1.60e-04, 2, 60, 0.79, 1.69, 0.13],
        [2, 8, 1.60e-04, 2, 60, 0.86, 1.73, 0.13],
        [2, 9, 1.60e-04, 2, 60, 0.93, 1.77, 0.13],
        [2, 10, 1.60e-04, 2, 60, 0.98, 1.80, 0.13],
        [2, 11, 1.60e-04, 2, 60, 1.04, 1.83, 0.13],
        [2, 12, 1.60e-04, 2, 60, 1.25, 1.94, 0.13],
    ]
)
data_setup_3 = np.array(
    [
        [3, 1, 1.14e-03, 2, 90, 0.27, 1.31, 0.05],
        [3, 2, 1.14e-03, 2, 90, 0.36, 1.44, 0.05],
        [3, 3, 1.14e-03, 2, 90, 0.43, 1.48, 0.05],
        [3, 4, 1.60e-03, 2, 90, 0.48, 1.57, 0.05],
        [3, 5, 1.60e-03, 2, 90, 0.59, 1.60, 0.05],
        [3, 6, 1.60e-03, 2, 90, 0.70, 1.64, 0.05],
        [3, 7, 1.60e-03, 2, 90, 0.79, 1.69, 0.05],
        [3, 8, 1.60e-03, 2, 90, 0.86, 1.73, 0.05],
        [3, 9, 1.60e-03, 2, 90, 0.93, 1.77, 0.05],
        [3, 10, 1.60e-03, 2, 90, 0.98, 1.80, 0.05],
        [3, 11, 1.60e-03, 2, 90, 1.04, 1.83, 0.05],
        [3, 12, 1.60e-03, 2, 90, 1.25, 1.94, 0.05],
        [3, 13, 4.20e-03, 2, 57, 1.43, 2.03, 0.05],
        [3, 14, 4.20e-03, 2, 57, 1.60, 2.11, 0.05],
        [3, 15, 4.20e-03, 2, 57, 1.75, 2.19, 0.05],
        [3, 16, 4.20e-03, 2, 57, 1.91, 2.26, 0.05],
        [3, 17, 4.20e-03, 2, 57, 2.06, 2.33, 0.05],
        [3, 18, 4.20e-03, 2, 57, 2.22, 2.50, 0.05],
        [3, 19, 4.20e-03, 2, 57, 2.40, 2.58, 0.05],
    ]
)
data_setup = (
    data_setup_1
    if settings.bbh.data_setup == 1
    else data_setup_2
    if settings.bbh.data_setup == 2
    else data_setup_3
)
logger.info(
    "Using BBH bin data for setup %d with %d bins",
    settings.bbh.data_setup,
    len(data_setup),
)
bbh_pdf_for_edges = normalized_bbh_number_density(z_bbh, cosmology)
bbh_edges_by_bin = bbh_equal_event_edges_by_bin(
    data_setup,
    z_bbh,
    bbh_pdf_for_edges,
    settings.bbh.data_setup,
)
bbh_bins_setup = [
    BBHBin(
        bin=int(row[1]),
        zc=row[5],
        z_min=bbh_edges_by_bin[int(row[1])][0],
        z_max=bbh_edges_by_bin[int(row[1])][1],
        bias=row[6],
        number_density=row[2],
        ell_min=row[3],
        ell_max=row[4],
    )
    for row in data_setup
]

bbh_bias_params = [
    Parameter(
        name=f"b_bbh_{i + 1}",
        value=bin.bias,
        parameter_type="bias",
        latex_label=f"b_{{\\mathrm{{BBH}}}}^{{{i + 1}}}",
        is_active=True,
        finite_differencing_step=settings.fisher.delta_b_bbh,
        finite_differencing_is_relative=settings.fisher.delta_b_bbh_relative,
    )
    for i, bin in enumerate(bbh_bins_setup)
]

logger.info(
    "Building BBH kernels for %d bins (setup %d)",
    len(bbh_bins_setup),
    settings.bbh.data_setup,
)
bbh_n_events_from_survey = sum(bin.number_of_sources for bin in bbh_bins_setup)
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

bbh_distance_uncertainty_from_setup = data_setup[
    0, 7
]  # Assuming all bins in the setup have the same sigma_dl
bbh_distance_uncertainty = (
    settings.bbh.distance_uncertainty
    if settings.bbh.distance_uncertainty is not None
    else bbh_distance_uncertainty_from_setup
)
logger.info("Using BBH distance uncertainty (sigma_dl): %.3f", bbh_distance_uncertainty)
bbh_kernels_setup = [
    bin.to_kernel(
        z_bbh,
        cosmology,
        sigma=bbh_distance_uncertainty,
        bias=bias_param,
    )
    for bin, bias_param in zip(bbh_bins_setup, bbh_bias_params, strict=True)
]
bbh_png_kernels_setup = [
    DensityPNGKernel.from_density_kernel(
        kernel,
        f_NL=f_nl_param,
        p=settings.cosmology.universality_relation_p,
    )
    for kernel in bbh_kernels_setup
]


# %% [markdown]
# ### Plotting the normalized merger rate density


# %%
def plot_normalized_bbh_number_density(z: np.ndarray, cosmology: BaseCosmology):
    nz_sfr = normalized_bbh_number_density(z, cosmology)
    fig, ax = plt.subplots()
    ax.plot(z, nz_sfr)
    ax.set(xlabel=r"$z$", ylabel=r"$R_*(z)$")
    fig.tight_layout()


plot_normalized_bbh_number_density(z_bbh, cosmology)

# %% [markdown]
# ### Plotting the BBH window functions


# %%
def plot_bbh_window_functions(kernels: Sequence[DensityKernel]) -> None:
    fig, ax = plt.subplots()
    for kernel in kernels:
        ax.plot(kernel.z, kernel.nz)

    ax.set(xlabel=r"$z$", ylabel=r"$W(z)$")
    ax.grid()
    fig.tight_layout()


plot_bbh_window_functions(bbh_kernels_setup)

# %% [markdown]
# ### BBH observables

# %%
nz_bbh = normalized_bbh_number_density(z_bbh, cosmology) * effective_bbh_n_events
bbh_survey = NumberCountsSurvey("BBH", z_bbh, nz_bbh, 4 * np.pi)
if settings.survey.include_relativistic_counts:
    s_gw = gw_magnification_bias_s(settings.bbh.network_includes_ce)
    obs_bbh = []
    for kernel, kernel_png, bin in zip(
        bbh_kernels_setup, bbh_png_kernels_setup, bbh_bins_setup, strict=True
    ):
        dn_dz = bin.dn_dz_unnorm_distance_selected(
            z_bbh, cosmology, bbh_distance_uncertainty
        )
        survey_bbh = NumberCountsSurvey("BBH", z_bbh, dn_dz, 4 * np.pi)
        s_bbh = Parameter(
            name=f"s_bbh_{bin.bin}",
            value=float(s_gw(np.array([bin.zc]))[0]),
            parameter_type="bias",
            latex_label=rf"s^{{\mathrm{{GW}}}}_{{{bin.bin}}}",
            is_active=False,
        )
        kernels_bbh = cast(
            list[Kernel],
            [
                kernel,
                kernel_png,
                RSDKernel.from_survey(survey_bbh),
                GalaxyLensingKernel.from_survey(survey_bbh, s=s_bbh),
            ],
        )
        obs_bbh.append(
            BinaryBlackHoleClustering(
                survey_bbh,
                kernels_bbh,
                sky_area_uncertainty=(
                    settings.bbh.sky_area_uncertainty_deg2
                    if settings.bbh.apply_damping
                    else None
                ),
                ell_min=bin.ell_min + 1,
                ell_max=bin.ell_max - 1,
            )
        )
else:
    obs_bbh = [
        BinaryBlackHoleClustering(
            bbh_survey,
            [kernel, kernel_png],
            sky_area_uncertainty=(
                settings.bbh.sky_area_uncertainty_deg2
                if settings.bbh.apply_damping
                else None
            ),
            ell_min=bin.ell_min + 1,
            ell_max=bin.ell_max - 1,
        )
        for kernel, kernel_png, bin in zip(
            bbh_kernels_setup, bbh_png_kernels_setup, bbh_bins_setup, strict=True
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
# ## Calculating the Fisher matrix
#
# We compute Fisher matrices for:
# - 3x2pt only $gg, g\gamma$ and $\gamma \gamma$
# - 3x2pt + BBH, $gg, g\gamma, \gamma \gamma, bg, b\gamma$ and $bb$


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
observables_3x2pt = obs_wl_source + obs_g_lens
observables_full = obs_wl_source + obs_g_lens + obs_bbh
if settings.survey.include_cmb_lensing and obs_k is not None:
    observables_full.append(obs_k)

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
        if settings.fisher.use_log_1e9_a_s and param_name == "logA_s":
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
    integrator=angular_cl_source_integrator(),
)
integrator_full = AngularClIntegrator(
    observables=observables_full,
    cosmology=cosmology,
    ells=ells,
    k=k_arr,
    integrator=angular_cl_source_integrator(),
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

# %% [markdown]
# ### C_ell Gaussian covariance

# %%
logger.info("Computing full C_ell matrix without shot noise")
cl_matrix_full_no_noise = integrator_full.angular_cl_matrix(include_noise=False)
f_sky_per_observable = np.array([obs.f_sky for obs in observables_full])
covariance = cl_matrix_covariance(
    cl_matrix_full, ells, f_sky_per_observable=f_sky_per_observable
)
covariance_no_noise = cl_matrix_covariance(
    cl_matrix_full_no_noise, ells, f_sky_per_observable=f_sky_per_observable
)
logger.info(
    "C_ell covariance tensors: with_noise=%s, without_noise=%s",
    covariance.shape,
    covariance_no_noise.shape,
)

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


# %% [markdown]
# ### Visualing the Fisher matrices
#
# In the cell below, we print the values of the diagonal of the Fisher matrix as well as a heatmap (with the diagonals normalized to 1).


# %%
def plot_fisher_matrix(
    matrix: npt.NDArray, parameters: Sequence[Parameter]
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
    ax.set_title("Normalized Fisher Matrix")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.tight_layout()

    return pd.DataFrame(
        data,
        columns=["Parameter", "Fisher Diagonal"],
    )


_df = plot_fisher_matrix(fisher_3x2pt.matrix, fisher_3x2pt.parameters)
_df.style.format({"Fisher Diagonal": "{:.3e}"})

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

logger.info("Computing full Fisher matrix (%d parameters)", len(active_params_full))
fisher_full = FisherResult.from_derivatives(
    cl_derivatives=cl_derivatives_full,
    cl_matrix=cl_matrix_full,
    parameters=active_params_full,
    ells=ells,
    observables=observables_full,
)

# %%
log_matrix_condition_number("full Fisher matrix", fisher_full.matrix)
_df = plot_fisher_matrix(fisher_full.matrix, fisher_full.parameters)
_df.style.format({"Fisher Diagonal": "{:.3e}"})


# %% [markdown]
# ## Covariance matrices


# %%
def plot_covariances(
    covariance: npt.NDArray,
    covariance_no_noise: npt.NDArray,
    ells: npt.NDArray,
    galaxy_bin: int,
    bbh_bin: int,
) -> None:
    if covariance.shape[0] != ells.shape[0]:
        raise ValueError(
            "covariance first axis must match ells length: "
            f"{covariance.shape[0]} vs {ells.shape[0]}"
        )
    if covariance_no_noise.shape != covariance.shape:
        raise ValueError(
            "covariance and covariance_no_noise must have the same shape: "
            f"{covariance.shape} vs {covariance_no_noise.shape}"
        )
    if not (0 <= galaxy_bin < len(obs_g_lens)):
        raise ValueError(
            f"galaxy_bin must be in [0, {len(obs_g_lens)}), got {galaxy_bin}"
        )
    if not (0 <= bbh_bin < len(obs_bbh)):
        raise ValueError(f"bbh_bin must be in [0, {len(obs_bbh)}), got {bbh_bin}")

    i_gal = len(obs_wl_source) + galaxy_bin
    i_bbh = len(obs_wl_source) + len(obs_g_lens) + bbh_bin

    fig, (ax_gal, ax_bbh) = plt.subplots(1, 2, figsize=(12, 5))
    panels = [
        (ax_gal, i_gal, galaxy_bin, r"gg", r"$\mathrm{Cov}[C_\ell^{gg}, C_\ell^{gg}]$"),
        (ax_bbh, i_bbh, bbh_bin, r"bb", r"$\mathrm{Cov}[C_\ell^{bb}, C_\ell^{bb}]$"),
    ]
    for ax, i_obs, bin_idx, tracer, ylabel in panels:
        cov_with_noise = covariance[:, i_obs, i_obs, i_obs, i_obs]
        cov_without_noise = covariance_no_noise[:, i_obs, i_obs, i_obs, i_obs]
        cov_shot_noise = cov_with_noise - cov_without_noise
        ax.loglog(ells, cov_with_noise, label="with shot noise")
        ax.loglog(ells, cov_without_noise, label="without shot noise")
        ax.loglog(ells, cov_shot_noise, label="shot noise contribution")
        ax.set_title(f"{tracer} bin {bin_idx}")
        ax.set_xlabel(r"$\ell$")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()


# %%
plot_covariances(covariance, covariance_no_noise, ells, galaxy_bin=2, bbh_bin=0)


# %%
def plot_covariance_matrix(
    matrix: npt.NDArray, parameters: Sequence[Parameter]
) -> None:
    labels = [param.latex_label for param in parameters]
    diagonals = np.diag(matrix)
    for param, diag in zip(parameters, diagonals):
        print(f"sigma({param.name},{param.name}): {np.sqrt(diag):.3e}")
    normalized = matrix / np.sqrt(np.outer(diagonals, diagonals))

    nparams = len(parameters)
    fig, ax = plt.subplots(figsize=(nparams * 0.8, nparams * 0.8))
    im = ax.imshow(normalized, cmap="seismic", origin="lower")
    fig.colorbar(im, ax=ax)
    ax.set_title("Correlation Matrix")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    fig.tight_layout()


# %%
def plot_corner(
    fisher_results: Sequence[FisherResult],
    labels: Sequence[str],
    output_file: str | Path | None = None,
    num_samples: int = 32_768,
) -> None:
    from getdist import plots
    from getdist.mcsamples import MCSamples

    if len(fisher_results) != len(labels):
        raise ValueError("Number of Fisher results and labels must match.")

    samples_to_plot = []
    rng = np.random.default_rng()
    for result, label in zip(fisher_results, labels):
        cov = result.covariance()
        mean = np.asarray([param.value for param in result.parameters])
        samples_array = rng.multivariate_normal(mean, cov, size=(num_samples,))
        samples = MCSamples(
            samples=samples_array,
            names=[param.name for param in result.parameters],
            labels=[param.latex_label for param in result.parameters],
            label=label,
        )
        # samples = GaussianND(
        #     mean=mean,
        #     cov=result.matrix,
        #     is_inv_cov=True,
        #     names=[param.name for param in result.parameters],
        #     labels=[param.latex_label for param in result.parameters],
        #     label=label,
        # )
        samples_to_plot.append(samples)
    g = plots.get_subplot_plotter()
    g.triangle_plot(
        samples_to_plot,
        filled=True,
        legend_labels=labels,
        legend_loc="upper right",
        title_limit=1,
    )

    if output_file is not None:
        output_file_as_str = str(output_file)
        g.export(fname=output_file_as_str, dpi=300)

    # if plot_title is not None:
    #     g.fig.suptitle(plot_title)
    # g.fig.tight_layout()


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


# %% [markdown]
# ### Case 1: 3x2pt observables only
#
# #### Parameter uncertainties
#
# In the table below, we show the parameter uncertainties while (i) fixing all other parameters to their fiducial values, (ii) marginalizing over them.

# %%
fisher_3x2pt_sigma_table = uncertainties_table(fisher_3x2pt)
fisher_3x2pt_sigma_table.style.format(precision=3)

# %% [markdown]
# #### Corner plot
#
# In the cell below, we present a corner plot of the inferred cosmological parameters after marginalizing over the bias parameters. Unlike the previous table, marginalization here is done by computing the Schur complement of the Fisher matrix for the cosmological parameters. We later invert it to get the covariance matrix.

# %%
fisher_3x2pt_fixed_bias = fisher_3x2pt.fix_bias_parameters()
fisher_3x2pt_marginalized_bias = fisher_3x2pt.marginalize_bias_parameters()

# %%
_results = [fisher_3x2pt_fixed_bias, fisher_3x2pt_marginalized_bias]
_labels = ["3x2pt (fixed bias)", "3x2pt (marginalized bias)"]
plot_corner(
    _results,
    _labels,
    output_file=settings.paths.output_dir / "corner_3x2pt_bias_fixed_v_marg.png",
    num_samples=32768,
)

# %% [markdown]
# ### Case 2: 3x2pt observables + BBH clustering
#
# #### Parameter uncertainties
#
# In the table below, we show the parameter uncertainties while (i) fixing all other parameters to their fiducial values, (ii) marginalizing over them.

# %%
fisher_full_sigma_table = uncertainties_table(fisher_full)
fisher_full_sigma_table.style.format(precision=3)

# %% [markdown]
# #### Corner plot

# %%
fisher_full_marginalized_bias = fisher_full.marginalize_bias_parameters()
fisher_full_fixed_bias = fisher_full.fix_bias_parameters()

# %%
_results_full = [fisher_full_fixed_bias, fisher_full_marginalized_bias]
_labels_full = ["3x2pt + BBH (fixed bias)", "3x2pt + BBH (marginalized bias)"]
plot_corner(
    _results_full,
    labels=_labels_full,
    output_file=settings.paths.output_dir / "corner_3x2ptBBH_bias_fixed_v_marg.png",
    num_samples=32768,
)

# %%
# nsomegab = [
#     i for i, param in enumerate(active_params_3x2pt) if param.name in ("Omega_b", "n_s")
# ]
# nsomegab

# %%
# fisher_nsomegab = fisher_3x2pt._fix_indices(nsomegab)
# fisher_nsomegab_no_bias = fisher_nsomegab.marginalize_bias_parameters()
# plot_corner(
#     [fisher_nsomegab_no_bias],
#     labels=["3x2pt (fixed Omega_b and n_s, no bias)"],
#     output_file=settings.paths.output_dir
#     / "corner_3x2pt_fixed_Omega_b_n_s_no_bias.png",
#     num_samples=32768,
# )

# %% [markdown]
# #### Comparing the parameter constraints directly
#
# In the plot below, we compare the parameter constraints between the 3x2pt and the 3x2pt + BBH analyses, marginalizing over the bias parameters.

# %%
_results_full = [fisher_3x2pt_marginalized_bias, fisher_full_marginalized_bias]
_labels_full = ["3x2pt", "3x2pt + BBH"]
plot_corner(
    _results_full,
    labels=_labels_full,
    output_file=settings.paths.output_dir / "corner_3x2pt_v_bbh.png",
    num_samples=32768,
)

# %% [markdown]
# ## Saving datasets and run results

# %%
np.savez(
    settings.paths.output_dir / "results.npz",
    ells=ells,
    fisher_matrix_3x2pt=fisher_3x2pt.matrix,
    fisher_matrix_full=fisher_full.matrix,
    parameter_names=np.array([parameter.name for parameter in fisher_full.parameters]),
    parameter_values=np.array(
        [parameter.value for parameter in fisher_full.parameters]
    ),
    errors_fixed_3x2pt=fisher_3x2pt_sigma_table["Fixed uncertainty"].to_numpy(),
    errors_marginalized_3x2pt=fisher_3x2pt_sigma_table[
        "Marginalized uncertainty"
    ].to_numpy(),
    errors_fixed_full=fisher_full_sigma_table["Fixed uncertainty"].to_numpy(),
    errors_marginalized_full=fisher_full_sigma_table[
        "Marginalized uncertainty"
    ].to_numpy(),
)

fisher_3x2pt_sigma_table.to_csv(
    settings.paths.output_dir / "fisher_3x2pt_sigma_table.csv", index=False
)
fisher_full_sigma_table.to_csv(
    settings.paths.output_dir / "fisher_full_sigma_table.csv", index=False
)

settings_dump_path = settings.paths.output_dir / "settings.json"
settings_dump_path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")

logger.info("Settings saved to %s", settings_dump_path)
logger.info("Results saved to %s", settings.paths.output_dir)
logger.info("Done.")

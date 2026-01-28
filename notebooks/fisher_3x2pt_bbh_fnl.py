# %% [markdown]
# # 3x2pt + BBH Fisher Forecasting for f_NL
#
# This notebook computes Fisher matrix forecasts combining:
# - **3x2pt analysis**: Galaxy clustering (g×g), weak lensing (wl×wl), and galaxy-galaxy lensing (g×wl)
# - **BBH clustering**: Binary black hole auto-correlation (b×b) and cross-correlation with CMB lensing (b×k)
#
# We forecast constraints on primordial non-Gaussianity (f_NL) and cosmological parameters.

# %%
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from corrtracers.bias import get_bias
from corrtracers.correlations import compute_angular_cl
from corrtracers.cosmology import CAMBCosmology
from corrtracers.derivatives import (
    ObservablePairIndex,
    compute_cl_matrix,
    compute_dcl_dtheta,
)
from corrtracers.fisher import compute_fisher_analysis
from corrtracers.kernel import (
    CMBLensingKernel,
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
from corrtracers.params import CosmologyParams, Parameter, ParameterList
from corrtracers.surveys import CMBLensingSurvey, GWSurvey, NumberCountsSurvey
from corrtracers.utils import (
    configure_logging,
    multipole_damping_factor_from_sky_area_uncertainty,
)

configure_logging()
logger = logging.getLogger(__name__)

# %% [markdown]
# ## Configuration
#
# All parameters are defined here for easy modification.

# %%
# --- Paths ---
INPUT_DIR = Path("../inputs")
OUTPUT_DIR = Path("../outputs_3x2pt_bbh_fnl")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --- Cosmology ---
COSMOLOGY = {
    "h": 0.7,
    "n_s": 0.96,
    "A_s": 2.145e-9,
    "Omega_c_h2": 0.11662,
    "Omega_b_h2": 0.02352,
    "Omega_k": 0.0,
    "m_nu": 0.0,
    "N_eff": 3.046,
}

UNIVERSALITY_RELATION_P = 1.0

# --- Integration Parameters ---
LMIN = 2
LMAX = 500
KMIN = 1e-4
KMAX = 100.0
NPOINTS = 1024
ZMIN = 1e-3
ZMAX_SURVEYS = 1.0
ZMAX_BBH = 3.0

# --- 3x2pt Survey ---
SURVEY_3X2PT = "LSST"
CMB_SURVEY = "PLANCK"

# --- Weak Lensing ---
WL_SHAPE_NOISE = 0.3

# --- Bias settings ---
GALAXY_BIAS_TYPE = "constant"
GALAXY_BIAS_CONST = 1.5
GALAXY_BIAS_EXPONENT = 1.0

BBH_BIAS_TYPE = "constant"
BBH_BIAS_CONST = 2.0
BBH_BIAS_EXPONENT = 1.0

# --- BBH ---
BBH_N_EVENTS = 5e5
BBH_SKY_AREA_UNCERTAINTY_DEG2 = 200
APPLY_BBH_DAMPING = True

# --- Fisher parameters ---
F_NL_FIDUCIAL = 0.0
DELTA_F_NL = 1e-3
DELTA_F_NL_RELATIVE = False

DELTA_h = 1e-3
DELTA_h_RELATIVE = True

DELTA_B_G = 1e-3
DELTA_B_G_RELATIVE = True

DELTA_B_BBH = 1e-3
DELTA_B_BBH_RELATIVE = True

# %% [markdown]
# ## Cosmology Setup

# %%
cosmology_params = CosmologyParams.from_dict(COSMOLOGY)
cosmology_params.h.is_active = True

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=ZMIN,
    zmax=ZMAX_BBH,
    kmax=KMAX,
    lmax=LMAX,
    npoints=NPOINTS,
)

ells = np.arange(LMIN, LMAX + 1)
k_arr = np.geomspace(KMIN, KMAX, NPOINTS)

z_survey = np.linspace(ZMIN, ZMAX_SURVEYS, NPOINTS)
z_bbh = np.linspace(ZMIN, ZMAX_BBH, NPOINTS)

# %% [markdown]
# ## Observable Setup
#
# Create observables for galaxy clustering, weak lensing, BBH clustering, and CMB lensing.

# %%
survey = NumberCountsSurvey.from_file(SURVEY_3X2PT, cosmology, input_dir=INPUT_DIR)

cmb_survey = CMBLensingSurvey.from_noise_file(CMB_SURVEY, input_dir=INPUT_DIR)

bbh_survey = GWSurvey.from_gwtc_file(
    cosmology, n_events=BBH_N_EVENTS, input_dir=INPUT_DIR
)

# Bias arrays
bias_g = get_bias(
    z_survey,
    bias_type=GALAXY_BIAS_TYPE,
    const=GALAXY_BIAS_CONST,
    exponent=GALAXY_BIAS_EXPONENT,
)

bias_b = get_bias(
    z_bbh,
    bias_type=BBH_BIAS_TYPE,
    const=BBH_BIAS_CONST,
    exponent=BBH_BIAS_EXPONENT,
)

# Kernels for galaxy clustering (density + PNG)
density_kernel_g = DensityKernel.from_survey(cosmology, survey, bias=bias_g, z=z_survey)
png_kernel_g = DensityPNGKernel.from_survey(
    cosmology,
    survey,
    bias=bias_g,
    z=z_survey,
    f_NL=F_NL_FIDUCIAL,
    p=UNIVERSALITY_RELATION_P,
)

# Weak lensing kernel
wl_kernel = WeakLensingKernel.from_survey(cosmology, survey)

# Kernels for BBH clustering (density + PNG)
density_kernel_b = DensityKernel.from_survey(
    cosmology, bbh_survey, bias=bias_b, z=z_bbh
)
png_kernel_b = DensityPNGKernel.from_survey(
    cosmology,
    bbh_survey,
    bias=bias_b,
    z=z_bbh,
    f_NL=F_NL_FIDUCIAL,
    p=UNIVERSALITY_RELATION_P,
)

# Observables
obs_g = GalaxyClustering(cosmology, survey, kernels=[density_kernel_g, png_kernel_g])
obs_wl = WeakLensing(cosmology, survey, kernels=[wl_kernel], shape_noise=WL_SHAPE_NOISE)
obs_b = BinaryBlackHoleClustering(
    cosmology, bbh_survey, kernels=[density_kernel_b, png_kernel_b]
)
obs_k = CMBLensing(cosmology, cmb_survey)

# %% [markdown]
# ## BBH Damping Factor
#
# Apply a Gaussian beam damping to BBH spectra to account for sky localization uncertainty.

# %%
ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
    BBH_SKY_AREA_UNCERTAINTY_DEG2, degrees=True
)
bbh_damping = np.exp(-ells * (ells + 1) / ell_dampen**2)
logger.info("BBH damping: ell_dampen = %.2f", ell_dampen)

# %% [markdown]
# ## Compute Angular Power Spectra
#
# 3x2pt: gg, wlwl, gwl. BBH: bb, bk. Also compute kk for completeness.

# %%
cl_gg = compute_angular_cl(obs_g, obs_g, ells, k_arr)
cl_wlwl = compute_angular_cl(obs_wl, obs_wl, ells, k_arr)
cl_gwl = compute_angular_cl(obs_g, obs_wl, ells, k_arr)

cl_bb = compute_angular_cl(obs_b, obs_b, ells, k_arr)
cl_bk = compute_angular_cl(obs_b, obs_k, ells, k_arr)
cl_kk = compute_angular_cl(obs_k, obs_k, ells, k_arr)

if APPLY_BBH_DAMPING:
    cl_bb = cl_bb * bbh_damping**2
    cl_bk = cl_bk * bbh_damping

# %% [markdown]
# ## Fisher Matrix Computation
#
# Compute Fisher matrices for:
# - 3x2pt only (g, wl)
# - 3x2pt + BBH + CMB lensing (g, wl, b, k)

# %%
observables_3x2pt = [obs_g, obs_wl]
observables_full = [obs_g, obs_wl, obs_b, obs_k]

pair_index_3x2pt = ObservablePairIndex(observables=observables_3x2pt)
pair_index_full = ObservablePairIndex(observables=observables_full)


def min_f_sky(observables):
    return min(obs.survey.sky_area / (4 * np.pi) for obs in observables)


f_sky_3x2pt = min_f_sky(observables_3x2pt)
f_sky_full = min_f_sky(observables_full)

# %%
# Fisher parameters
b_g_param = Parameter(
    name="b_g",
    value=GALAXY_BIAS_CONST,
    latex_label=r"$b_g$",
    is_active=True,
)

b_bbh_param = Parameter(
    name="b_bbh",
    value=BBH_BIAS_CONST,
    latex_label=r"$b_{\mathrm{BBH}}$",
    is_active=True,
)

f_nl_param = Parameter(
    name="f_NL",
    value=F_NL_FIDUCIAL,
    latex_label=r"$f_{\mathrm{NL}}$",
    is_active=True,
)

parameters_3x2pt = ParameterList(
    cosmology_params=cosmology_params,
    tracer_params=[b_g_param, f_nl_param],
)

parameters_full = ParameterList(
    cosmology_params=cosmology_params,
    tracer_params=[b_g_param, b_bbh_param, f_nl_param],
)


# %%
# Update observables when parameters change


def _reset_kernel_cache(kernel):
    kernel._kernel = None


def observable_updater(param_name: str, new_value: float) -> None:
    global cosmology, cosmology_params

    if param_name == "f_NL":
        png_kernel_g.f_NL = new_value
        png_kernel_b.f_NL = new_value
        obs_g.clear_cache()
        obs_b.clear_cache()
        return

    if param_name == "b_g":
        new_bias = get_bias(
            z_survey,
            bias_type=GALAXY_BIAS_TYPE,
            const=new_value,
            exponent=GALAXY_BIAS_EXPONENT,
        )
        density_kernel_g.bias = np.asarray(new_bias)
        png_kernel_g.bias = np.asarray(new_bias)
        _reset_kernel_cache(density_kernel_g)
        _reset_kernel_cache(png_kernel_g)
        obs_g.clear_cache()
        return

    if param_name == "b_bbh":
        new_bias = get_bias(
            z_bbh,
            bias_type=BBH_BIAS_TYPE,
            const=new_value,
            exponent=BBH_BIAS_EXPONENT,
        )
        density_kernel_b.bias = np.asarray(new_bias)
        png_kernel_b.bias = np.asarray(new_bias)
        _reset_kernel_cache(density_kernel_b)
        _reset_kernel_cache(png_kernel_b)
        obs_b.clear_cache()
        return

    if param_name == "h":
        cosmo_dict = dict(COSMOLOGY)
        cosmo_dict["h"] = float(new_value)

        cosmology_params = CosmologyParams.from_dict(cosmo_dict)
        cosmology_params.h.is_active = True

        cosmology = CAMBCosmology.from_params(
            cosmology_params,
            zmin=ZMIN,
            zmax=ZMAX_BBH,
            kmax=KMAX,
            lmax=LMAX,
            npoints=NPOINTS,
        )

        # Update cosmology for all observables and kernels
        obs_g.cosmology = cosmology
        obs_wl.cosmology = cosmology
        obs_b.cosmology = cosmology

        density_kernel_g.cosmology = cosmology
        png_kernel_g.cosmology = cosmology
        wl_kernel.cosmology = cosmology

        density_kernel_b.cosmology = cosmology
        png_kernel_b.cosmology = cosmology

        _reset_kernel_cache(density_kernel_g)
        _reset_kernel_cache(png_kernel_g)
        _reset_kernel_cache(wl_kernel)
        _reset_kernel_cache(density_kernel_b)
        _reset_kernel_cache(png_kernel_b)

        # CMB lensing kernel needs a new CAMB cosmology internally
        obs_k.kernels.clear()
        obs_k.kernels.append(CMBLensingKernel(cosmology))
        obs_k.cosmology = obs_k.kernels[0].cosmology

        obs_g.clear_cache()
        obs_wl.clear_cache()
        obs_b.clear_cache()
        obs_k.clear_cache()
        return

    raise ValueError(f"Unknown parameter name: {param_name}")


# %%
# Pre-compute kernels for all observables
for obs in observables_full:
    obs.compute_kernel(ells, k_arr)

# %%
# Compute fiducial C_ell matrices (with noise)
cl_matrix_3x2pt = compute_cl_matrix(pair_index_3x2pt, ells, k_arr, include_noise=True)

cl_matrix_full_signal = compute_cl_matrix(
    pair_index_full, ells, k_arr, include_noise=False
)

if APPLY_BBH_DAMPING:
    bbh_index = 2  # [obs_g, obs_wl, obs_b, obs_k]
    cl_matrix_full_signal[:, bbh_index, bbh_index] *= bbh_damping**2
    for idx in range(cl_matrix_full_signal.shape[1]):
        if idx == bbh_index:
            continue
        cl_matrix_full_signal[:, bbh_index, idx] *= bbh_damping
        cl_matrix_full_signal[:, idx, bbh_index] *= bbh_damping

# Add noise to diagonal
cl_matrix_full = cl_matrix_full_signal.copy()
for idx, obs in enumerate(observables_full):
    cl_matrix_full[:, idx, idx] += obs.noise_spectrum(ells)

# %%
# Compute derivatives for Fisher parameters (3x2pt)
logger.info("Computing Fisher derivatives (3x2pt)")

dcl_dfnl_3x2pt = compute_dcl_dtheta(
    parameter=f_nl_param,
    pair_index=pair_index_3x2pt,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_F_NL,
    relative=DELTA_F_NL_RELATIVE,
    include_noise=True,
)

dcl_dh_3x2pt = compute_dcl_dtheta(
    parameter=cosmology_params.h,
    pair_index=pair_index_3x2pt,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_h,
    relative=DELTA_h_RELATIVE,
    include_noise=True,
)

dcl_dbg_3x2pt = compute_dcl_dtheta(
    parameter=b_g_param,
    pair_index=pair_index_3x2pt,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_B_G,
    relative=DELTA_B_G_RELATIVE,
    include_noise=True,
)

cl_derivatives_3x2pt = {
    "h": dcl_dh_3x2pt,
    "b_g": dcl_dbg_3x2pt,
    "f_NL": dcl_dfnl_3x2pt,
}

parameters_3x2pt.cosmology_params = cosmology_params

fisher_3x2pt = compute_fisher_analysis(
    cl_derivatives=cl_derivatives_3x2pt,
    cl_matrix=cl_matrix_3x2pt,
    ells=ells,
    parameters=parameters_3x2pt,
    f_sky=f_sky_3x2pt,
)

# %%
# Compute derivatives for Fisher parameters (full)
logger.info("Computing Fisher derivatives (full)")

dcl_dfnl_full = compute_dcl_dtheta(
    parameter=f_nl_param,
    pair_index=pair_index_full,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_F_NL,
    relative=DELTA_F_NL_RELATIVE,
    include_noise=True,
)

dcl_dh_full = compute_dcl_dtheta(
    parameter=cosmology_params.h,
    pair_index=pair_index_full,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_h,
    relative=DELTA_h_RELATIVE,
    include_noise=True,
)

dcl_dbg_full = compute_dcl_dtheta(
    parameter=b_g_param,
    pair_index=pair_index_full,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_B_G,
    relative=DELTA_B_G_RELATIVE,
    include_noise=True,
)

dcl_dbbh_full = compute_dcl_dtheta(
    parameter=b_bbh_param,
    pair_index=pair_index_full,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_B_BBH,
    relative=DELTA_B_BBH_RELATIVE,
    include_noise=True,
)

if APPLY_BBH_DAMPING:
    bbh_index = 2  # [obs_g, obs_wl, obs_b, obs_k]

    def _apply_bbh_damping(matrix):
        matrix[:, bbh_index, bbh_index] *= bbh_damping**2
        for idx in range(matrix.shape[1]):
            if idx == bbh_index:
                continue
            matrix[:, bbh_index, idx] *= bbh_damping
            matrix[:, idx, bbh_index] *= bbh_damping

    for dcl in (dcl_dfnl_full, dcl_dh_full, dcl_dbg_full, dcl_dbbh_full):
        _apply_bbh_damping(dcl)

cl_derivatives_full = {
    "h": dcl_dh_full,
    "b_g": dcl_dbg_full,
    "b_bbh": dcl_dbbh_full,
    "f_NL": dcl_dfnl_full,
}

parameters_full.cosmology_params = cosmology_params

fisher_full = compute_fisher_analysis(
    cl_derivatives=cl_derivatives_full,
    cl_matrix=cl_matrix_full,
    ells=ells,
    parameters=parameters_full,
    f_sky=f_sky_full,
)

# %% [markdown]
# ## Results Comparison

# %%
marg_3x2pt = fisher_3x2pt.marginalized_errors()
marg_full = fisher_full.marginalized_errors()

print("Marginalized 1-sigma errors:")
print(f"  3x2pt only: sigma(f_NL) = {marg_3x2pt['f_NL']:.3f}")
print(f"  3x2pt + BBH: sigma(f_NL) = {marg_full['f_NL']:.3f}")

labels = ["3x2pt", "3x2pt+BBH"]
vals = [marg_3x2pt["f_NL"], marg_full["f_NL"]]

fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(labels, vals, color=["tab:blue", "tab:orange"])
ax.set_ylabel(r"$\sigma(f_{\mathrm{NL}})$")
ax.set_title("Fisher Forecast Comparison")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "sigma_fnl_comparison.png")

# %% [markdown]
# ## Save Results

# %%
np.savez(
    OUTPUT_DIR / "fisher_3x2pt_bbh_fnl_results.npz",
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
    parameter_names=np.array(fisher_full.parameter_names),
    parameter_values=np.array(fisher_full.parameter_values),
    sigma_marg_3x2pt=np.array([marg_3x2pt[p] for p in fisher_3x2pt.parameter_names]),
    sigma_marg_full=np.array([marg_full[p] for p in fisher_full.parameter_names]),
)

logger.info("Saved results to %s", OUTPUT_DIR)

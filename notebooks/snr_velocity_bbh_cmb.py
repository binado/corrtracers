# %% [markdown]
# # Signal-to-Noise Analysis: Peculiar Velocity, BBH, and CMB Lensing
#
# This notebook computes signal-to-noise ratios (SNR) for:
# - **Peculiar velocity (u)**: Multiple surveys (DESI, 4HS, LSST) with PeculiarVelocityKernel
# - **BBH clustering (b)**: Binary black hole auto-correlation
# - **CMB lensing (k)**: CMB convergence auto-correlation
# - **All cross-correlations**: u×b, u×k, b×k
#
# We compute both per-multipole SNR and cumulative SNR to assess detectability.

# %%
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from corrtracers.bias import get_bias
from corrtracers.correlations import compute_angular_cl
from corrtracers.cosmology import CAMBCosmology
from corrtracers.covariance import compute_auto_covariance, compute_cross_covariance
from corrtracers.kernel import DensityKernel, PeculiarVelocityKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    PeculiarVelocity,
)
from corrtracers.params import CosmologyParams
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
OUTPUT_DIR = Path("../outputs_snr")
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

# --- Integration Parameters ---
LMIN = 2
LMAX = 500
KMIN = 1e-4
KMAX = 100.0
NPOINTS = 1024
ZMIN = 1e-3
ZMAX_SURVEYS = 1.0
ZMAX_BBH = 3.0

# --- Survey Selection ---
VELOCITY_SURVEYS = ["DESI", "4HS", "LSST"]
CMB_SURVEY = "SO"

# --- Peculiar Velocity ---
ALPHA = 0.2

# --- BBH ---
BBH_N_EVENTS = 5e5
BBH_BIAS_TYPE = "constant"
BBH_BIAS_CONST = 2.0
BBH_BIAS_EXPONENT = 1.0
BBH_SKY_AREA_UNCERTAINTY_DEG2 = 200
APPLY_BBH_DAMPING = True

# %% [markdown]
# ## Cosmology Setup

# %%
cosmology_params = CosmologyParams.from_dict(COSMOLOGY)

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
# ## Observables
#
# Create peculiar velocity observables for each survey, plus BBH and CMB lensing.

# %%
survey_observables = {}

for survey_name in VELOCITY_SURVEYS:
    survey = NumberCountsSurvey.from_file(survey_name, cosmology, input_dir=INPUT_DIR)
    kernel_u = PeculiarVelocityKernel.from_survey(cosmology, survey, z=z_survey)
    obs_u = PeculiarVelocity(cosmology, survey, kernels=[kernel_u], alpha=ALPHA)
    survey_observables[survey_name] = {"u": obs_u}

# BBH clustering
bbh_survey = GWSurvey.from_gwtc_file(
    cosmology, n_events=BBH_N_EVENTS, input_dir=INPUT_DIR
)

bias_b = get_bias(
    z_bbh,
    bias_type=BBH_BIAS_TYPE,
    const=BBH_BIAS_CONST,
    exponent=BBH_BIAS_EXPONENT,
)

density_kernel_b = DensityKernel.from_survey(
    cosmology, bbh_survey, bias=bias_b, z=z_bbh
)
obs_b = BinaryBlackHoleClustering(cosmology, bbh_survey, kernels=[density_kernel_b])

# CMB lensing
cmb_survey = CMBLensingSurvey.from_noise_file(CMB_SURVEY, input_dir=INPUT_DIR)
obs_k = CMBLensing(cosmology, cmb_survey)

# %% [markdown]
# ## BBH Damping Factor

# %%
ell_dampen = multipole_damping_factor_from_sky_area_uncertainty(
    BBH_SKY_AREA_UNCERTAINTY_DEG2, degrees=True
)
bbh_damping = np.exp(-ells * (ells + 1) / ell_dampen**2)
logger.info("BBH damping: ell_dampen = %.2f", ell_dampen)

# %% [markdown]
# ## Compute Angular Power Spectra

# %%
cl = {survey_name: {} for survey_name in VELOCITY_SURVEYS}

for survey_name, tracers in survey_observables.items():
    obs_u = tracers["u"]
    cl[survey_name]["uu"] = compute_angular_cl(obs_u, obs_u, ells, k_arr)
    cl[survey_name]["ub"] = compute_angular_cl(obs_u, obs_b, ells, k_arr)
    cl[survey_name]["uk"] = compute_angular_cl(obs_u, obs_k, ells, k_arr)

cl_bb = compute_angular_cl(obs_b, obs_b, ells, k_arr)
cl_bk = compute_angular_cl(obs_b, obs_k, ells, k_arr)
cl_kk = compute_angular_cl(obs_k, obs_k, ells, k_arr)

if APPLY_BBH_DAMPING:
    cl_bb = cl_bb * bbh_damping**2
    cl_bk = cl_bk * bbh_damping
    for survey_name in VELOCITY_SURVEYS:
        cl[survey_name]["ub"] = cl[survey_name]["ub"] * bbh_damping

# %% [markdown]
# ## Compute Noise Spectra and Covariances

# %%
noise_b = obs_b.noise_spectrum(ells)
noise_k = obs_k.noise_spectrum(ells)

cov = {survey_name: {} for survey_name in VELOCITY_SURVEYS}

for survey_name, tracers in survey_observables.items():
    obs_u = tracers["u"]
    noise_u = obs_u.noise_spectrum(ells)
    f_sky = obs_u.survey.sky_area / (4 * np.pi)

    cov[survey_name]["uu"] = compute_auto_covariance(
        ells, cl[survey_name]["uu"], noise_u, f_sky
    )
    cov[survey_name]["ub"] = compute_cross_covariance(
        ells,
        cl[survey_name]["uu"],
        cl_bb,
        cl[survey_name]["ub"],
        noise_u,
        noise_b,
        f_sky=f_sky,
    )
    cov[survey_name]["uk"] = compute_cross_covariance(
        ells,
        cl[survey_name]["uu"],
        cl_kk,
        cl[survey_name]["uk"],
        noise_u,
        noise_k,
        f_sky=f_sky,
    )

f_sky_k = obs_k.survey.sky_area / (4 * np.pi)

cov_bb = compute_auto_covariance(ells, cl_bb, noise_b, f_sky=1.0)
cov_bk = compute_cross_covariance(
    ells, cl_bb, cl_kk, cl_bk, noise_b, noise_k, f_sky=f_sky_k
)
cov_kk = compute_auto_covariance(ells, cl_kk, noise_k, f_sky=f_sky_k)

# %% [markdown]
# ## Signal-to-Noise Ratio


# %%
def snr_per_ell(cl_arr, cov_arr):
    sigma = np.sqrt(cov_arr)
    out = np.zeros_like(cl_arr)
    mask = sigma > 0
    out[mask] = np.abs(cl_arr[mask]) / sigma[mask]
    return out


def cumulative_snr(cl_arr, cov_arr):
    snr = snr_per_ell(cl_arr, cov_arr)
    return np.sqrt(np.cumsum(snr**2))


snr = {survey_name: {} for survey_name in VELOCITY_SURVEYS}

for survey_name in VELOCITY_SURVEYS:
    snr[survey_name]["uu"] = cumulative_snr(
        cl[survey_name]["uu"], cov[survey_name]["uu"]
    )
    snr[survey_name]["ub"] = cumulative_snr(
        cl[survey_name]["ub"], cov[survey_name]["ub"]
    )
    snr[survey_name]["uk"] = cumulative_snr(
        cl[survey_name]["uk"], cov[survey_name]["uk"]
    )

snr_bb = cumulative_snr(cl_bb, cov_bb)
snr_bk = cumulative_snr(cl_bk, cov_bk)
snr_kk = cumulative_snr(cl_kk, cov_kk)

# %% [markdown]
# ## Visualization

# %%
fig, axes = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
(ax_uu, ax_ub, ax_uk) = axes

colors = {"DESI": "tab:red", "4HS": "tab:blue", "LSST": "tab:green"}

for survey_name in VELOCITY_SURVEYS:
    ax_uu.plot(ells, snr[survey_name]["uu"], label=survey_name, c=colors[survey_name])
    ax_ub.plot(ells, snr[survey_name]["ub"], label=survey_name, c=colors[survey_name])
    ax_uk.plot(ells, snr[survey_name]["uk"], label=survey_name, c=colors[survey_name])

ax_uu.set_ylabel("uu cumulative SNR")
ax_ub.set_ylabel("ub cumulative SNR")
ax_uk.set_ylabel("uk cumulative SNR")

ax_uk.set_xlabel(r"$\ell$")
ax_uu.legend(loc="upper left")

for ax in axes:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "snr_velocity_surveys.png")

# BBH / CMB
fig2, axes2 = plt.subplots(3, 1, figsize=(7, 10), sharex=True)
(ax_bb, ax_bk, ax_kk) = axes2

ax_bb.plot(ells, snr_bb, c="black")
ax_bk.plot(ells, snr_bk, c="black")
ax_kk.plot(ells, snr_kk, c="black")

ax_bb.set_ylabel("bb cumulative SNR")
ax_bk.set_ylabel("bk cumulative SNR")
ax_kk.set_ylabel("kk cumulative SNR")

ax_kk.set_xlabel(r"$\ell$")

for ax in axes2:
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)

fig2.tight_layout()
fig2.savefig(OUTPUT_DIR / "snr_bbh_cmb.png")

# %% [markdown]
# ## Save Results

# %%
np.savez(
    OUTPUT_DIR / "snr_velocity_bbh_cmb_results.npz",
    ells=ells,
    surveys=np.array(VELOCITY_SURVEYS),
    cl_uu=np.array([cl[s]["uu"] for s in VELOCITY_SURVEYS]),
    cl_ub=np.array([cl[s]["ub"] for s in VELOCITY_SURVEYS]),
    cl_uk=np.array([cl[s]["uk"] for s in VELOCITY_SURVEYS]),
    cl_bb=cl_bb,
    cl_bk=cl_bk,
    cl_kk=cl_kk,
    cov_uu=np.array([cov[s]["uu"] for s in VELOCITY_SURVEYS]),
    cov_ub=np.array([cov[s]["ub"] for s in VELOCITY_SURVEYS]),
    cov_uk=np.array([cov[s]["uk"] for s in VELOCITY_SURVEYS]),
    cov_bb=cov_bb,
    cov_bk=cov_bk,
    cov_kk=cov_kk,
    snr_uu=np.array([snr[s]["uu"] for s in VELOCITY_SURVEYS]),
    snr_ub=np.array([snr[s]["ub"] for s in VELOCITY_SURVEYS]),
    snr_uk=np.array([snr[s]["uk"] for s in VELOCITY_SURVEYS]),
    snr_bb=snr_bb,
    snr_bk=snr_bk,
    snr_kk=snr_kk,
    f_sky_k=f_sky_k,
)

logger.info("Saved results to %s", OUTPUT_DIR)

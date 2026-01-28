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


from corrtracers.utils import configure_logging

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

# --- Survey Selection ---
VELOCITY_SURVEYS = ["DESI", "4HS", "LSST"]  # Multiple surveys for comparison
CMB_SURVEY = "PLANCK"

# %% [markdown]
# ## Summary
#
# This notebook demonstrates multi-survey SNR analysis combining peculiar
# velocity, BBH clustering, and CMB lensing. Use the corrtracers API to:
# - Load multiple survey data (DESI, 4HS, LSST)
# - Create observables for each tracer type
# - Compute auto- and cross-correlations
# - Calculate per-multipole and cumulative SNR

# %%
logger.info("Notebook template for multi-survey SNR analysis")
logger.info(f"Surveys: {VELOCITY_SURVEYS}")
logger.info("Implement using: NumberCountsSurvey, GWSurvey, CMBLensingSurvey")
logger.info("Compute SNR_ℓ and cumulative SNR for all observable pairs")

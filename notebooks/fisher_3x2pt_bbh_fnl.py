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

# --- Integration Parameters ---
LMIN = 2
LMAX = 500

# %% [markdown]
# ## Summary
#
# This notebook demonstrates Fisher matrix forecasting combining 3x2pt weak
# lensing with BBH clustering to constrain primordial non-Gaussianity (f_NL).
# Use the corrtracers API to load surveys, create observables, compute kernels,
# and perform Fisher analysis.

# %%
logger.info("Notebook template for 3x2pt + BBH Fisher analysis")
logger.info("Implement using: Config.from_cli(), surveys, observables, kernels")
logger.info("Compute C_ℓ, Fisher matrices, and parameter constraints")

# %% [markdown]
# # Constraining local PNG with the clustering of binary black holes
#
# This notebook computes:
# 1. The auto- and cross-angular power spectra for binary black holes (BBHs) and the lensing convergence of the CMB for different values of $`f_{\mathrm{NL}}`$
# 2. Fisher matrix for $`f_{\mathrm{NL}}`$ using the three power spectra $`C_{\ell}^{bb}, C_{\ell}^{\kappa \kappa}, C_{\ell}^{b\kappa}`$.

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
from corrtracers.fisher import compute_fisher_analysis, compute_fisher_matrix
from corrtracers.kernel import CMBLensingKernel, DensityKernel, DensityPNGKernel
from corrtracers.observables import BinaryBlackHoleClustering, CMBLensing
from corrtracers.params import CosmologyParams, Parameter, ParameterList
from corrtracers.surveys import CMBLensingSurvey, GWSurvey
from corrtracers.utils import configure_logging

# %config InlineBackend.figure_format = 'retina'

configure_logging()
logger = logging.getLogger(__name__)

# %% [markdown]
# ## Configuration
#
# All parameters are defined here for easy modification.

# %%
# --- Paths ---
INPUT_DIR = Path("../inputs")
OUTPUT_DIR = Path("../outputs_fnl")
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

# Derived cosmology parameters
H0_FIDUCIAL = 100.0 * COSMOLOGY["h"]

# PNG universality relation exponent
UNIVERSALITY_RELATION_P = 1.0

# --- Integration Parameters ---
LMIN = 2
LMAX = 500
KMIN = 1e-4
KMAX = 100.0
NPOINTS = 1024
ZMIN = 1e-3
ZMAX_BBH = 3.0

# --- CMB Lensing ---
CMB_SURVEY = "PLANCK"

# --- BBH ---
BBH_N_EVENTS = 5e5  # 1e5 event per year for 5 years of observation time
BBH_BIAS_TYPE = "constant"
BBH_BIAS_CONST = 2.0
BBH_BIAS_EXPONENT = 1.0

# --- f_NL Values ---
F_NL_VALUES = [-50, 0, 50]
F_NL_FIDUCIAL = 50  # Fiducial value for Fisher matrix

# --- Fisher ---
F_SKY = 0.67

# Numerical derivative steps
DELTA_F_NL = 1e-3
DELTA_F_NL_RELATIVE = False

# Treat H0 as a true cosmology parameter via h (H0 = 100 h)
DELTA_h = 1e-3
DELTA_h_RELATIVE = True

DELTA_B_BBH = 1e-3
DELTA_B_BBH_RELATIVE = True

# %% [markdown]
# ## Cosmology
#
# Setting up cosmological parameters and a `CAMBCosmology` instance to interface with `camb`:

# %%
cosmology_params = CosmologyParams.from_dict(COSMOLOGY)

# Activate h as a Fisher cosmology parameter (equivalent to H0=100h)
cosmology_params.h.is_active = True

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=ZMIN,
    zmax=ZMAX_BBH,
    kmax=KMAX,
    lmax=LMAX,
    npoints=NPOINTS,
)

# Grids
ells = np.arange(LMIN, LMAX + 1)
k_arr = np.geomspace(KMIN, KMAX, NPOINTS)
z_arr = np.linspace(ZMIN, ZMAX_BBH, NPOINTS)

# %% [markdown]
# ## Setting up observables

# %%
# CMB Lensing (constant across f_NL)
cmb_survey = CMBLensingSurvey.from_noise_file(CMB_SURVEY, input_dir=INPUT_DIR)
obs_cmb = CMBLensing(cosmology, cmb_survey)

# BBH - Always include DensityPNGKernel (with fiducial f_NL) so we can vary it
gw_survey = GWSurvey.from_gwtc_file(
    cosmology, n_events=BBH_N_EVENTS, input_dir=INPUT_DIR
)
bias_b = get_bias(z_arr, BBH_BIAS_TYPE, BBH_BIAS_CONST, BBH_BIAS_EXPONENT)

density_kernel = DensityKernel.from_survey(cosmology, gw_survey, bias=bias_b, z=z_arr)
png_kernel = DensityPNGKernel.from_survey(
    cosmology,
    gw_survey,
    bias=bias_b,
    z=z_arr,
    f_NL=F_NL_FIDUCIAL,
    p=UNIVERSALITY_RELATION_P,
)

obs_bbh = BinaryBlackHoleClustering(
    cosmology,
    gw_survey,
    [density_kernel, png_kernel],
    BBH_SKY_AREA_UNCERTAINTY,  # noqa: F821
)

# %%
fig, ax = plt.subplots()
ax.plot(gw_survey.z, gw_survey.nz)
ax.set(xlabel=r"$z$", ylabel=r"$n(z)$")
fig.tight_layout()

# %%
# Plot BBH window function
fig, ax = plt.subplots()
chi_bbh = cosmology.comoving_radial_distance(z_arr)
ax.semilogx(chi_bbh, density_kernel.window_function(chi_bbh))
ax.set(xlabel=r"$\chi \, (\text{Mpc})$", ylabel=r"$W^b(\chi)$")
fig.tight_layout()

# %% [markdown]
# ## Computing angular power spectra for different values of $`f_{\mathrm{NL}}`$

# %%
results = {
    "bb": {},  # BBH auto
    "kk": {},  # CMB auto
    "bk": {},  # BBH-CMB cross
}

for f_nl in F_NL_VALUES:
    print(f"\nComputing for f_NL = {f_nl}")

    # Update f_NL in the PNG kernel
    png_kernel.f_NL = f_nl
    obs_bbh.clear_cache()

    # Compute spectra
    results["bb"][f_nl] = compute_angular_cl(obs_bbh, obs_bbh, ells, k_arr)
    results["kk"][f_nl] = compute_angular_cl(obs_cmb, obs_cmb, ells, k_arr)
    results["bk"][f_nl] = compute_angular_cl(obs_bbh, obs_cmb, ells, k_arr)

    print(f"  C_ell^bb at ell=10: {results['bb'][f_nl][8]:.4e}")
    print(f"  C_ell^bk at ell=10: {results['bk'][f_nl][8]:.4e}")

# Reset to fiducial
png_kernel.f_NL = F_NL_FIDUCIAL
obs_bbh.clear_cache()

# %% [markdown]
# ## Plot Power Spectra

# %%
colors = {-50: "blue", 0: "black", 50: "red"}
styles = {-50: "--", 0: "-", 50: "-."}

fig, (ax_bb, ax_bk) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

# BBH Auto
for f_nl in F_NL_VALUES:
    ax_bb.loglog(
        ells,
        results["bb"][f_nl],
        label=f"$f_{{NL}} = {f_nl}$",
        color=colors[f_nl],
        linestyle=styles[f_nl],
    )

ax_bb.set_ylabel(r"$C_\ell^{bb}$", fontsize=12)
ax_bb.legend()
ax_bb.set_title("BBH auto-correlation")
ax_bb.grid(True, which="both", linestyle="--", alpha=0.5)

# BBH-CMB Cross
for f_nl in F_NL_VALUES:
    ax_bk.loglog(
        ells,
        results["bk"][f_nl],
        label=f"$f_{{NL}} = {f_nl}$",
        color=colors[f_nl],
        linestyle=styles[f_nl],
    )

ax_bk.set_xlabel(r"Multipole $\ell$", fontsize=12)
ax_bk.set_ylabel(r"$C_\ell^{b\kappa}$", fontsize=12)
ax_bk.set_title("BBH-CMB lensing cross-correlation")
ax_bk.grid(True, which="both", linestyle="--", alpha=0.5)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "power_spectra.png")

# %% [markdown]
# ## Zoom-in Plot (ℓ ≤ 100, Linear Y-axis)

# %%
ell_zoom_max = 100
zoom_mask = ells <= ell_zoom_max
ells_zoom = ells[zoom_mask]

fig_zoom, (ax_bb_zoom, ax_bk_zoom) = plt.subplots(2, 1, figsize=(8, 10), sharex=True)

# BBH Auto (zoomed)
for f_nl in F_NL_VALUES:
    ax_bb_zoom.semilogx(
        ells_zoom,
        results["bb"][f_nl][zoom_mask],
        label=f"$f_{{NL}} = {f_nl}$",
        color=colors[f_nl],
        linestyle=styles[f_nl],
    )

ax_bb_zoom.set_ylabel(r"$C_\ell^{bb}$", fontsize=12)
ax_bb_zoom.legend()
ax_bb_zoom.set_title(r"BBH auto-correlation ($\ell \leq 100$)")
ax_bb_zoom.grid(True, which="both", linestyle="--", alpha=0.5)

# BBH-CMB Cross (zoomed)
for f_nl in F_NL_VALUES:
    ax_bk_zoom.semilogx(
        ells_zoom,
        results["bk"][f_nl][zoom_mask],
        label=f"$f_{{NL}} = {f_nl}$",
        color=colors[f_nl],
        linestyle=styles[f_nl],
    )

ax_bk_zoom.set_xlabel(r"Multipole $\ell$", fontsize=12)
ax_bk_zoom.set_ylabel(r"$C_\ell^{b\kappa}$", fontsize=12)
ax_bk_zoom.set_title(r"BBH-CMB lensing cross-correlation ($\ell \leq 100$)")
ax_bk_zoom.grid(True, which="both", linestyle="--", alpha=0.5)

fig_zoom.tight_layout()
fig_zoom.savefig(OUTPUT_DIR / "power_spectra_zoom.png")

# %% [markdown]
# ## Fisher Matrix
#
# In the cells below, we compute the fisher matrix for three parameters: $`H_0, b_\mathrm{BBH}`$ and $`f_{\mathrm{NL}}`$.

# %%
# Create observable pair index
observables = [obs_bbh, obs_cmb]
pair_index = ObservablePairIndex(observables=observables)

print(f"Number of observables: {pair_index.n_observables}")
print(f"Sky fraction: {F_SKY}")

print("\nFiducials:")
print(f"  f_NL = {F_NL_FIDUCIAL}")
print(f"  h    = {COSMOLOGY['h']:.4f}  (H0 = {H0_FIDUCIAL:.2f} km/s/Mpc)")
print(f"  b_BBH = {BBH_BIAS_CONST}")

print("\nDerivative steps:")
print(f"  f_NL: delta={DELTA_F_NL} (relative={DELTA_F_NL_RELATIVE})")
print(f"  h:    delta={DELTA_h} (relative={DELTA_h_RELATIVE})")
print(f"  b_BBH: delta={DELTA_B_BBH} (relative={DELTA_B_BBH_RELATIVE})")


# %%
# Create observable updater for Fisher parameters
def observable_updater(param_name: str, new_value: float) -> None:
    """Update observables when a Fisher parameter changes."""
    global cosmology, cosmology_params

    if param_name == "f_NL":
        # Update f_NL in the PNG kernel
        png_kernel.f_NL = new_value
        obs_bbh.clear_cache()
        return

    if param_name == "b_bbh":
        # Update BBH bias in both density and PNG kernels
        new_bias = get_bias(z_arr, BBH_BIAS_TYPE, new_value, BBH_BIAS_EXPONENT)
        density_kernel.bias = np.asarray(new_bias)
        png_kernel.bias = np.asarray(new_bias)
        obs_bbh.clear_cache()
        return

    if param_name == "h":
        # Rebuild cosmology (CAMB) for a new h value (H0 = 100 h).
        # We keep physical densities (Omega_b_h2, Omega_c_h2) fixed via COSMOLOGY dict.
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

        # Update CMB lensing observable (kernel internally builds an extended-z cosmology)
        obs_cmb.kernels.clear()
        obs_cmb.kernels.append(CMBLensingKernel(cosmology))
        obs_cmb.cosmology = obs_cmb.kernels[0].cosmology
        obs_cmb.clear_cache()

        # Update BBH observable + kernels to use the new cosmology
        obs_bbh.cosmology = cosmology
        density_kernel.cosmology = cosmology
        png_kernel.cosmology = cosmology
        obs_bbh.clear_cache()
        return

    raise ValueError(f"Unknown parameter name: {param_name}")


# %%
# Fisher parameters (active)
bbh_bias_param = Parameter(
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

parameters = ParameterList(
    cosmology_params=cosmology_params,
    tracer_params=[bbh_bias_param, f_nl_param],
)

print("Active Fisher parameters:")
for p in parameters.active_params():
    if p.name == "h":
        print(f"  h = {p.value:.4f} (H0 = {100.0 * p.value:.2f} km/s/Mpc)")
    else:
        print(f"  {p.name} = {p.value}")

# %%
# Pre-compute kernels at fiducial
print("Pre-computing kernels...")
for obs in observables:
    obs.compute_kernel(ells, k_arr)

# %%
# Compute fiducial C_ell matrix with noise
print("Computing fiducial C_ell matrix...")
cl_matrix_fiducial = compute_cl_matrix(pair_index, ells, k_arr, include_noise=True)

print(f"C_ell matrix shape: {cl_matrix_fiducial.shape}")
print("  [0,0] = C_ell^bb + N_bb")
print("  [0,1] = C_ell^bk")
print("  [1,1] = C_ell^kk + N_kk")

# %%
# Compute derivatives using central differences
print("Computing dC_ell/dtheta using central differences...")

print("  -> dC_ell/df_NL")
dcl_dfnl = compute_dcl_dtheta(
    parameter=f_nl_param,
    pair_index=pair_index,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_F_NL,
    relative=DELTA_F_NL_RELATIVE,
    include_noise=True,
)

print("  -> dC_ell/dh  (H0 = 100 h)")
dcl_dh = compute_dcl_dtheta(
    parameter=cosmology_params.h,
    pair_index=pair_index,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_h,
    relative=DELTA_h_RELATIVE,
    include_noise=True,
)

print("  -> dC_ell/db_BBH")
dcl_db = compute_dcl_dtheta(
    parameter=bbh_bias_param,
    pair_index=pair_index,
    observable_updater=observable_updater,
    ells=ells,
    k=k_arr,
    delta=DELTA_B_BBH,
    relative=DELTA_B_BBH_RELATIVE,
    include_noise=True,
)

print("Done.")
print(f"dC_ell/df_NL shape: {dcl_dfnl.shape}")
print(f"dC_ell/dh    shape: {dcl_dh.shape}")
print(f"dC_ell/db_BBH shape: {dcl_db.shape}")

# %%
# Compute Fisher analysis in the (h, b_bbh, f_NL) basis
# Keep ParameterList in sync with the (possibly rebuilt) cosmology_params
parameters.cosmology_params = cosmology_params

cl_derivatives = {
    "h": dcl_dh,
    "b_bbh": dcl_db,
    "f_NL": dcl_dfnl,
}

fisher_result_h = compute_fisher_analysis(
    cl_derivatives=cl_derivatives,
    cl_matrix=cl_matrix_fiducial,
    ells=ells,
    parameters=parameters,
    f_sky=F_SKY,
)

fisher_matrix_h = fisher_result_h.matrix

# Report results in the equivalent (H0, b_bbh, f_NL) basis, with H0 = 100 h
# Jacobian A = d(h, b, f)/d(H0, b, f) = diag(1/100, 1, 1)
A = np.eye(3)
A[0, 0] = 1.0 / 100.0

fisher_matrix = A.T @ fisher_matrix_h @ A
covariance = np.linalg.inv(fisher_matrix)

parameter_names = ["H0", "b_bbh", "f_NL"]
parameter_values = np.array([H0_FIDUCIAL, bbh_bias_param.value, f_nl_param.value])

conditional_errors = {
    name: float(1.0 / np.sqrt(fisher_matrix[i, i]))
    for i, name in enumerate(parameter_names)
}
marginalized_errors = {
    name: float(np.sqrt(covariance[i, i])) for i, name in enumerate(parameter_names)
}

print("\nFisher matrix parameter order:")
print("  " + ", ".join(parameter_names))

print("\nFisher Matrix:")
print(fisher_matrix)

print("\n1-sigma conditional (others fixed):")
for name in parameter_names:
    print(f"  {name}: {conditional_errors[name]:.4g}")

print("\n1-sigma marginalized (others marginalized):")
for name in parameter_names:
    print(f"  {name}: {marginalized_errors[name]:.4g}")

sigma_fnl = marginalized_errors["f_NL"]
print(f"\nMarginalized 1-sigma on f_NL: {sigma_fnl:.2f}")

# %%
report = {
    "config": {
        "cosmology": {
            "f_NL": F_NL_FIDUCIAL,
            "h": COSMOLOGY["h"],
            "universality_relation_p": UNIVERSALITY_RELATION_P,
        },
        "bbh": {
            "z_max": ZMAX_BBH,
            "n_events": BBH_N_EVENTS,
            "bias_type": BBH_BIAS_TYPE,
            "bias_const": BBH_BIAS_CONST,
            "bias_exponent": BBH_BIAS_EXPONENT,
            "sky_area_uncertainty_deg2": BBH_SKY_AREA_UNCERTAINTY,  # noqa: F821
            "filepath": str(BBH_FILEPATH),  # noqa: F821
        },
    },
    "errors": {
        "conditional": conditional_errors,
        "marginalized": marginalized_errors,
    },
}


def update_report(filepath: Path, new_report: dict) -> None:
    """Update the report JSON file with new results."""
    import json  # noqa: F401

    if filepath.exists():
        with open(filepath, "r") as f:
            existing_report = json.load(f)  # noqa: F821
    else:
        existing_report = []

    if not isinstance(existing_report, list):
        existing_report = [existing_report]

    existing_report.append(new_report)

    with open(filepath, "w") as f:
        json.dump(existing_report, f, indent=4)  # noqa: F821


update_report(REPORT_FILEPATH, report)  # noqa: F821


# %% [markdown]
# ## Cumulative Fisher Information


# %%
def compute_cumulative_fisher(ell_max_values):
    """Compute marginalized Fisher information for f_NL as a function of ell_max."""
    cumulative_fisher_fnl = []
    cumulative_sigma_fnl = []

    # Jacobian A = d(h, b, f)/d(H0, b, f) = diag(1/100, 1, 1)
    A = np.eye(3)
    A[0, 0] = 1.0 / 100.0
    idx_fnl = 2  # (H0, b_bbh, f_NL) ordering

    for ell_max in ell_max_values:
        mask = ells <= ell_max
        ells_sub = ells[mask]
        cl_sub = cl_matrix_fiducial[mask]

        cl_derivatives_sub = {
            "h": dcl_dh[mask],
            "b_bbh": dcl_db[mask],
            "f_NL": dcl_dfnl[mask],
        }

        F_sub_h = compute_fisher_matrix(
            cl_derivatives=cl_derivatives_sub,
            cl_matrix=cl_sub,
            ells=ells_sub,
            f_sky=F_SKY,
        )

        # Transform to (H0, b_bbh, f_NL) basis
        F_sub = A.T @ F_sub_h @ A
        cov_sub = np.linalg.inv(F_sub)
        var_fnl = cov_sub[idx_fnl, idx_fnl]
        cumulative_sigma_fnl.append(np.sqrt(var_fnl))
        cumulative_fisher_fnl.append(1.0 / var_fnl)

    return np.array(cumulative_fisher_fnl), np.array(cumulative_sigma_fnl)


ell_max_values = np.arange(10, LMAX + 1, 10)
cumulative_fisher, cumulative_sigma = compute_cumulative_fisher(ell_max_values)

# %%
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Cumulative Fisher (marginalized)
ax1.semilogy(ell_max_values, cumulative_fisher)
ax1.set_xlabel(r"$\ell_{max}$", fontsize=12)
ax1.set_ylabel(r"$1/\sigma^2(f_{NL})$", fontsize=12)
ax1.set_title("Cumulative Fisher Information (marginalized)")
ax1.grid(True, alpha=0.5)

# Cumulative sigma
ax2.plot(ell_max_values, cumulative_sigma)
ax2.set_xlabel(r"$\ell_{max}$", fontsize=12)
ax2.set_ylabel(r"$\sigma(f_{NL})$", fontsize=12)
ax2.set_title(r"Marginalized 1-$\sigma$ Error on $f_{NL}$")
ax2.grid(True, alpha=0.5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "fisher_cumulative.png")
plt.show()

print(f"\nFinal marginalized σ(f_NL) at ell_max={LMAX}: {cumulative_sigma[-1]:.2f}")

# %% [markdown]
# ## Saving results to a file

# %%
np.savez(
    OUTPUT_DIR / "fnl_analysis_results.npz",
    ells=ells,
    f_nl_values=F_NL_VALUES,
    cl_bb=np.array([results["bb"][f] for f in F_NL_VALUES]),
    cl_kk=np.array([results["kk"][f] for f in F_NL_VALUES]),
    cl_bk=np.array([results["bk"][f] for f in F_NL_VALUES]),
    fisher_matrix=fisher_matrix,
    covariance=covariance,
    parameter_names=np.array(parameter_names),
    parameter_values=parameter_values,
    sigma_marg=np.array([marginalized_errors[n] for n in parameter_names]),
    sigma_cond=np.array([conditional_errors[n] for n in parameter_names]),
    sigma_fnl=sigma_fnl,
    ell_max_values=ell_max_values,
    cumulative_fisher=cumulative_fisher,
    cumulative_sigma=cumulative_sigma,
    f_sky=F_SKY,
)

print(f"Results saved to {OUTPUT_DIR / 'fnl_analysis_results.npz'}")

# %% [markdown]
# ## Summary
#
# This notebook computed:
# 1. Angular power spectra C_ℓ^bb, C_ℓ^κκ, and C_ℓ^bκ for f_NL = -50, 0, 50
# 2. A 3×3 Fisher matrix for the active parameters: H0, b_BBH, f_NL
#    - with H0 treated as a true cosmology parameter via h (H0 = 100h)
# 3. Cumulative (marginalized) Fisher information on f_NL as function of ℓ_max
#
# Key result: marginalized 1-σ constraint on f_NL from BBH × CMB lensing, after marginalizing over H0 and BBH bias.

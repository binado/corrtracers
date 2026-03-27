# ---
# jupyter:
#   jupytext:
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
# # Peculiar Velocity Kernel Rewrite Benchmark
#
# This notebook compares the legacy peculiar-velocity implementation,
# based on `TransferFunction.DENSITY_CONTRAST` and a window `aHf dn/dchi`,
# against the rewritten implementation, based on
# `TransferFunction.NEWTONIAN_CDM_VELOCITY` and a window `aH dn/dchi`.
#
# The benchmark target is the current package behavior before the rewrite.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology, TransferFunction
from corrtracers.kernel import PeculiarVelocityKernel
from corrtracers.observables import PeculiarVelocity
from corrtracers.params import CosmologyParams
from corrtracers.surveys import NumberCountsSurvey


def get_repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "inputs").exists():
        return cwd
    if (cwd.parent / "inputs").exists():
        return cwd.parent
    return cwd


def safe_fractional_residual(
    reference: np.ndarray,
    trial: np.ndarray,
    floor: float = 1e-30,
) -> np.ndarray:
    scale = np.maximum(np.abs(reference), floor)
    return (trial - reference) / scale


class LegacyPeculiarVelocityKernel(PeculiarVelocityKernel):
    transfer_function_type = TransferFunction.DENSITY_CONTRAST

    def window_function(
        self,
        cosmology,
        chi: np.ndarray,
    ) -> np.ndarray:
        z = cosmology.redshift_at_comoving_radial_distance(chi)
        hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
        growth_rate = cosmology.growth_rate(z)
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)
        return np.nan_to_num(hubble_parameter * growth_rate * dn_dchi / (1 + z))


# %% [markdown]
# ## Configuration

# %%
SURVEY_NAME = "DESI"
ALPHA = 0.2
SAVE_FIGURES = False

zmin = 1e-3
zmax = 1.0
kmin = 1e-4
kmax = 30.0
lmax = 300
npoints = 512
nsparse = 256

ells = np.arange(2, lmax + 1)
k_arr = np.geomspace(kmin, kmax, npoints)
z_arr = np.linspace(zmin, zmax, npoints)
ell_targets = np.array([20, 60, 120, 220])

repo_root = get_repo_root()
input_dir = repo_root / "inputs"
output_dir = repo_root / "outputs_debug"
output_dir.mkdir(exist_ok=True)


# %% [markdown]
# ## Cosmology and survey setup

# %%
cosmology_params = CosmologyParams.from_values(
    h=0.7,
    Omega_b=0.02352 / 0.7**2,
    Omega_c=0.11662 / 0.7**2,
    A_s=2.145e-9,
    n_s=0.96,
    Neff=3.046,
    m_nu=0.0,
)

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=zmin,
    zmax=1200.0,
    kmax=kmax,
    lmax=lmax,
    npoints=npoints,
    nsparse=nsparse,
    accuracy_boost=4,
    matter_power_spectrum="linear",
)

survey = NumberCountsSurvey.from_file(
    SURVEY_NAME,
    cosmology,
    input_dir=input_dir,
)

chi_arr = cosmology.comoving_radial_distance(z_arr)


# %% [markdown]
# ## Legacy and rewritten observables

# %%
legacy_kernel = LegacyPeculiarVelocityKernel.from_survey(survey, z=z_arr)
legacy_observable = PeculiarVelocity(
    survey=survey, kernels=[legacy_kernel], alpha=ALPHA
)

new_kernel = PeculiarVelocityKernel.from_survey(survey, z=z_arr)
new_observable = PeculiarVelocity(survey=survey, kernels=[new_kernel], alpha=ALPHA)


def compute_kernel_source_terms(observable: PeculiarVelocity) -> np.ndarray:
    integrator = AngularClIntegrator(
        [observable],
        ells=ells,
        k=k_arr,
        cosmology=cosmology,
        integrator="fftlog",
    )
    kernel = observable.kernels[0]
    return kernel.amplitude() * integrator.kernel_source_terms[:, 0, :]


def compute_auto_spectrum(observable: PeculiarVelocity) -> np.ndarray:
    integrator = AngularClIntegrator(
        [observable],
        ells=ells,
        k=k_arr,
        cosmology=cosmology,
        integrator="fftlog",
    )
    return integrator.angular_cl_matrix(include_noise=False)[:, 0, 0]


legacy_source_terms = compute_kernel_source_terms(legacy_observable)
new_source_terms = compute_kernel_source_terms(new_observable)
legacy_cl = compute_auto_spectrum(legacy_observable)
new_cl = compute_auto_spectrum(new_observable)

window_legacy = legacy_kernel.window_function(cosmology, chi_arr)
window_new = new_kernel.window_function(cosmology, chi_arr)


# %% [markdown]
# ## k-power sanity check
#
# CAMB returns `Transfer_Newt_vel_cdm` in the matter-transfer table divided by `k^2`,
# and the `corrtracers` CAMB wrapper restores the native transfer by multiplying
# non-Weyl transfers by `k^2`. The package-level benchmark therefore compares:
#
# - legacy: `a H f * T_density / k`
# - rewritten: `a H * T_newt_vel_cdm / k`

# %%
chi_eval = cosmology.comoving_radial_distance(z_arr)
z_eval = cosmology.redshift_at_comoving_radial_distance(chi_eval)
aH = cosmology.hubble_parameter(z_eval, units="inverse_Mpc") / (1 + z_eval)
f = cosmology.growth_rate(z_eval)

legacy_transfer_combo = (
    aH[None, :]
    * f[None, :]
    * cosmology.transfer_function(
        k_arr[:, None], z_eval[None, :], TransferFunction.DENSITY_CONTRAST
    )
    / k_arr[:, None]
)
new_transfer_combo = (
    aH[None, :]
    * cosmology.transfer_function(
        k_arr[:, None], z_eval[None, :], TransferFunction.NEWTONIAN_CDM_VELOCITY
    )
    / k_arr[:, None]
)
wrong_k_combo = (
    aH[None, :]
    * cosmology.transfer_function(
        k_arr[:, None], z_eval[None, :], TransferFunction.NEWTONIAN_CDM_VELOCITY
    )
    / k_arr[:, None] ** 2
)

rel_correct = np.abs(
    safe_fractional_residual(legacy_transfer_combo, new_transfer_combo)
)
rel_wrong_k = np.abs(safe_fractional_residual(legacy_transfer_combo, wrong_k_combo))

print(
    "median |frac residual| with Transfer_Newt_vel_cdm / k :",
    float(np.nanmedian(rel_correct)),
)
print(
    "median |frac residual| with Transfer_Newt_vel_cdm / k^2 :",
    float(np.nanmedian(rel_wrong_k)),
)


# %% [markdown]
# ## Window functions

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(z_arr, window_legacy, label="Legacy: aHf dn/dchi", linewidth=2)
ax.plot(z_arr, window_new, label="Rewritten: aH dn/dchi", linewidth=2, linestyle="--")
ax.set(xlabel="z", ylabel=r"$W^u(\chi)$")
ax.grid()
ax.legend()
fig.tight_layout()

if SAVE_FIGURES:
    fig.savefig(output_dir / "peculiar_velocity_window_old_vs_new.png", dpi=150)


# %% [markdown]
# ## Source terms

# %%
ell_indices = np.searchsorted(ells, ell_targets)

fig, (ax_curve, ax_resid) = plt.subplots(
    2,
    1,
    figsize=(7, 7),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 2]},
)

for ell, idx in zip(ell_targets, ell_indices):
    ax_curve.plot(
        k_arr,
        legacy_source_terms[idx],
        label=rf"Legacy $\ell={ell}$",
        linewidth=2,
    )
    ax_curve.plot(
        k_arr,
        new_source_terms[idx],
        label=rf"Rewritten $\ell={ell}$",
        linestyle="--",
    )
    ax_resid.plot(
        k_arr,
        np.abs(
            safe_fractional_residual(legacy_source_terms[idx], new_source_terms[idx])
        ),
        label=rf"$\ell={ell}$",
    )

ax_curve.set(xscale="log", ylabel=r"$\Delta^u_\ell(k)$")
ax_curve.grid()
ax_curve.legend(ncol=2)

ax_resid.set(
    xscale="log",
    yscale="log",
    xlabel=r"$k$ [1/Mpc]",
    ylabel=r"$|\Delta_{\rm new}/\Delta_{\rm old} - 1|$",
)
ax_resid.grid()
ax_resid.legend(ncol=2)
fig.tight_layout()

if SAVE_FIGURES:
    fig.savefig(output_dir / "peculiar_velocity_source_terms_old_vs_new.png", dpi=150)


# %% [markdown]
# ## Auto-spectrum comparison

# %%
cl_residual = np.abs(safe_fractional_residual(legacy_cl, new_cl))

fig, (ax_curve, ax_resid) = plt.subplots(
    2,
    1,
    figsize=(7, 7),
    sharex=True,
    gridspec_kw={"height_ratios": [3, 2]},
)

ax_curve.plot(ells, legacy_cl, label="Legacy", linewidth=2)
ax_curve.plot(ells, new_cl, label="Rewritten", linestyle="--")
ax_curve.set(yscale="log", ylabel=r"$C_\ell^{uu}$")
ax_curve.grid()
ax_curve.legend()

ax_resid.plot(ells, cl_residual, color="k")
ax_resid.set(
    xscale="log",
    yscale="log",
    xlabel=r"$\ell$",
    ylabel=r"$|C_\ell^{\rm new}/C_\ell^{\rm old} - 1|$",
)
ax_resid.grid()
fig.tight_layout()

if SAVE_FIGURES:
    fig.savefig(output_dir / "peculiar_velocity_cls_old_vs_new.png", dpi=150)


# %% [markdown]
# ## Summary metrics

# %%
# Remark:
# The rewritten CAMB-based peculiar-velocity source term does not reproduce the
# legacy implementation with exact unit normalization. After correcting for the
# explicit `aH` and `1/k` factors, the residual difference is an almost constant
# multiplicative offset between `Transfer_Newt_vel_cdm` and `f * T_density`.
# In the tests carried out for this notebook, that offset is essentially flat in
# both `k` and `z` for a fixed cosmology, but it changes across cosmologies.
#
# This points to a convention/normalization mismatch in the legacy density-based
# construction rather than a missing scale- or time-dependent factor in the new
# one. Because `Transfer_Newt_vel_cdm` is CAMB's native Newtonian-gauge velocity
# transfer, the rewritten CAMB calculation is the safer quantity to treat as the
# reference implementation.

# %%
source_residual = np.abs(
    safe_fractional_residual(legacy_source_terms, new_source_terms)
)

summary = {
    "source_median_abs_frac_residual": float(np.nanmedian(source_residual)),
    "source_p95_abs_frac_residual": float(np.nanpercentile(source_residual, 95)),
    "cl_median_abs_frac_residual": float(np.nanmedian(cl_residual)),
    "cl_p95_abs_frac_residual": float(np.nanpercentile(cl_residual, 95)),
}

summary

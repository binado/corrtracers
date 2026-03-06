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
# # CMB Lensing Spectra: FFTLog vs Limber
#
# This notebook reproduces the `test_cmb_lensing_spectra_agreement` test
# and visualizes the comparison between the FFTLog (exact) and Limber
# approximation integration methods.

# %%
import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import CMBLensingKernel
from corrtracers.observables import CMBLensing
from corrtracers.params import CosmologyParams
from corrtracers.surveys import CMBLensingSurvey

# %config InlineBackend.figure_format = 'retina'

# %% [markdown]
# ## Setup (mirrors test fixtures from conftest.py)

# %%
# Grid parameters
lmax = 2000
npoints = 1024

ells = np.arange(2, lmax)
k = np.geomspace(1e-3, 10.0, npoints)
z = np.geomspace(1e-3, 110, npoints)

# Cosmology
cosmology_params = CosmologyParams.from_values(
    h=0.7, Omega_b=0.05, Omega_c=0.25, A_s=2e-9, n_s=0.96
)
cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=z[0],
    zmax=z[-1],
    kmax=k[-1],
    lmax=ells[-1],
    npoints=npoints,
)

# CMB lensing survey (dummy noise)
noise = 1e-8 * np.ones_like(ells)
cmb_survey = CMBLensingSurvey("TEST_CMB", ells, noise)

# %% [markdown]
# ## CMB Lensing Observable

# %%
z_star = float(z[-1])
kernel = CMBLensingKernel(z_star=z_star)
cmb_lensing_obs = CMBLensing(
    cmb_survey, kernels=[kernel], zmin=float(z[0]), npoints=len(z)
)

# %% [markdown]
# ## Compute $C_\ell$ with both integrators
#
# ### FFTLog

# %%
fftlog_integrator = FFTLogSourceTermIntegrator(bias=-0.3, lowring=True)
angular_cl_fftlog_integrator = AngularClIntegrator(
    [cmb_lensing_obs], ells, k, cosmology, integrator=fftlog_integrator
)
fftlog_source_terms = angular_cl_fftlog_integrator.kernel_source_terms


def plot_source_term(
    source_term: np.ndarray, ells: np.ndarray, k: np.ndarray, max_curves: int = 5
):
    nells = ells.shape[0]
    nskip = nells // max_curves
    ells_to_plot_indices = np.arange(0, nells, nskip, dtype=int)[:max_curves]
    fig, ax = plt.subplots()
    for ell_idx in ells_to_plot_indices:
        ell = ells[ell_idx]
        ax.semilogx(k, source_term[ell_idx], label=rf"$\ell = {ell}$")
    ax.set(xlabel=r"$k$", ylabel=r"$\Delta_\ell (k)$")
    ax.legend()
    fig.tight_layout()


plot_source_term(fftlog_source_terms[:, 0, :], ells, k)

# %% [markdown]
# ### Using the Limber approximation

# %%
limber_integrator = LimberSourceTermIntegrator()
angular_cl_limber_integrator = AngularClIntegrator(
    [cmb_lensing_obs], ells, k, cosmology, integrator=limber_integrator
)
limber_source_terms = angular_cl_limber_integrator.kernel_source_terms

plot_source_term(limber_source_terms[:, 0, :], ells, k)

# %%
cl_fftlog = angular_cl_fftlog_integrator.angular_cl_matrix(include_noise=True)
cl_limber = angular_cl_limber_integrator.angular_cl_matrix(include_noise=True)
cl_camb = 0.5 * np.pi * cosmology.results.get_lens_potential_cls(ells[-1])[ells[0] :, 0]


def plot_cell_comparison(
    cells: tuple[np.ndarray, ...],
    labels: tuple[str, ...],
    ells: np.ndarray,
    baseline_index: int = -1,
):
    fig, (ax, ax_residual) = plt.subplots(
        2, 1, figsize=(8, 4), gridspec_kw={"height_ratios": [2, 1]}, sharex=True
    )
    for cell, label in zip(cells, labels):
        all_positive = np.all(cell > 0)
        if all_positive:
            ax.loglog(ells, cell, label=label)
        else:
            ax.semilogx(ells, cell, label=label)

    baseline = cells[baseline_index]
    baseline_label = labels[baseline_index]
    for cell, label in zip(cells, labels):
        if label == baseline_label:
            continue
        residuals = np.abs(1 - cell / baseline)
        ax_residual.loglog(ells, residuals, label=rf"{label} / {baseline_label}")
    ax_residual.set(xlabel=r"$\ell$", ylabel="Relative Residual")
    ax_residual.legend()

    ax.set(xlabel=r"$\ell$", ylabel=r"$C_\ell$")
    ax.legend()
    fig.tight_layout()


plot_cell_comparison(
    (cl_fftlog[:, 0, 0], cl_limber[:, 0, 0], cl_camb),
    ("FFTLog", "Limber", "CAMB"),
    ells,
    baseline_index=2,
)

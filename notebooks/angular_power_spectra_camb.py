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
# # Multi-tracer angular power spectra
#
# This notebook demonstrates the usage of the `corrtracers` library to calculate multi-tracer angular power spectra.

# %%
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology, TransferFunction
from corrtracers.covariance import cl_matrix_covariance
from corrtracers.kernel import DensityKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    PeculiarVelocity,
)
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import (
    CMBLensingNoiseData,
    CMBLensingSurvey,
    GWSurvey,
    NumberCountsSurvey,
)

# %config InlineBackend.figure_format = 'retina'


# %% [markdown]
# Setting plotting configuration:

# %%
# Plotting configuration
article_colwidth = 433.62
notebook_colwidth = 8 * 72.27
colwidth = notebook_colwidth
USE_TEX = False

pub_rc = {
    "text.usetex": USE_TEX,
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": "medium",
    "axes.titlesize": "medium",
    "figure.labelsize": "medium",
    "figure.titlesize": "medium",
    "legend.fontsize": "small",
    "legend.title_fontsize": "small",
    "xtick.labelsize": "small",
    "ytick.labelsize": "small",
}
plt.rcParams.update(**pub_rc)


# %% [markdown]
# Helper function to calculate the correct figure size for a print document:


# %%
def get_figure_size(
    nrows: int = 1,
    ncols: int = 1,
    width: float | Literal["thesis", "beamer"] = "thesis",
    fraction: float = 1,
) -> tuple[float, float]:
    """Calculate figure dimensions to avoid scaling in LaTeX."""
    if width == "thesis":
        width_pt = 426.79135
    elif width == "beamer":
        width_pt = 307.28987
    else:
        width_pt = width

    fig_width_pt = width_pt * fraction
    inches_per_pt = 1 / 72.27
    golden_ratio = (5**0.5 - 1) / 2
    fig_width_in = fig_width_pt * inches_per_pt
    fig_height_in = fig_width_in * golden_ratio * (nrows / ncols)
    return fig_width_in, fig_height_in


# %% [markdown]
# ## Notebook Configuration


# %%
def get_repo_root() -> Path:
    cwd = Path.cwd()
    if (cwd / "inputs").exists():
        return cwd
    if (cwd.parent / "inputs").exists():
        return cwd.parent
    return cwd


def make_bias(name: str, value: float = 1.0) -> Parameter:
    return Parameter(
        name=name,
        value=value,
        parameter_type="bias",
        latex_label=name,
    )


surveys = ["DESI", "4HS", "LSST"]

# Cosmology and integration parameters
zmin = 1e-3
zmax_surveys = 1.0
zmax_cmb = 1200.0
h = 0.7
kmin = 1e-4
kmax = 100.0

# Resolution
lmax = 1000
npoints = 2048
nsparse = 256  # For CAMB internal arrays

# BBH configuration
zmin_bbh = 1e-3
zmax_bbh = 3.0
n_events_bbh = 1e5  # Approximate number from GWTC
sky_area_uncertainty = 200.0  # degrees^2

# Paths
repo_root = get_repo_root()
input_dir = repo_root / "inputs"

# Instantiate arrays
k_arr = np.geomspace(kmin, kmax, npoints)
z_arr_late = np.linspace(zmin, zmax_surveys, npoints)
z_arr_bbh = np.linspace(zmin_bbh, zmax_bbh, npoints)
ells = np.arange(2, lmax + 1)


# %% [markdown]
# ## Setting a cosmology
#
# We use `CAMBCosmology` to calculate cosmological quantities from CAMB and expose them through the unified `corrtracers` cosmology interface.
#

# %%
cosmology_params = CosmologyParams.from_values(
    h=h,
    Omega_b=0.02352 / h**2,
    Omega_c=0.11662 / h**2,
    A_s=2.145e-9,
    n_s=0.96,
    Neff=3.046,
    m_nu=0.0,
)

cosmology = CAMBCosmology.from_params(
    cosmology_params,
    zmin=zmin,
    zmax=zmax_cmb,
    kmax=kmax,
    lmax=lmax,
    npoints=npoints,
    nsparse=nsparse,
    accuracy_boost=4,
    matter_power_spectrum="linear",
)

chi_arr_late = cosmology.comoving_radial_distance(z_arr_late)
z_star = cosmology.z_star
z_arr_cmb = np.geomspace(zmin, z_star, npoints)
chi_arr_cmb = cosmology.comoving_radial_distance(z_arr_cmb)


# %% [markdown]
# ### Matter Power Spectrum
#
# Let's plot the matter power spectrum, $P_m(k)$, for different redshift slices:

# %%
# Plot matter power spectrum at different redshifts
zs_to_plot = np.array([0.0, 0.5, 1.0])
colors = ["tab:blue", "tab:orange", "tab:green"]

figsize = get_figure_size()
fig, ax = plt.subplots(figsize=figsize)

for z, color in zip(zs_to_plot, colors):
    pk = cosmology.matter_power_spectrum(k_arr, z=z, nonlinear=False)
    ax.plot(k_arr, pk, label=f"z={z:.1f}", c=color)

ax.grid()
ax.legend(loc="upper right")
ax.set(xscale="log", yscale="log", xlabel="$k$ [1/Mpc]", ylabel="$P_m(k)$ [Mpc]$^3$")
fig.tight_layout()


# %% [markdown]
# ### Transfer functions

# %%
tk = cosmology.get_transfer_k(k_arr, TransferFunction.DENSITY_CONTRAST)
tz = cosmology.get_transfer_z(z_arr_late, TransferFunction.DENSITY_CONTRAST)
tkz = cosmology.transfer_function(
    k_arr[:, None],
    z_arr_late[None, :],
    TransferFunction.DENSITY_CONTRAST,
)
norm = 1 / tz[0]
tz *= norm
tk /= norm

d = cosmology.normalized_growth_factor(z_arr_late)

figsize = get_figure_size(1, 2, width=colwidth)
fig, (ax_z, ax_k) = plt.subplots(1, 2, figsize=figsize)

ax_z.plot(z_arr_late, tz, label=r"$\mathcal{T}(z)$", c="k")
ax_z.plot(z_arr_late, d, label=r"$D(z)$", linestyle="--", c="k")
ax_k.plot(k_arr, tk / k_arr**2, label=r"$\mathcal{T}(k)/k^2$", c="k")
ax_k.plot(
    k_arr,
    tkz[:, 0] / k_arr**2,
    label=r"$\mathcal{T}(k,z=0)/k^2$",
    linestyle="--",
    c="k",
)
ax_z.set(xlabel=r"$z$", yscale="log")
ax_k.set(xscale="log", xlabel=r"$k$")
for ax in (ax_z, ax_k):
    ax.grid()
    ax.legend()

fig.tight_layout()


# %% [markdown]
# ## Tracers: Peculiar velocities and galaxy clustering
#
# ### Peculiar velocity surveys
#
# In this section, we load survey data and create tracer instances for each observable.

# %%
print(f"Surveys to process: {surveys}")
print(f"Input directory: {input_dir}")


# %% [markdown]
# ### Window functions
#
# For peculiar velocity tracers, we compute (Eq. 3.9)
#
# $$ W^u(\chi) = Hfa \frac{dn}{d\chi}$$
#
# For galaxy clustering number counts, we compute (Eq. 3.10)
#
# $$ W^g(\chi) = b_g(\chi) \frac{dn}{d\chi}$$
#
# The redshift distribution $dn/d\chi$ is normalized.

# %%
tracers_per_survey = {}

for survey_name in surveys:
    survey = NumberCountsSurvey.from_file(
        survey_name,
        cosmology,
        input_dir=input_dir,
    )

    density_kernel = DensityKernel.from_survey(
        survey,
        bias=make_bias(f"b_{survey_name.lower()}", 1.0),
        z=z_arr_late,
    )
    tracer_g = GalaxyClustering(survey=survey, kernels=[density_kernel])

    tracer_u = PeculiarVelocity(survey=survey, alpha=0.2)
    tracer_u.add_peculiar_velocity_kernel(z=z_arr_late)

    tracers_per_survey[survey_name] = {"u": tracer_u, "g": tracer_g}

    n_galaxies_approx = survey.total_number
    shot_noise_u = tracer_u.shot_noise(cosmology)
    shot_noise_g = tracer_g.shot_noise

    survey_ndigits = len(survey_name)
    strs = [
        survey_name,
        "-" * survey_ndigits,
        f"	Approximate number of galaxies: {n_galaxies_approx:.0f}",
        f"	Survey area (degrees^2): {survey.sky_area_degrees_squared:.0f}",
        f"	Shot noise (peculiar velocity): {shot_noise_u:.2e}",
        f"	Shot noise (galaxy clustering): {shot_noise_g:.2e}",
    ]
    print("\n".join(strs))


# %% [markdown]
# We plot the window functions for the different surveys below. This is similar to Fig. 3 in the paper, except that the peculiar velocity kernels picks up a factor of $Hfa$ (which varies little at low redshifts) and both tracers pick up a jacobian $dz/d\chi = H(z)/c$.

# %%
f = cosmology.normalized_growth_factor(z_arr_late)
plt.plot(z_arr_late, f)
plt.xlabel(r"$z$")
plt.ylabel(r"$D(z)$")
plt.grid()


# %%
survey_colors = {"DESI": "red", "4HS": "blue", "LSST": "green"}

figsize = get_figure_size(width=colwidth)
fig, ax = plt.subplots(figsize=figsize)

hubble_0 = cosmology.hubble_parameter(np.array([0.01]), units="inverse_Mpc")[0]
growth_rate_0 = cosmology.growth_rate(np.array([0.01]))[0]
wu_rescaling_factor = hubble_0 * growth_rate_0

for survey, tracers in tracers_per_survey.items():
    wu = tracers["u"].window_function(cosmology, chi_arr_late)
    wg = tracers["g"].window_function(cosmology, chi_arr_late)

    ax.plot(
        z_arr_late,
        wu / wu_rescaling_factor,
        label=f"{survey} (PV)",
        ls="--",
        c=survey_colors[survey],
    )
    ax.plot(z_arr_late, wg, label=f"{survey} (GC)", ls="-", c=survey_colors[survey])

ax.set(
    xlabel=r"$z$",
    ylabel=r"$W^g(z), \,  W^u(z) / (H_0 f_0)$",
    xscale="linear",
    yscale="linear",
)
ax.legend(loc="upper right")
fig.tight_layout()


# %% [markdown]
# ## Tracers: binary black holes
#
# Binary black holes (BBHs) share the same window function and kernel as galaxies, since in both cases we are counting sources over the survey volume.
#
# For BBHs, we measure luminosity distance $d_L$ instead of redshift, and so we need to convert from
# $\frac{dn}{d d_L}$ to $\frac{dn}{dz}$.
#

# %%
survey_bbh = GWSurvey.from_gwtc_file(
    cosmology,
    n_events=n_events_bbh,
    input_dir=input_dir,
    z_min=zmin_bbh,
    z_max=zmax_bbh,
    n_z=npoints,
)

density_kernel_bbh = DensityKernel.from_survey(
    survey_bbh,
    bias=make_bias("b_bbh", 1.0),
    z=z_arr_bbh,
)
tracer_b = BinaryBlackHoleClustering(
    survey=survey_bbh,
    kernels=[density_kernel_bbh],
    sky_area_uncertainty=sky_area_uncertainty,
)

shot_noise_b = tracer_b.shot_noise
strs = [
    "BBH",
    "---",
    f"	Number of events: {n_events_bbh:.0f}",
    f"	Shot noise: {shot_noise_b:.2e}",
]
print("\n".join(strs))

fig, ax = plt.subplots()
chi_bbh = cosmology.comoving_radial_distance(z_arr_bbh)
ax.semilogx(chi_bbh, tracer_b.window_function(cosmology, chi_bbh))
ax.set(xlabel=r"$\chi \, (\text{Mpc})$", ylabel=r"$W^b(\chi)$")
fig.tight_layout()


# %% [markdown]
# ## Tracers: CMB Lensing
#
# The CMB lensing tracer automatically extracts $z_*$ from CAMB. We use the expression
#
# $$ \Delta^{\kappa}_\ell(k) = - \ell (\ell + 1) \int d\chi \left (\frac{\chi_* - \chi}{\chi \chi_*} \right) \mathcal{T}_{\phi + \Psi}(k, z),$$
#
# where $\phi + \Psi$ is the Weyl potential. The transfer function is obtained directly from CAMB.

# %%
survey_k = CMBLensingSurvey.from_noise_file(
    CMBLensingNoiseData.PLANCK,
    input_dir=input_dir,
)
tracer_k = CMBLensing(
    survey=survey_k,
    z_star=z_star,
    zmin=float(z_arr_cmb[0]),
    npoints=len(z_arr_cmb),
)

noise_spectrum_k = tracer_k.noise_spectrum(np.array([100.0]), cosmology)
print(f"CMB lensing: z_star={z_star:.2f}, Noise(L=100)={noise_spectrum_k[0]:.2e}")

fig, ax = plt.subplots()
ax.semilogx(chi_arr_cmb, tracer_k.window_function(cosmology, chi_arr_cmb))
ax.set(xlabel=r"$\chi \, [\text{Mpc}]$", ylabel=r"$W^\kappa(\chi)$")
fig.tight_layout()


# %% [markdown]
# ## Kernels
#
# The next ingredient is to compute the kernels $\Delta^X_\ell(k)$, which are calculated as
#
# $$ \Delta^X_\ell(k) = \mathcal{T}^X(k) \int_0^\infty d\chi W^X(\chi) \mathcal{T}^X(z) j^{(X)}_\ell (k\chi),$$
#
# where $W^X(\chi)$ is the tracer window function, and $\mathcal{T}^X$ is the (scale or redshift)-dependent part of its transfer function. The derivative order of the spherical Bessel function $j_\ell$ is also kernel-dependent.
#
# ### On the integration method
#
# For both tracers, the integrals only have support where $dn/d\chi$ is non-zero, so the integration range over $\chi$ is actually quite limited. However, computing them with quadrature methods is tricky because of the rapidly oscillating nature of the Bessel function. What we do instead is to interpolate the integrand on a log-spaced grid and use the FFTLog algorithm, which avoids computing the Bessel function entirely by relying on FFTs.
#
# ### On the separability of the transfer function
#
# The integration with FFTLog, as currently implemented in the code, works when the transfer function $\mathcal{T}^X(k, z)$ decouples into $\mathcal{T}^X(k) \mathcal{T}^X(z)$. This is true in linear theory and in the absence of massive neutrinos. In practice, the code gets $\mathcal{T}^X(k, z)$ from CAMB and estimates the marginals as
#
# $$
# \begin{align*}
# \mathcal{T}^X(z_i) &= \sum_j \mathcal{T}^X(k_j, z_i),\\
# \mathcal{T}^X (k_j) &= \frac{1}{\sum_i \mathcal{T}^X(z_i)^2}\sum_i \mathcal{T}^X(k_j, z_i) \mathcal{T}^X(z_i)
# \end{align*}
# $$
#
# These estimators give the correct result when $\mathcal{T}^X(k, z)$ is separable. Notice that the normalization of the two functions is arbitrary and may not be correct, but the normalization of their product - which is ultimately what matters - is indeed correct. In a future fix to the code, we intend to implement the natural choice of setting $\mathcal{T}^X(z = 0) = 1$.


# %%
def compute_observable_kernel(observable) -> np.ndarray:
    if len(observable.kernels) != 1:
        raise ValueError("Notebook kernel plots assume a single-kernel observable.")
    integrator = AngularClIntegrator(
        [observable],
        ells=ells,
        k=k_arr,
        cosmology=cosmology,
        integrator="fftlog",
    )
    kernel = observable.kernels[0]
    return kernel.amplitude() * integrator.kernel_source_terms[:, 0, :]


print("Computing kernels...")
kernels_data = {}

for survey_name, tracers in tracers_per_survey.items():
    print(f"  {survey_name}...")
    kernels_data[survey_name] = {
        "u": compute_observable_kernel(tracers["u"]),
        "g": compute_observable_kernel(tracers["g"]),
    }

print("  BBH...")
kernel_b = compute_observable_kernel(tracer_b)

print("  CMB lensing...")
kernel_k = compute_observable_kernel(tracer_k)

print("Done!")


# %% [markdown]
# ### Visualizing the kernels
#
# In the cells below, we visualize the computed kernels for specific multipoles.

# %%
ell_targets = np.array([600, 800, 900])
ell_targets_indices = np.searchsorted(ells, ell_targets)
colors = ["tab:blue", "tab:orange", "tab:green"]

nrows = len(surveys)
figsize = get_figure_size(nrows, 2, width=colwidth)
fig, axs = plt.subplots(nrows, 2, figsize=figsize)

for i, (survey_name, tracers) in enumerate(tracers_per_survey.items()):
    kernel_vals_u = kernels_data[survey_name]["u"]
    kernel_vals_g = kernels_data[survey_name]["g"]

    for ell, ell_idx, color in zip(ell_targets, ell_targets_indices, colors):
        axs[i, 0].plot(
            k_arr,
            k_arr**2 * kernel_vals_u[ell_idx, :],
            label=rf"$\ell={ell}$",
            c=color,
        )
        axs[i, 1].plot(
            k_arr,
            k_arr**2 * kernel_vals_g[ell_idx, :],
            label=rf"$\ell={ell}$",
            c=color,
        )

    axs[i, 0].set_ylabel(r"$k^2 \Delta^{u}_\ell(k)$")
    axs[i, 1].set_ylabel(r"$k^2 \Delta^{g}_\ell(k)$")
    axs[i, 0].set_title(f"{survey_name} - Peculiar Velocity")
    axs[i, 1].set_title(f"{survey_name} - Galaxy Clustering")

for ax in axs.ravel():
    ax.grid()
    ax.legend(loc="upper left")
    ax.set(xscale="log", yscale="linear", xlabel=r"$k$ [1/Mpc]")

fig.tight_layout()


# %% [markdown]
# Same for BBH and CMB lensing kernels:


# %%
def plot_bk_kernels():
    figsize = get_figure_size(2, 1, width=colwidth)
    fig, (_ax_b, _ax_k) = plt.subplots(2, 1, figsize=figsize)

    for ell, ell_idx, color in zip(ell_targets, ell_targets_indices, colors):
        _ax_b.plot(k_arr, kernel_b[ell_idx, :], label=rf"$\ell={ell}$", c=color)
        _ax_k.plot(k_arr, kernel_k[ell_idx, :], label=rf"$\ell={ell}$", c=color)

    _ax_b.set_ylabel(r"$\Delta^{b}_\ell(k)$")
    _ax_k.set_ylabel(r"$\Delta^{\kappa}_\ell(k)$")

    for ax in (_ax_b, _ax_k):
        ax.grid()
        ax.legend(loc="upper left")
        ax.set(xscale="log", yscale="linear", xlabel=r"$k$ [1/Mpc]")

    fig.tight_layout()


# %%
plot_bk_kernels()


# %% [markdown]
# ## Angular Power Spectra
#
# In this section, we compute the $`C_\ell`$ using both Limber and FFTLog integration.

# %% [markdown]
# ### Limber Approximation
#
# $$C^{ij}_\ell = \int d\chi \, W^i(\chi) W^j (\chi) P_m \left(\chi, \, k= \frac{\ell + 1/2}{\chi} \right)$$


# %%
def run_cl_integrator(observables, method: str):
    integrator = AngularClIntegrator(
        observables=observables,
        cosmology=cosmology,
        ells=ells,
        k=k_arr,
        integrator=method,
    )
    cl_signal = integrator.angular_cl_matrix(include_noise=False)
    return integrator, cl_signal


OBSERVABLE_INDICES = {"u": 0, "g": 1, "b": 2, "k": 3}


def slice_cl_matrix(matrix: np.ndarray, labels: list[str]) -> np.ndarray:
    indices = [OBSERVABLE_INDICES[label] for label in labels]
    return matrix[:, indices][:, :, indices]


def extract_four_tracer_pairs(matrix: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "uu": matrix[:, OBSERVABLE_INDICES["u"], OBSERVABLE_INDICES["u"]],
        "ug": matrix[:, OBSERVABLE_INDICES["u"], OBSERVABLE_INDICES["g"]],
        "ub": matrix[:, OBSERVABLE_INDICES["u"], OBSERVABLE_INDICES["b"]],
        "uk": matrix[:, OBSERVABLE_INDICES["u"], OBSERVABLE_INDICES["k"]],
        "gg": matrix[:, OBSERVABLE_INDICES["g"], OBSERVABLE_INDICES["g"]],
        "gb": matrix[:, OBSERVABLE_INDICES["g"], OBSERVABLE_INDICES["b"]],
        "gk": matrix[:, OBSERVABLE_INDICES["g"], OBSERVABLE_INDICES["k"]],
    }


print("Computing Cls with Limber approximation...")
cls_limber = {}
cl_matrices_limber = {}
cl_matrix_global_limber = None

for survey_name, tracers in tracers_per_survey.items():
    print(f"  {survey_name}...")
    survey_observables = [tracers["u"], tracers["g"], tracer_b, tracer_k]
    _, cl_matrix_limber = run_cl_integrator(survey_observables, method="limber")
    cl_matrices_limber[survey_name] = cl_matrix_limber
    cls_limber[survey_name] = extract_four_tracer_pairs(cl_matrix_limber)
    if cl_matrix_global_limber is None:
        cl_matrix_global_limber = cl_matrix_limber

assert cl_matrix_global_limber is not None
cls_limber["bb"] = cl_matrix_global_limber[
    :, OBSERVABLE_INDICES["b"], OBSERVABLE_INDICES["b"]
]
cls_limber["bk"] = cl_matrix_global_limber[
    :, OBSERVABLE_INDICES["b"], OBSERVABLE_INDICES["k"]
]
cls_limber["kk"] = cl_matrix_global_limber[
    :, OBSERVABLE_INDICES["k"], OBSERVABLE_INDICES["k"]
]

print("Done!")


# %% [markdown]
# ### Non-Limber Calculation
#
# We compute
#
# $$C^{ij}_\ell = 4 \pi \int d \log k \, \Delta^i_\ell(k) \Delta^j_\ell(k) \mathcal{P}(k),$$
#
# where $\mathcal{P}(k)$ is the dimensionless primordial power spectrum.

# %%
print("Computing Cls with non-Limber integration...")
print(
    "Using FFTLog for all non-Limber spectra, including mixed CMB-lensing cross-spectra."
)
cls = {}
gamma_matrices_fftlog = {}
cl_matrix_global_fftlog = None
gamma_matrix_global_fftlog = None

for survey_name, tracers in tracers_per_survey.items():
    print(f"  {survey_name}...")
    tracer_u = tracers["u"]
    tracer_g = tracers["g"]

    integrator_full, cl_matrix_full = run_cl_integrator(
        [tracer_u, tracer_g, tracer_b, tracer_k],
        method="fftlog",
    )
    gamma_matrix_full = integrator_full.angular_cl_matrix(include_noise=True)

    gamma_matrices_fftlog[survey_name] = {
        "ugb": slice_cl_matrix(gamma_matrix_full, ["u", "g", "b"]),
        "uk": slice_cl_matrix(gamma_matrix_full, ["u", "k"]),
        "gk": slice_cl_matrix(gamma_matrix_full, ["g", "k"]),
    }
    cls[survey_name] = extract_four_tracer_pairs(cl_matrix_full)
    if cl_matrix_global_fftlog is None:
        cl_matrix_global_fftlog = cl_matrix_full
        gamma_matrix_global_fftlog = gamma_matrix_full

assert cl_matrix_global_fftlog is not None
assert gamma_matrix_global_fftlog is not None
gamma_matrices_fftlog["global"] = {
    "bb": slice_cl_matrix(gamma_matrix_global_fftlog, ["b"]),
    "bk": slice_cl_matrix(gamma_matrix_global_fftlog, ["b", "k"]),
    "kk": slice_cl_matrix(gamma_matrix_global_fftlog, ["k"]),
}
cls["bb"] = cl_matrix_global_fftlog[:, OBSERVABLE_INDICES["b"], OBSERVABLE_INDICES["b"]]
cls["bk"] = cl_matrix_global_fftlog[:, OBSERVABLE_INDICES["b"], OBSERVABLE_INDICES["k"]]
cls["kk"] = cl_matrix_global_fftlog[:, OBSERVABLE_INDICES["k"], OBSERVABLE_INDICES["k"]]

print("Done!")


# %% [markdown]
# ### BBH damping factor
#
# Unlike galaxies, BBHs are not well localized in the sky. The sky location uncertainty can be modelled in the $`C_\ell`$ by convolving the signal with a Gaussian beam, such that
#
# ```math
# C_\ell \to C_\ell \times \textrm{exp} \left[ - \frac{\ell (\ell + 1)}{\ell_d^2} \right],
# ```
#
# where $\ell_d$ corresponds to the angular scale of the characteristic sky area uncertainty, $\Delta \Omega$:
#
# ```math
# \ell_d = \sqrt{\frac{\pi^{3/2}}{\Delta \Omega}}
# ```


# %%
def multipole_damping_factor(sky_area_deg2: float) -> float:
    """Compute characteristic damping multipole."""
    sky_area_sr = sky_area_deg2 * (np.pi / 180) ** 2
    return np.pi**0.75 / np.sqrt(sky_area_sr)


ell_dampen = multipole_damping_factor(sky_area_uncertainty)
damping_factor = np.exp(-ells * (ells + 1) / ell_dampen**2)
np.testing.assert_allclose(damping_factor, tracer_b.ell_prefactor(ells))

print(f"BBH damping: ell_dampen = {ell_dampen:.1f}")
print(
    "The damping is applied internally through BinaryBlackHoleClustering.ell_prefactor()."
)

fig, ax = plt.subplots()
ax.semilogy(
    ells[:10],
    damping_factor[:10],
    label=rf"$\ell_{{	ext{{dampen}}}} = {ell_dampen:.0f}$",
)
ax.set(xlabel=r"$\ell$", title="BBH localization uncertainty damping factor")
ax.legend()
fig.tight_layout()


# %% [markdown]
# ### Noise power spectra
#
# #### Shot noise
#
# Number counts tracers have a shot noise contribution to the total observed signal due to the finite number of sources sampled from the density field (Poisson noise). The noise is expected to be constant and inversely proportional to the total number of sources:
#
# ```math
# N_\ell = \frac{1}{\bar{n}} = \frac{4 \pi f_{\text{sky}}}{N}
# ```
#
# #### Peculiar velocity noise
#
# We compute the expression given by Eq.(B.3) of the paper:
#
# ```math
# N_\ell = \frac{(\alpha H_0)^2}{\bar{n}} \left ( \int \frac{dn}{d\chi} \chi \right)^2,
# ```
#
# where $\alpha$ is a constant relating how the error in the peculiar velocity field scales with distance.
#
# #### CMB Lensing noise
#
# We use noise curves for different CMB experiments, such as Planck, CMB-S4, and Simons Observatory.


# %%
def compute_noise_spectra(
    ells: np.ndarray,
) -> dict[str, dict[str, np.ndarray] | np.ndarray]:
    noise_spectra = {}

    for survey_name, tracers in tracers_per_survey.items():
        noise_spectra[survey_name] = {
            "u": tracers["u"].noise_spectrum(ells, cosmology),
            "g": tracers["g"].noise_spectrum(ells, cosmology),
        }

    noise_spectra["bb"] = tracer_b.noise_spectrum(ells, cosmology)
    noise_spectra["kk"] = tracer_k.noise_spectrum(ells, cosmology)
    return noise_spectra


noise_spectra = compute_noise_spectra(ells)


# %% [markdown]
# ### Plotting the angular power spectra
#
# In the cells below, we compare Limber (dashed) vs non-Limber (solid) results.

# %%
figsize = get_figure_size(10, 1, width=colwidth)
fig, axes = plt.subplots(10, 1, figsize=figsize)
(ax_uu, ax_ug, ax_ub, ax_uk, ax_gg, ax_gb, ax_gk, ax_bb, ax_bk, ax_kk) = axes

for survey, color in zip(surveys, [survey_colors[s] for s in surveys]):
    cl = cls[survey]
    ax_uu.plot(ells, cl["uu"] * ells**3, label=survey, c=color)
    ax_ug.plot(ells, cl["ug"] * ells**2, label=survey, c=color)
    ax_ub.plot(ells, cl["ub"] * ells**2, label=survey, c=color)
    ax_uk.plot(ells, cl["uk"] * ells**2, label=survey, c=color)
    ax_gg.plot(ells, cl["gg"], label=survey, c=color)
    ax_gb.plot(ells, cl["gb"], label=survey, c=color)
    ax_gk.plot(ells, cl["gk"], label=survey, c=color)

    cl_limber = cls_limber[survey]
    ax_gg.plot(ells, cl_limber["gg"], ls="--", alpha=0.7, c=color)
    ax_gb.plot(ells, cl_limber["gb"], ls="--", alpha=0.7, c=color)
    ax_gk.plot(ells, cl_limber["gk"], ls="--", alpha=0.7, c=color)

    noise_u = noise_spectra[survey]["u"]
    noise_g = noise_spectra[survey]["g"]
    ax_uu.plot(ells, noise_u * ells**3, ls=":", c=color)
    ax_gg.plot(ells, noise_g, ls=":", c=color)

ax_bb.plot(ells, cls["bb"], c="black", label="Full")
ax_bb.plot(ells, cls_limber["bb"], ls="--", alpha=0.7, c="black", label="Limber")
ax_bb.plot(ells, noise_spectra["bb"], ls=":", c="black", label="Noise")

ax_bk.plot(ells, cls["bk"], c="black")
ax_bk.plot(ells, cls_limber["bk"], ls="--", alpha=0.7, c="black")

ax_kk.plot(ells, cls["kk"], c="black")
ax_kk.plot(ells, cls_limber["kk"], ls="--", alpha=0.7, c="black")
ax_kk.plot(ells, noise_spectra["kk"], ls=":", c="black")

ax_uu.set(ylabel=r"$\ell^3 C_\ell^{uu}$", xscale="log", yscale="log")
ax_ug.set(ylabel=r"$\ell^2 C_\ell^{ug}$", xscale="log", yscale="linear")
ax_ub.set(ylabel=r"$\ell^2 C_\ell^{ub}$", xscale="log", yscale="linear")
ax_uk.set(ylabel=r"$\ell^2 C_\ell^{uk}$", xscale="log", yscale="linear")
ax_gg.set(ylabel=r"$C_\ell^{gg}$", xscale="log", yscale="log")
ax_gb.set(ylabel=r"$C_\ell^{gb}$", xscale="log", yscale="linear")
ax_gk.set(ylabel=r"$C_\ell^{gk}$", xscale="log", yscale="linear")
ax_bb.set(ylabel=r"$C_\ell^{bb}$", xscale="log", yscale="log")
ax_bk.set(ylabel=r"$C_\ell^{bk}$", xscale="log", yscale="linear")
ax_kk.set(ylabel=r"$C_\ell^{kk}$", xscale="log", yscale="log", xlabel=r"$\ell$")

ax_uu.legend(loc="upper right")
ax_bb.legend(loc="upper right")

fig.tight_layout()


# %% [markdown]
# ## Covariance and signal-to-noise ratio
#
# In this section, we compute covariances and signal-to-noise ratios for the angular power spectra computed above.
#
# ### Computing covariances
#
# We evaluate the Gaussian covariance from the full signal-plus-noise $C_\ell$ matrix using `cl_matrix_covariance`. For each covariance element $(i, j, i', j')$, the effective sky fraction is the minimum sky fraction among the participating observables.
#

# %%
covs = {}
cls_for_cov = {survey_name: dict(cls[survey_name]) for survey_name in surveys}
cls_for_cov["bb"] = cls["bb"]
cls_for_cov["bk"] = cls["bk"]
cls_for_cov["kk"] = cls["kk"]

for survey_name, tracers in tracers_per_survey.items():
    tracer_u = tracers["u"]
    tracer_g = tracers["g"]

    f_sky_ugb = np.array(
        [tracer_u.f_sky, tracer_g.f_sky, tracer_b.f_sky], dtype=np.float64
    )
    cov_matrix_ugb = cl_matrix_covariance(
        gamma_matrices_fftlog[survey_name]["ugb"],
        ells,
        f_sky_per_observable=f_sky_ugb,
    )

    f_sky_uk = np.array([tracer_u.f_sky, tracer_k.f_sky], dtype=np.float64)
    cov_matrix_uk = cl_matrix_covariance(
        gamma_matrices_fftlog[survey_name]["uk"],
        ells,
        f_sky_per_observable=f_sky_uk,
    )

    f_sky_gk = np.array([tracer_g.f_sky, tracer_k.f_sky], dtype=np.float64)
    cov_matrix_gk = cl_matrix_covariance(
        gamma_matrices_fftlog[survey_name]["gk"],
        ells,
        f_sky_per_observable=f_sky_gk,
    )

    covs[survey_name] = {
        "uu": cov_matrix_ugb[:, 0, 0, 0, 0],
        "ug": cov_matrix_ugb[:, 0, 1, 0, 1],
        "ub": cov_matrix_ugb[:, 0, 2, 0, 2],
        "uk": cov_matrix_uk[:, 0, 1, 0, 1],
        "gg": cov_matrix_ugb[:, 1, 1, 1, 1],
        "gb": cov_matrix_ugb[:, 1, 2, 1, 2],
        "gk": cov_matrix_gk[:, 0, 1, 0, 1],
    }

covs["bb"] = cl_matrix_covariance(
    gamma_matrices_fftlog["global"]["bb"],
    ells,
    f_sky_per_observable=np.array([tracer_b.f_sky], dtype=np.float64),
)[:, 0, 0, 0, 0]
covs["bk"] = cl_matrix_covariance(
    gamma_matrices_fftlog["global"]["bk"],
    ells,
    f_sky_per_observable=np.array([tracer_b.f_sky, tracer_k.f_sky], dtype=np.float64),
)[:, 0, 1, 0, 1]
covs["kk"] = cl_matrix_covariance(
    gamma_matrices_fftlog["global"]["kk"],
    ells,
    f_sky_per_observable=np.array([tracer_k.f_sky], dtype=np.float64),
)[:, 0, 0, 0, 0]


# %% [markdown]
# ### Computing the signal-to-noise ratio
#
# We compute the cumulative SNR as
#
# ```math
# \textrm{SNR}^{ij}_\ell = \left[\sum^{\ell}_{\ell'=1} \frac{(C^{ij}_{\ell'})^2}{\textrm{Cov}^{ij}_{\ell'}} \right]^{1/2}
# ````

# %%
print("Computing SNR...")


def compute_cumulative_snr(cl, cov):
    """Compute cumulative SNR from C_ell and covariance (variance)."""
    sigma = np.sqrt(cov)
    snr = np.zeros_like(cl)
    mask = sigma > 0
    snr[mask] = np.abs(cl[mask]) / sigma[mask]
    return np.sqrt(np.cumsum(snr**2))


figsize = get_figure_size(10, 1, width=colwidth)
fig, axes = plt.subplots(10, 1, figsize=figsize)
(ax_uu, ax_ug, ax_ub, ax_uk, ax_gg, ax_gb, ax_gk, ax_bb, ax_bk, ax_kk) = axes

for survey, color in zip(surveys, [survey_colors[s] for s in surveys]):
    cl = cls_for_cov[survey]
    cov = covs[survey]

    ax_uu.plot(ells, compute_cumulative_snr(cl["uu"], cov["uu"]), label=survey, c=color)
    ax_ug.plot(ells, compute_cumulative_snr(cl["ug"], cov["ug"]), label=survey, c=color)
    ax_ub.plot(ells, compute_cumulative_snr(cl["ub"], cov["ub"]), label=survey, c=color)
    ax_uk.plot(ells, compute_cumulative_snr(cl["uk"], cov["uk"]), label=survey, c=color)
    ax_gg.plot(ells, compute_cumulative_snr(cl["gg"], cov["gg"]), label=survey, c=color)
    ax_gb.plot(ells, compute_cumulative_snr(cl["gb"], cov["gb"]), label=survey, c=color)
    ax_gk.plot(ells, compute_cumulative_snr(cl["gk"], cov["gk"]), label=survey, c=color)

ax_bb.plot(
    ells, compute_cumulative_snr(cls_for_cov["bb"], covs["bb"]), c="black", label="Full"
)
ax_bk.plot(ells, compute_cumulative_snr(cls_for_cov["bk"], covs["bk"]), c="black")
ax_kk.plot(ells, compute_cumulative_snr(cls_for_cov["kk"], covs["kk"]), c="black")

labels = ["uu", "ug", "ub", "uk", "gg", "gb", "gk", "bb", "bk", "kk"]
for ax, label in zip(axes, labels):
    ax.set_ylabel(f"{label} cumulative SNR")
    ax.set_xscale("log")
    ax.set_yscale("log")

ax_kk.set_xlabel(r"$\ell$")
ax_uu.legend(loc="upper left")

fig.tight_layout()

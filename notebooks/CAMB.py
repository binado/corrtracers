# %% [markdown]
# # Multi-tracer angular power spectra

# %%
from pathlib import Path
from typing import Literal, Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import scipy.interpolate
import scipy.special
import camb
import camb.model
from camb.sources import SplinedSourceWindow
import fftloggin
from fftloggin.kernels import SphericalBesselJKernel

from corrtracers.camb import SPEED_OF_LIGHT
from corrtracers.surveys import (
    load_survey_data,
    interpolate_survey_data,
    load_gravitational_wave_data,
)

article_colwidth = 433.62
notebook_colwidth = 8 * 72.27
colwidth = notebook_colwidth
pub_rc = {
    # "figure.figsize": (colwidth, colwidth),
    "text.usetex": False,
    "font.family": "sans-serif",
    "font.size": 14,
    "axes.labelsize": "medium",
    "axes.titlesize": "medium",
    "figure.labelsize": "medium",
    "figure.titlesize": "medium",
    # Make the legend/label fonts a little smaller
    "legend.fontsize": "small",
    "legend.title_fontsize": "small",
    "xtick.labelsize": "small",
    "ytick.labelsize": "small",
}
plt.rcParams.update(**pub_rc)

# %config InlineBackend.figure_format = 'retina'


# %%
def get_figure_size(
    nrows: int = 1,
    ncols: int = 1,
    width: float | Literal["thesis", "beamer"] = "thesis",
    fraction: float = 1,
) -> tuple[float, float]:
    """Calculate figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    nrows : int, optional
        Number of rows in the subplot grid, by default 1.
    ncols : int, optional
        Number of columns in the subplot grid, by default 1.
    width : float or {"thesis", "beamer"}, optional
        The width of the figure. Can be a float in points, or a preset
        string for standard document widths ('thesis' or 'beamer'),
        by default "thesis".
    fraction : float, optional
        The fraction of the `width` that the figure should occupy,
        by default 1.

    Returns
    -------
    tuple[float, float]
        The calculated figure size (width, height) in inches.
    """
    if width == "thesis":
        width_pt = 426.79135
    elif width == "beamer":
        width_pt = 307.28987
    else:
        width_pt = width

    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**0.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (nrows / ncols)
    return fig_width_in, fig_height_in


# %% [markdown]
# ## Notebook configuration

# %%
# Surveys
surveys = ["DESI", "4HS", "LSST"]

# Cosmology arguments
zmin = 1e-3
zmax_surveys = 1
zs = np.array([0, 1, 2])
h = 0.7
kmin = 1e-4
kmax = 100

# Resolution
lmax = 1000
nsparse = 256  # Max redshift array size in CAMB
npoints = 1024
nthreads = 8

# FFTLog parameters
nfftlog = 1024
lowring = True
fftlog_bias = 0.1


# Bias for galaxy clustering
def get_bias(z: np.ndarray) -> np.ndarray:
    """Galaxy bias as a function of redshift."""
    return np.ones_like(z)


# BBH config
bias_bbh = 1
zmin_bbh = 1e-3
zmax_bbh = 3  # enough zero-padding to the right
confidence_area_min = 50
# Characteristic sky area uncertainty in degrees^2
# to compute damping factor for BBH Cls
sky_area_uncertainty = 200

# Plotting config
dpi = 300
figure_format = ".pdf"

input_dir = Path("../inputs")

# Instantiating arrays
k_arr = np.geomspace(kmin, kmax, npoints)
z_arr_late = np.linspace(zmin, zmax_surveys, npoints)
z_arr_late_sparse = np.linspace(zmin, zmax_surveys, nsparse)  # Used for CAMB


# %% [markdown]
# ## Setting up CAMB


# %%
def get_camb_parameters(
    redshifts: np.ndarray,
    kmax: float,
    lmax: int,
    windows: Optional[Sequence[SplinedSourceWindow]] = None,
):
    pars = camb.CAMBparams(
        WantCls=True,
        Want_CMB_lensing=True,
        DoLensing=True,
        want_zstar=True,
        max_l=lmax,
    )
    pars.InitPower.set_params(As=2.145e-9, ns=0.96)
    pars.set_matter_power(redshifts=redshifts, kmax=kmax, nonlinear=False)
    pars.set_cosmology(
        H0=100 * h,
        omch2=0.11662,
        ombh2=0.02352,
        omk=0.0,
        mnu=0.0,
        neutrino_hierarchy="degenerate",
    )
    pars.NonLinear = camb.model.NonLinear_both
    # pars.NonLinearModel.set_params(halofit_version='takahashi')
    if windows is not None:
        pars.SourceWindows = list(windows)

    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_redshift = True
    pars.SourceTerms.counts_lensing = False
    pars.SourceTerms.counts_velocity = True
    pars.SourceTerms.counts_radial = False
    pars.SourceTerms.counts_timedelay = True
    pars.SourceTerms.counts_ISW = True
    pars.SourceTerms.counts_potential = True
    pars.SourceTerms.counts_evolve = False
    pars.SourceTerms.line_phot_dipole = False
    pars.SourceTerms.line_phot_quadrupole = False
    pars.SourceTerms.line_basic = True
    pars.SourceTerms.line_distortions = True
    pars.SourceTerms.line_extra = False
    pars.SourceTerms.line_reionization = False
    pars.SourceTerms.use_21cm_mK = True

    pars.set_accuracy(AccuracyBoost=4)

    return pars


# %%
params = get_camb_parameters(z_arr_late_sparse, kmax=kmax, lmax=lmax)
results = camb.get_results(params)


# %%
def get_camb_quantities(
    params: camb.CAMBparams,
    z_arr: np.ndarray,
    kmax: float,
    results: Optional[camb.CAMBdata] = None,
):
    if results is None:
        results = camb.get_results(params)

    zmin, zmax = z_arr[0], z_arr[-1]
    pk_interp_lin, z_interp, k_interp = camb.get_matter_power_interpolator(
        params,
        nonlinear=False,
        zmin=zmin,
        zmax=zmax,
        kmax=kmax,
        extrap_kmax=kmax,
        nz_step=min(z_arr.shape[0], 256),
        hubble_units=False,
        k_hunit=False,
        return_z_k=True,
    )
    pk_interp_nonlin, z_interp, k_interp = camb.get_matter_power_interpolator(
        params,
        nonlinear=True,
        zmin=zmin,
        zmax=zmax,
        kmax=kmax,
        extrap_kmax=kmax,
        nz_step=min(z_arr.shape[0], 256),
        hubble_units=False,
        k_hunit=False,
        return_z_k=True,
    )
    chi_arr = results.comoving_radial_distance(z_arr)
    hubble_parameter_arr = results.hubble_parameter(z_arr)

    # Create interpolants for D (growth function) and f (growth rate)
    f_sigma_8 = results.get_fsigma8()[::-1]
    sigma_8 = results.get_sigmaR(
        8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=False
    )[::-1]
    growth_function = sigma_8 / sigma_8[0]
    z_arr_internal = params.Transfer.PK_redshifts[::-1]
    growth_function_interp = scipy.interpolate.CubicSpline(
        z_arr_internal, growth_function, extrapolate=False
    )
    growth_rate = f_sigma_8 / sigma_8
    growth_rate_interp = scipy.interpolate.CubicSpline(
        z_arr_internal, growth_rate, extrapolate=False
    )

    derived = results.get_derived_params()
    source_cls = None
    source_cls = results.get_source_cls_dict(lmax=params.max_l, raw_cl=True)
    return {
        "pk_lin": pk_interp_lin,
        "pk_nonlin": pk_interp_nonlin,
        "z": z_interp,
        "k": k_interp,
        "chi_arr": chi_arr,
        "hubble_parameter_arr": hubble_parameter_arr,
        "growth_function_interp": growth_function_interp,
        "growth_rate_interp": growth_rate_interp,
        "source_cls": source_cls,
        **derived,
    }


# %%
quantities = get_camb_quantities(params, z_arr_late, kmax)
quantities

# %% [markdown]
# Plotting the matter power spectrum for different redshift slices:

# %%
zs_to_plot = np.array([z_arr_late[0], z_arr_late[npoints // 2], z_arr_late[-1]])
n_zs = zs_to_plot.shape[0]
colors = ["tab:blue", "tab:orange", "tab:green"]
assert len(colors) >= n_zs, (
    "Not enough colors defined for the number of redshifts to plot."
)

pk_lin_arr = quantities["pk_lin"].P(zs_to_plot, k_arr)
pk_arr = quantities["pk_nonlin"].P(zs_to_plot, k_arr)

figsize = get_figure_size()
fig, ax = plt.subplots(figsize=figsize)
for i, color in enumerate(colors):
    ax.plot(k_arr, pk_lin_arr[i], label=f"z={zs_to_plot[i]:.2f}", c=color)
    ax.plot(k_arr, pk_arr[i], ls="--", c=color)
ax.grid()
ax.legend(loc="upper right")
ax.set(xscale="log", yscale="log", xlabel="$k$ [1/Mpc]", ylabel="$P_m(k)$ [Mpc]$^3$")
fig.tight_layout()

# %% [markdown]
# ## Surveys and tracers

# %%
survey_data_dict = {}
for survey in surveys:
    _, survey_data_dict[survey] = load_survey_data(survey, input_dir)
surveys

# %% [markdown]
# ### Peculiar velocities and galaxy clustering
#
# #### Window functions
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
a_arr_late = 1 / (1 + z_arr_late)
chi_arr_late = results.comoving_radial_distance(z_arr_late)
growth_function = quantities["growth_function_interp"](z_arr_late)
growth_rate = quantities["growth_rate_interp"](z_arr_late)
hubble_parameter = results.h_of_z(z_arr_late)  # Mpc^{-1}


def get_survey_radial_window_functions(
    z: np.ndarray, x: Literal["redshift", "comoving_distance"] = "redshift"
):
    survey_radial_window_functions = {}
    x_arr = results.comoving_radial_distance(z) if x == "comoving_distance" else z
    hubble_parameter = results.h_of_z(z)  # Mpc^{-1}
    growth_rate = quantities["growth_rate_interp"](z)
    for survey, survey_data in survey_data_dict.items():
        dn_dx = interpolate_survey_data(survey_data, z, bc_type="natural")
        if x == "comoving_distance":
            # Multiply by jacobian dz/dchi to convert n(z) to n(chi)
            dn_dx *= hubble_parameter

        dn_dx_norm = np.trapezoid(dn_dx, x=x_arr)
        if dn_dx_norm > 0:
            dn_dx /= dn_dx_norm
        pv_radial_window_function = dn_dx * hubble_parameter * growth_rate / (1 + z)
        gc_radial_window_function = dn_dx * get_bias(z)

        survey_radial_window_functions[survey] = {
            "u": pv_radial_window_function,
            "g": gc_radial_window_function,
        }
    return survey_radial_window_functions


survey_radial_window_functions = get_survey_radial_window_functions(
    z_arr_late, x="comoving_distance"
)

# %% [markdown]
# We plot the window functions for the different surveys below. This is similar to Fig. 3, except that the peculiar velocity kernels picks up a factor of $Hfa$ (which varies little at low redshifts) and both tracers pick up a jacobian $dz/d\chi = H(z)$.

# %%
z_bounds_per_survey = {}

labels = {
    "SDSS": r"$\mathrm{SDSS\,(Howlett\!+\!22):\,}N=34,\!059$",
    "DESI": r"$\mathrm{DESI:\,}N \approx 186,\!000$",
    "4HS": r"$\mathrm{4HS:\,}N \approx 450,\!000$",
    "LSST": r"$\mathrm{LSST+J<19:\,}N \approx 161,\!000$",
    "Reconstruction": r"$\mathrm{Reconstruction}:\,z \leq 0.15$",
}

colors = {"DESI": "red", "4HS": "blue", "LSST": "green"}

figsize = get_figure_size(width=colwidth)
fig, ax = plt.subplots(figsize=figsize)

wu_rescaling_factor = hubble_parameter[0] * growth_rate[0]

for survey, window_functions in survey_radial_window_functions.items():
    ax.plot(
        z_arr_late,
        window_functions["u"] / wu_rescaling_factor,
        label=f"{survey} (PV)",
        ls="--",
        c=colors[survey],
    )
    ax.plot(
        z_arr_late,
        window_functions["g"],
        label=f"{survey} (GC)",
        ls="-",
        c=colors[survey],
    )

ax_kwargs = {
    "xlabel": r"$z$",
    "ylabel": r"$W^g(z), \,  W^u(z) / (H_0 f_0)$",
    "xscale": "linear",
    "yscale": "linear",
}
ax.set(**ax_kwargs)
ax.legend(loc="upper right")
fig.tight_layout()

# %% [markdown]
# #### Kernels
#
# The next ingredient is to compute the kernels $\Delta^u_\ell(k)$ and $\Delta^g_\ell(k)$ defined respectively in Eqs. (3.8) and (3.10):
#
# $$ \Delta^u_\ell(k) = \int_0^{\infty} d\chi W^u(\chi) j'_\ell (k \chi) D(\chi),$$
# $$ \Delta^g_\ell(k) = \int_0^{\infty} d\chi W^g(\chi) j_\ell (k \chi) D(\chi),$$
#
# For both tracers, the integrals only have support where $dn/d\chi$ is non-zero, so the integration range over $\chi$ is actually quite limited. However, computing them with quadrature methods is tricky because of the rapidly oscillating nature of the Bessel function. What we do instead is to interpolate the source terms $S^X(
#   \chi) = W^X(\chi) D(\chi)$ on a log-spaced grid and use the FFTLog algorithm, which avoids computing the Bessel function entirely by relying on FFTs.
#

# %%
ells = np.arange(lmax + 1)
colors = ["tab:blue", "tab:orange", "tab:green"]

nrows = len(surveys)
figsize = get_figure_size(nrows, 2, width=colwidth)
fig, axs = plt.subplots(nrows, 2, figsize=figsize)


def create_fftlog_and_grid(
    chi: np.ndarray,
    ells: np.ndarray,
    n: int,
    bias: npt.ArrayLike,
    lowring: bool,
    derivative: bool = False,
    padding_nfolds: int = 1,
) -> tuple[fftloggin.FFTLog, fftloggin.Grid, np.ndarray]:
    # Starting by computing the geometric center of the chi array
    chi_center = np.sqrt(chi[..., 0] * chi[..., -1])
    # Compute log-spacing for input chi array used in FFTLog
    dlog = np.log(chi[..., -1] / chi[..., 0]) / (n - 1)
    dlog *= padding_nfolds
    # Create log-spaced array
    _i = np.arange(n)
    _ic = (n - 1) / 2
    chi_fftlog = chi_center * np.exp((_i - _ic) * dlog)
    ells_batched = ells.reshape(-1, 1) if ells.ndim == 1 else ells
    # centralize kr around the peak of the Bessel function, kr = ell + 1/2
    kr = ells_batched + 0.5
    kernel = SphericalBesselJKernel(ells_batched)
    if derivative:
        kernel = kernel.derive(1)
    fftlog = fftloggin.FFTLog(kernel, n, dlog, bias, lowring=lowring, kr=kr)
    grid = fftlog.create_grid(r=chi_fftlog)
    # Create masks by comparing log-spaced grid to original array
    mask = (grid.r >= chi[..., 0]) & (grid.r <= chi[..., -1])
    return fftlog, grid, mask[..., ::-1]


def radial_integral(
    fftlog: fftloggin.FFTLog,
    grid: fftloggin.Grid,
    chi: np.ndarray,
    integrand: np.ndarray,
    **kwargs,
) -> tuple[np.ndarray, np.ndarray]:
    extrapolate = kwargs.pop("extrapolate", False)
    integrand_interpolated = scipy.interpolate.CubicSpline(
        chi, integrand, axis=-1, extrapolate=extrapolate, **kwargs
    )(grid.r)
    if not extrapolate:
        integrand_interpolated = np.nan_to_num(integrand_interpolated)
    kernel = fftlog.forward(integrand_interpolated) / grid.k
    return integrand_interpolated, kernel


# Create kernels: Spherical bessel for galaxy clustering,
# spherical bessel derivative for peculiar velocities
fftlog_g, grid_g, mask_g = create_fftlog_and_grid(
    chi_arr_late,
    ells,
    nfftlog,
    bias=fftlog_bias,
    lowring=lowring,
    derivative=False,
    padding_nfolds=2,
)
fftlog_u, grid_u, mask_u = create_fftlog_and_grid(
    chi_arr_late,
    ells,
    nfftlog,
    bias=fftlog_bias,
    lowring=lowring,
    derivative=True,
    padding_nfolds=2,
)

survey_kernels = {}
for i, survey in enumerate(survey_radial_window_functions):
    # Get peculiar velocity kernel
    integrand_u = survey_radial_window_functions[survey]["u"] * growth_function
    integrand_u_fftlog, kernel_u = radial_integral(
        fftlog_u, grid_u, chi_arr_late, integrand_u
    )
    # Peculiar velocities have a k-dependent transfer function T(k)=1/k
    kernel_u /= grid_u.k

    # Get galaxy clustering kernel
    integrand_g = survey_radial_window_functions[survey]["g"] * growth_function
    integrand_g_fftlog, kernel_g = radial_integral(
        fftlog_g, grid_g, chi_arr_late, integrand_g
    )

    survey_kernels[survey] = {
        "u": (grid_u.k[..., mask_u], kernel_u[..., mask_u]),
        "g": (grid_g.k[..., mask_g], kernel_g[..., mask_g]),
    }

    # Plot the interpolated source functions
    axs[i, 0].semilogx(grid_u.r, integrand_u_fftlog, label=survey, color=colors[i])
    axs[i, 1].semilogx(grid_g.r, integrand_g_fftlog, label=survey, color=colors[i])
    axs[i, 0].set(xlabel=r"$\chi \, [\text{Mpc}]$", ylabel=r"$S^u(\chi)$")
    axs[i, 1].set(xlabel=r"$\chi \, [\text{Mpc}]$", ylabel=r"$S^g(\chi)$")
    axs[i, 0].legend()
    axs[i, 1].legend()

fig.suptitle("Interpolated source functions")
fig.tight_layout()

# %% [markdown]
# Note that the $\chi$ array we use extends up to values larger than the particle horizon. These values are padded onto the array in order to minimize aliasing features from the FFTs. We mask them out after the calculation.
#
# In the cells below we plot the kernels for select values of $\ell$:

# %%
ell_targets = np.array([600, 800, 900])
ell_targets_indices = np.searchsorted(ells, ell_targets)

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

nrows = len(surveys)
figsize = get_figure_size(nrows, 2, width=colwidth)
fig, axs = plt.subplots(nrows, 2, figsize=figsize)

for i, (survey, survey_kernel) in enumerate(survey_kernels.items()):
    for j, (ell, ell_index, color) in enumerate(
        zip(ell_targets, ell_targets_indices, colors)
    ):
        k_peak_approx = (ell + 0.5) / results.comoving_radial_distance(
            survey_data_dict[survey]["z"].iloc[-1]
        )
        # print(survey, ell, kernels["u"][j, ...]**2)
        k_u, kernel_u = survey_kernel["u"]
        k_g, kernel_g = survey_kernel["g"]
        k_u = k_u[ell_index, ...]
        k_g = k_g[ell_index, ...]
        axs[i, 0].axvline(k_peak_approx, ls=":", lw=2, c=color)
        axs[i, 1].axvline(k_peak_approx, ls=":", lw=2, c=color)
        axs[i, 0].plot(
            k_u,
            k_u**2 * kernel_u[ell_index, ...],
            label=rf"{survey} $\ell={ell}$",
            c=color,
        )
        axs[i, 1].plot(
            k_g,
            k_g**2 * kernel_g[ell_index, ...],
            label=rf"{survey} $\ell={ell}$",
            c=color,
        )
        axs[i, 0].set_ylabel(r"$k^2 \Delta^{u}_\ell(k)$")
        axs[i, 1].set_ylabel(r"$k^2 \Delta^{g}_\ell(k)$")
        # axs[i, 0].set_xlim([1e-6, kmax])
        # axs[i, 1].set_xlim([1e-6, kmax])

for ax in axs.ravel():
    # ax.set_ylim([1e-15, 1e0])
    ax.grid()
    # ax.legend(loc="upper left")
    ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")

fig.tight_layout()

# %% [markdown]
# We also plot the combinations $\Delta^u_\ell \Delta^u_\ell$ and $\Delta^u_\ell \Delta^g_\ell$, which appear in the integrand when calculating the [angular power spectra](#angular-power-spectra).

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

nrows = len(surveys)
figsize = get_figure_size(nrows, 2, width=colwidth)
fig, axs = plt.subplots(nrows, 2, figsize=figsize)

for i, (survey, kernels) in enumerate(survey_kernels.items()):
    for j, (ell, ell_index, color) in enumerate(
        zip(ell_targets, ell_targets_indices, colors)
    ):
        k_u, kernel_u = survey_kernel["u"]
        k_g, kernel_g = kernels["g"]
        k_u = k_u[ell_index, ...]
        k_g = k_g[ell_index, ...]
        y_pv = (k_u * kernel_u[ell_index, ...]) ** 2 * ell**3
        y_gc = k_g**2 * kernel_g[ell_index, ...] * kernel_g[ell_index, ...] * ell**2

        # Clip lower values for log-plots
        y_pv_max = y_pv.max()
        y_pv = np.clip(y_pv, y_pv_max / 10**num_dex, a_max=None)
        y_gc_max = y_gc.max()
        y_gc = np.clip(y_gc, y_gc_max / 10**num_dex, a_max=None)
        k_peak_approx = (ell + 0.5) / results.comoving_radial_distance(
            survey_data_dict[survey]["z"].iloc[-1]
        )

        axs[i, 0].axvline(k_peak_approx, ls=":", lw=2, c=color)
        axs[i, 1].axvline(k_peak_approx, ls=":", lw=2, c=color)
        axs[i, 0].plot(k_u, y_pv, label=rf"{survey} $\ell={ell}$", c=color)
        axs[i, 1].plot(k_g, y_gc, label=rf"{survey} $\ell={ell}$", c=color)
        axs[i, 0].set_ylabel(r"$\ell^3 k^2 \Delta^{uu}_\ell(k)^2$")
        axs[i, 1].set_ylabel(r"$\ell^2 k^2 \Delta^{ug}_\ell(k)^2$")
        # axs[i, 0].set_xlim([1e-3, kmax])
        # axs[i, 1].set_xlim([1e-3, kmax])

for ax in axs.ravel():
    ax.grid()
    # ax.legend(loc="upper left")
    ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")

fig.tight_layout()


# %% [markdown]
# ### Binary black holes
#
# #### Window function


# %%
def get_bbh_window_function(
    z: np.ndarray, params: camb.CAMBparams, bias_bbh: npt.ArrayLike
):
    background = camb.get_background(params)
    chi = background.comoving_radial_distance(z)
    dl = chi * (1 + z)
    dl_bbh, nz_dl_bbh = load_gravitational_wave_data()
    nz_dl_interpolated = scipy.interpolate.CubicSpline(dl_bbh, nz_dl_bbh)(dl)
    ddl_dchi = 1 + z
    nz_chi = nz_dl_interpolated * ddl_dchi
    bias_bbh = np.asarray(bias_bbh)
    nz_norm = np.trapezoid(nz_chi, chi)
    if nz_norm > 0:
        nz_chi /= nz_norm
    return chi, bias_bbh * nz_chi


# We create new arrays with an extended zmax
z_arr_bbh = np.linspace(zmin_bbh, zmax_bbh, npoints)
z_arr_bbh_sparse = np.linspace(zmin_bbh, zmax_bbh, nsparse)  # Used for CAMB
params_bbh = get_camb_parameters(z_arr_bbh_sparse, kmax, lmax)
chi_arr_bbh, bbh_window_function = get_bbh_window_function(
    z_arr_bbh, params_bbh, bias_bbh
)

fig, ax = plt.subplots()
ax.semilogx(chi_arr_bbh, bbh_window_function)
ax.set(xlabel=r"$\chi \, (\text{Mpc})$", ylabel=r"$W^b(\chi)$")
fig.tight_layout()

# %% [markdown]
# #### Kernel
#
# We compute the BBH kernel $\Delta^b_\ell(k)$ next,
#
# $$ \Delta^b_\ell(k) = \int_0^{\infty} d\chi W^b(\chi) j_\ell (k \chi) D(\chi),$$
#
# and plot the interpolated source function $S^b(\chi)=W^b(\chi)D(\chi)$.

# %%
fftlog_b, grid_b, mask_b = create_fftlog_and_grid(
    chi_arr_bbh,
    ells,
    nfftlog,
    bias=fftlog_bias,
    lowring=lowring,
    derivative=False,
    padding_nfolds=2,
)

quantities_camb_bbh = get_camb_quantities(params_bbh, z_arr_bbh, kmax)
growth_function_bbh = quantities_camb_bbh["growth_function_interp"](z_arr_bbh)
integrand_b = bbh_window_function * growth_function_bbh
integrand_b_fftlog, kernel_b = radial_integral(
    fftlog_b, grid_b, chi_arr_bbh, integrand_b
)

kernels = {"b": (grid_b.k[..., mask_b], kernel_b[..., mask_b])}

fig, ax = plt.subplots()
ax.semilogx(grid_b.r, integrand_b_fftlog)
ax.set(xlabel=r"$\chi \, [\text{Mpc}]$", ylabel=r"$S^b(\chi)$")
fig.tight_layout()

# %% [markdown]
# Note that the $\chi$ array we use extends up to values larger than the particle horizon. These values are padded onto the array in order to minimize aliasing features from the FFTs. We mask them out after the calculation.
#
# In the following cells, we plot the kernels for a particular choice of $\ell$.

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

figsize = get_figure_size(1, 1, width=colwidth)
fig, ax = plt.subplots(figsize=figsize)

k_b_plot, kernel_b_plot = kernels["b"]
for j, (ell, ell_index, color) in enumerate(
    zip(ell_targets, ell_targets_indices, colors)
):
    # print(survey, ell, kernels["u"][j, ...]**2)
    ax.plot(
        k_b_plot[ell_index, ...],
        k_b_plot[ell_index, ...] ** 2 * kernel_b_plot[ell_index, ...],
        label=rf"$\ell={ell}$",
        c=color,
    )
    # axs[i, 0].set_xlim([1e-6, kmax])
    # axs[i, 1].set_xlim([1e-6, kmax])

ax.grid()
ax.legend(loc="upper left")
ax.set_ylabel(r"$k^2 \Delta^{b}_\ell(k)$")
ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")
fig.tight_layout()

# %% [markdown]
# We plot $\ell^2 k^2 \Delta^{bb}_\ell(k)$ next:

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

figsize = get_figure_size(1, 1, width=colwidth)
fig, ax = plt.subplots(figsize=figsize)

k_b_plot, kernel_b_plot = kernels["b"]
for j, (ell, ell_index, color) in enumerate(
    zip(ell_targets, ell_targets_indices, colors)
):
    # print(survey, ell, kernels["u"][j, ...]**2)
    ax.plot(
        k_b_plot[ell_index, ...],
        ell**2 * k_b_plot[ell_index, ...] ** 2 * kernel_b_plot[ell_index, ...] ** 2,
        label=rf"$\ell={ell}$",
        c=color,
    )
    # axs[i, 0].set_xlim([1e-6, kmax])
    # axs[i, 1].set_xlim([1e-6, kmax])

ax.grid()
ax.legend(loc="upper left")
ax.set_ylabel(r"$\ell^2 k^2 \Delta^{bb}_\ell(k)$")
ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")
fig.tight_layout()


# %% [markdown]
# #### Damping factor


# %%
def multipole_damping_factor_from_sky_area_uncertainty(
    sky_area_uncertainty: float, degrees: bool = False
):
    if degrees:
        sky_area_uncertainty *= (np.pi / 180) ** 2

    return np.pi**0.75 / np.sqrt(sky_area_uncertainty)


ell_dampen_bbh = multipole_damping_factor_from_sky_area_uncertainty(
    sky_area_uncertainty, degrees=True
)
cls_bbh_damping_factor = np.exp(-ells * (ells + 1) / ell_dampen_bbh**2)
figsize = get_figure_size(1, 1, width=colwidth)
fig, ax = plt.subplots(figsize=figsize)
ax.semilogy(
    ells[:10],
    cls_bbh_damping_factor[:10],
    label=rf"$\ell_{{\text{{dampen}}}} = {ell_dampen_bbh:.0f}$",
)
ax.set(xlabel=r"$\ell$", title="BBH localization uncertainty damping factor")
ax.legend()
fig.tight_layout()


# %% [markdown]
# ### CMB Lensing

# %% [markdown]
# #### Window function
#
# The window function for the lensing convergence of the CMB is given by
#
# $$
# W^\kappa(\chi) = \frac{3}{2c}\Omega_m H_0^2 \chi \frac{1 + z}{H(\chi)}\left(\frac{\chi_* - \chi}{\chi_*} \right),
# $$
#
# where $\chi_*$ is the comoving radial distance to the surface of last scattering.


# %%
def get_cmb_lensing_quantities(
    params: camb.CAMBparams,
    results: camb.CAMBdata,
    n: int,
    zmin: float,
    kmax: float,
    lmax: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    derived = results.get_derived_params()
    z_star = derived["zstar"]
    z_arr_cmb_lensing = np.geomspace(zmin, z_star, n)
    z_arr_cmb_lensing_sparse = np.geomspace(zmin, z_star, 256)
    chi_arr_cmb_lensing = results.comoving_radial_distance(z_arr_cmb_lensing)
    chi_star = chi_arr_cmb_lensing[-1]
    hubble_parameter_array = results.hubble_parameter(z_arr_cmb_lensing)
    h = params.H0 / 100
    omega_m = (params.ombh2 + params.omch2) / h**2  # Matter density parameter at z=0
    const = 1.5 * omega_m * (params.H0**2) / SPEED_OF_LIGHT
    w_k = (
        const
        * (1 + z_arr_cmb_lensing)
        / hubble_parameter_array
        * chi_arr_cmb_lensing
        * (chi_star - chi_arr_cmb_lensing)
        / chi_star
    )

    # Re-run CAMB to get growth function properly sampled until z_star
    params_cmb_lensing = get_camb_parameters(z_arr_cmb_lensing_sparse, kmax, lmax)
    _results = camb.get_results(params_cmb_lensing)
    quantities_cmb_lensing = get_camb_quantities(
        params_cmb_lensing, z_arr_cmb_lensing, kmax, _results
    )
    growth_function = quantities_cmb_lensing["growth_function_interp"](
        z_arr_cmb_lensing
    )
    source_function = w_k * growth_function
    cls_kk_camb = quantities_cmb_lensing["source_cls"]["PxP"]
    return chi_arr_cmb_lensing, w_k, source_function, cls_kk_camb


chi_arr_cmb_lensing, window_function_k, source_function_k, cls_kk_camb = (
    get_cmb_lensing_quantities(params, results, npoints, zmin, kmax, lmax)
)

# %%
fftlog_k, grid_k, mask_k = create_fftlog_and_grid(
    chi_arr_cmb_lensing,
    ells,
    nfftlog,
    bias=fftlog_bias,
    lowring=lowring,
    derivative=False,
    padding_nfolds=2,
)
integrand_k_fftlog, kernel_k = radial_integral(
    fftlog_k, grid_k, chi_arr_cmb_lensing, source_function_k
)
kernels["k"] = (grid_k.k[..., mask_k], kernel_k[..., mask_k])

fig, ax = plt.subplots()
ax.semilogx(grid_k.r, integrand_k_fftlog)
ax.set(xlabel=r"$\chi \, [\text{Mpc}]$", ylabel=r"$S^\kappa(\chi)$")
fig.tight_layout()

# %% [markdown]
# #### Kernel

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

fig, ax = plt.subplots()

k_k_plot, kernel_k_plot = kernels["k"]
for j, (ell, ell_index, color) in enumerate(
    zip(ell_targets, ell_targets_indices, colors)
):
    # print(survey, ell, kernels["u"][j, ...]**2)
    ax.plot(
        k_k_plot[ell_index, ...],
        kernel_k_plot[ell_index, ...] * k_k_plot[ell_index, ...],
        label=rf"$\ell={ell}$",
        c=color,
    )
    # axs[i, 0].set_xlim([1e-6, kmax])
    # axs[i, 1].set_xlim([1e-6, kmax])

ax.grid()
ax.legend(loc="upper right")
ax.set_ylabel(r"$k \Delta^{k}_\ell(k)$")
ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")
fig.tight_layout()


# %% [markdown]
# ## Angular power spectra
#
# The angular power spectra between the tracers $X$ and $Y$ is computed as
#
# $$
# \begin{align*}
# C^{XY}_\ell &= 4\pi\int_0^{\infty} d\ln k \Delta^X_\ell(k) \Delta^Y_\ell (k) \mathcal{P}_{\mathcal{R}}(k), \\
# &= 4 \pi \int_0^{\infty} d\ln k \hat{\Delta}^X_\ell(k) \hat{\Delta}^Y_\ell(k)
# \mathcal{T}^X(k)\mathcal{T}^Y(k)D(a=1)^2\mathcal{P}_{\mathcal{R}}(k), \\
# &= \frac{2}{\pi} \int_0^{\infty} d k \, k^2 \hat{\Delta}^X_\ell(k) \hat{\Delta}^Y_\ell(k)
# P_m(z=0, k).
# \end{align*}
# $$
#
# where $P_m(z=0, k)$ is the present-day matter power spectrum.
#
# ### The Limber approximation
#
# $$
# C^{ij}_\ell = \int d\chi \, W^i(\chi) W^j (\chi) P_m \left(\chi, \, k= \frac{\ell + 1/2}{\chi} \right)
# $$


# %%
def compute_cls_limber(
    source_functions: dict[str, np.ndarray],
    ells: np.ndarray,
    chi_arr: np.ndarray,
    pk_interp,
):
    """
    Compute angular power spectra using the Limber approximation.

    The Limber approximation gives:
    C^{ij}_ℓ = ∫ dχ W^i(χ) W^j(χ) P_m(z(χ), k=(ℓ+0.5)/χ)

    Parameters
    ----------
    source_functions : dict[str, np.ndarray]
        Dictionary mapping tracer labels to their source functions W(χ).
        Each source function should be sampled at chi_arr.
    ells : np.ndarray
        Array of multipole moments.
    chi_arr : np.ndarray
        Array of comoving distances in Mpc.
    pk_interp : callable
        Matter power spectrum interpolator. Should accept (z, k) and return P_m(z, k).

    Returns
    -------
    dict
        Dictionary mapping tracer pairs (e.g., "uu", "ug") to arrays of C_ℓ values.
    """
    cls_dict = {}

    # Get redshift array from chi array using CAMB results
    # Assuming 'results' is available in the notebook scope
    z_arr = np.array(
        [results.redshift_at_comoving_radial_distance(chi) for chi in chi_arr]
    )

    # Get list of tracer labels
    tracer_labels = list(source_functions.keys())

    # Loop over ells
    for i_ell, ell in enumerate(ells):
        computed_cls = set()

        # Compute k(χ) = (ℓ + 0.5) / χ for this ell
        k_limber = (ell + 0.5) / chi_arr

        # Get P_m(z, k) at each chi point
        pk_arr = np.array([pk_interp.P(z, k_limber[i]) for i, z in enumerate(z_arr)])

        # Loop over tracer pairs
        for i, tracer_label_i in enumerate(tracer_labels):
            w_i = source_functions[tracer_label_i]

            for j, tracer_label_j in enumerate(tracer_labels):
                if j < i:
                    # Avoid repeated combinations
                    continue

                w_j = source_functions[tracer_label_j]

                # Check if already computed
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue

                # Compute C_ℓ using Limber approximation
                integrand = w_i * w_j * pk_arr / chi_arr**2
                cls_ij = np.trapezoid(integrand, x=chi_arr)

                cls_dict.setdefault(cl_key, []).append(cls_ij)
                computed_cls.add(cl_key)

    return cls_dict


# %%
# Compute Cls using Limber approximation
_pk_lin_interp = results.get_matter_power_interpolator(
    nonlinear=False, k_hunit=False, hubble_units=False
)
_pk_lin_z0 = _pk_lin_interp.P(0, k_arr)
cls_per_survey_limber = {}

# Prepare source functions for each tracer
# For surveys (u and g tracers), source functions are S(chi) = W(chi) * D(chi)
source_functions_per_survey = {}
for survey in survey_radial_window_functions:
    source_functions_per_survey[survey] = {
        "u": survey_radial_window_functions[survey]["u"],  # * growth_function,
        "g": survey_radial_window_functions[survey]["g"],  # * growth_function,
    }

# BBH source function: S^b(chi) = W^b(chi) * D(chi)
# Need to interpolate to chi_arr_late grid
source_function_b = scipy.interpolate.CubicSpline(
    # chi_arr_bbh, bbh_window_function * growth_function_bbh, extrapolate=False
    chi_arr_bbh,
    bbh_window_function,
    extrapolate=False,
)(chi_arr_late)
source_function_b = np.nan_to_num(source_function_b)

# CMB lensing source function: already computed as source_function_k
# Need to interpolate to chi_arr_late grid
source_function_k_interp = scipy.interpolate.CubicSpline(
    chi_arr_cmb_lensing, window_function_k, extrapolate=False
)(chi_arr_late)
source_function_k_interp = np.nan_to_num(source_function_k_interp)

# Compute Limber Cls for each survey
for survey in survey_kernels.keys():
    # Create source functions dictionary for this survey
    source_functions = {
        "u": source_functions_per_survey[survey]["u"],
        "g": source_functions_per_survey[survey]["g"],
        "b": source_function_b,
        "k": source_function_k_interp,
    }

    # Compute Limber Cls
    cls_per_survey_limber[survey] = compute_cls_limber(
        source_functions, ells, chi_arr_late, _pk_lin_interp
    )

# %% [markdown]
# ### The non-Limber calculation

# %%
TWO_OVER_PI = 2 / np.pi


def compute_cls(
    tracers: list[tuple[str, np.ndarray, np.ndarray]],
    ells: np.ndarray,
    k: np.ndarray,
    pk_lin: np.ndarray,
):
    cls_dict = {}
    # We have to do some 1D interpolation, so we loop over ells. This is still quite fast
    for i_ell, _ in enumerate(ells):
        computed_cls = set()
        for i, tracer_i in enumerate(tracers):
            tracer_label_i, k_i, kernel_i = tracer_i
            # In FFTLog, each k array is different for a given ell, so we must interpolate separately
            interp_i = scipy.interpolate.CubicSpline(
                k_i[i_ell, ...], kernel_i[i_ell, ...], extrapolate=False
            )
            kernel_i_ell = interp_i(k_arr)
            kernel_i_ell = np.nan_to_num(kernel_i_ell)
            for j, tracer_j in enumerate(tracers):
                if j < i:
                    # Avoid repeated combinations
                    continue

                tracer_label_j, k_j, kernel_j = tracer_j
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue
                interp_j = scipy.interpolate.CubicSpline(
                    k_j[i_ell, ...], kernel_j[i_ell, ...], extrapolate=False
                )
                kernel_j_ell = interp_j(k_arr)
                kernel_j_ell = np.nan_to_num(kernel_j_ell)

                cls_ij = TWO_OVER_PI * np.trapezoid(
                    kernel_i_ell * kernel_j_ell * pk_lin * k**2, x=k, axis=-1
                )

                cls_dict.setdefault(f"{tracer_label_i}{tracer_label_j}", []).append(
                    cls_ij
                )
                computed_cls.add(cl_key)

    return cls_dict


cls_per_survey = {}
tracer_b = ("b", *kernels["b"])
tracer_k = ("k", *kernels["k"])
for survey, kernel in survey_kernels.items():
    survey_tracer_u = ("u", *kernel["u"])
    survey_tracer_g = ("g", *kernel["g"])
    tracers = [survey_tracer_u, survey_tracer_g, tracer_b, tracer_k]
    cls_per_survey[survey] = compute_cls(tracers, ells, k_arr, _pk_lin_z0)

# %%
figsize = get_figure_size(10, 1, width=colwidth)
fig, (ax_uu, ax_ug, ax_ub, ax_uk, ax_gg, ax_gb, ax_gk, ax_bb, ax_bk, ax_kk) = (
    plt.subplots(10, 1, figsize=figsize)
)

# Define survey colors
survey_colors = {"DESI": "red", "4HS": "blue", "LSST": "green"}

cls_bbh_damping_factor = 1
# Plot full calculation (solid lines)
for survey, color in zip(surveys, [survey_colors[s] for s in surveys]):
    cl = cls_per_survey[survey]
    ax_uu.plot(ells, cl["uu"] * ells**3, label=survey, c=color)
    ax_ug.plot(ells, cl["ug"] * ells**2, label=survey, c=color)
    ax_ub.plot(ells, cl["ub"] * ells**2 * cls_bbh_damping_factor, label=survey, c=color)
    ax_uk.plot(ells, cl["uk"] * ells**2, label=survey, c=color)
    ax_gg.plot(ells, cl["gg"], label=survey, c=color)
    ax_gb.plot(ells, cl["gb"] * cls_bbh_damping_factor, label=survey, c=color)
    ax_gk.plot(ells, cl["gk"], label=survey, c=color)
    ax_bb.plot(ells, cl["bb"] * cls_bbh_damping_factor**2, c=color)
    ax_bk.plot(ells, cl["bk"] * cls_bbh_damping_factor, label=survey, c=color)
    ax_kk.plot(ells, cl["kk"], label=survey, c=color)
    # ax_kk.plot(ells, ells**2 * (ells+1)**2 * cls_kk_camb, ls="--", c="black", label="CAMB")

# Plot Limber approximation (dashed lines, same colors)
for survey, color in zip(surveys, [survey_colors[s] for s in surveys]):
    cl_limber = cls_per_survey_limber[survey]
    ax_uu.plot(ells, np.array(cl_limber["uu"]) * ells**3, ls="--", alpha=0.7, c=color)
    ax_ug.plot(ells, np.array(cl_limber["ug"]) * ells**2, ls="--", alpha=0.7, c=color)
    ax_ub.plot(
        ells,
        np.array(cl_limber["ub"]) * ells**2 * cls_bbh_damping_factor,
        ls="--",
        alpha=0.7,
        c=color,
    )
    ax_uk.plot(ells, np.array(cl_limber["uk"]) * ells**2, ls="--", alpha=0.7, c=color)
    ax_gg.plot(ells, np.array(cl_limber["gg"]), ls="--", alpha=0.7, c=color)
    ax_gb.plot(
        ells,
        np.array(cl_limber["gb"]) * cls_bbh_damping_factor,
        ls="--",
        alpha=0.7,
        c=color,
    )
    ax_gk.plot(ells, np.array(cl_limber["gk"]), ls="--", alpha=0.7, c=color)
    ax_bb.plot(
        ells,
        np.array(cl_limber["bb"]) * cls_bbh_damping_factor**2,
        ls="--",
        alpha=0.7,
        c=color,
    )
    ax_bk.plot(
        ells,
        np.array(cl_limber["bk"]) * cls_bbh_damping_factor,
        ls="--",
        alpha=0.7,
        c=color,
    )
    ax_kk.plot(ells, np.array(cl_limber["kk"]), ls="--", alpha=0.7, c=color)

ax_uu.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{uu}$", xscale="log", yscale="log")
ax_ug.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{ug}$", xscale="log", yscale="linear")
ax_ub.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{ub}$", xscale="log", yscale="linear")
ax_uk.set(
    xlabel=r"$\ell$", ylabel=r"$\ell^2 C_\ell^{uk}$", xscale="log", yscale="linear"
)
ax_gg.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{gg}$", xscale="log", yscale="log")
ax_gb.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{gb}$", xscale="log", yscale="linear")
ax_gk.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{gk}$", xscale="log", yscale="linear")
ax_bb.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{bb}$", xscale="log", yscale="log")
ax_bk.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{bk}$", xscale="log", yscale="linear")
ax_kk.set(xlabel=r"$\ell$", ylabel=r"$C_\ell^{kk}$", xscale="log", yscale="log")
ax_uu.legend(loc="upper right")

fig.tight_layout()

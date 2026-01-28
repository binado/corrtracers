# %% [markdown]
# ## Analyzing power spectra results
#
# This notebook expect the paths to an `.hdf5` file with the tracer kernels $\Delta^X_\ell(k)$ and an `.hdf5` file with their auto and cross angular power spectra $C_\ell^{XY}$.
#
# Make sure that you have run the scripts
# - `compute_kernels`
# - `compute_angular_power_spectra`
#
# which are installed to your python path when you install the package (see further instructions in the package [README](../README.md)).

# %%
from pathlib import Path
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from corrtracers.io import load_dict_from_hdf5
from corrtracers.config import Config
from corrtracers.tracers import TracerDataset, TracerType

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


# %%
# Surveys
surveys = ["DESI", "4HS", "LSST"]

# Cosmology arguments
zmin = 1e-3
zmax_surveys = 0.5
zs = np.array([0, 1, 2])
h = 0.7
kmax = 2

# Resolution
lmax = 1000
nsparse = 256  # Max redshift array size in CAMB
npoints = 4096
nthreads = 8

# Plotting config
dpi = 300
figure_format = ".pdf"

input_dir = Path("../inputs")
input_file = "../cls_ccl_nolimber.hdf5"
kernel_file = "../kernels_test_simpson_k=10.hdf5"


# %%
def load_tracer_datasets(root: dict) -> list[TracerDataset]:
    datasets: list[TracerDataset] = []
    for key, value in root.items():
        args = key.split("_")
        if len(args) == 2:
            tracer_type, survey = args
        else:
            tracer_type = args[0]
            survey = None
        try:
            tracer_type = TracerType(tracer_type)
        except ValueError:
            continue
        datasets.append(TracerDataset(tracer_type=tracer_type, survey=survey, **value))
    return datasets


# Helper class for easier iteration over datasets
@dataclass
class Dataset:
    label: str
    tracer: str
    data: npt.NDArray
    survey: str | None = None

    def __str__(self):
        plural = "s" if len(self.tracer) > 1 else ""
        tracers_split = ",".join(self.tracer)
        attrs = [
            f"{self.label.capitalize()} for tracer{plural} {tracers_split}",
            f"\tData shape: {self.data.shape}",
        ]
        if self.survey is not None:
            attrs.append(f"\tSurvey = {self.survey}")
        return "\n".join(attrs)

    @property
    def survey_label(self) -> str:
        return self.survey if self.survey is not None else ""


def flatten_dict(
    root: dict, flattened: list[Dataset], label: str, survey: str | None = None
) -> None:
    """Convert a nested dictionary of numpy arrays into a list of Dataset objects."""
    for key, value in root.items():
        if isinstance(value, dict):
            flatten_dict(value, flattened, label, survey=key)
        elif isinstance(value, np.ndarray):
            flattened.append(Dataset(label, key, value, survey=survey))


# %% [markdown]
# Reading the result file:

# %%
cls_run_data = load_dict_from_hdf5(input_file)
cls_run_data.keys()

# %%
config = Config.from_json(cls_run_data["config"])
config._config

# %%
cls_dict = cls_run_data["angular_power_spectra"]
cls_datasets: list[Dataset] = []
flatten_dict(cls_dict, cls_datasets, label="angular power spectra")
for cls_dataset in cls_datasets:
    print(cls_dataset)

# %% [markdown]
# ### Kernels
#
# The next ingredient is to compute the kernels $\Delta^u_\ell(k)$ and $\Delta^g_\ell(k)$ defined respectively in Eqs. (3.8) and (3.10):
#
# $$ \Delta^u_\ell(k) = \int_0^{\infty} d\chi W^u(k) j'_\ell (k \chi) D(\chi),$$
# $$ \Delta^g_\ell(k) = \int_0^{\infty} d\chi W^g(k) j_\ell (k \chi) D(\chi),$$
#
# For both tracers, the integrals only have support where $dn/d\chi$ is non-zero, so the integration range over $\chi$ is actually quite limited.

# %%
kernel_run_data = load_dict_from_hdf5(kernel_file)
assert isinstance(kernel_run_data, dict)
kernel_datasets = load_tracer_datasets(kernel_run_data)
# k_arr = kernel_run_data["k"]
# kernels_ells = kernel_run_data["ells"]
# kernels = kernel_run_data["kernels"]

# kernel_datasets: list[Dataset] = []
# flatten_dict(kernels, kernel_datasets, label="kernel")
for dataset in kernel_datasets:
    print(dataset)

# %%
nrows = len(TracerType)
figsize = get_figure_size(nrows, 1, width=colwidth)
fig, axs = plt.subplots(nrows, 1, figsize=figsize)

tracer_labels = [tracer.value for tracer in TracerType]
for kernel_dataset in kernel_datasets:
    ax = axs[0]
    for i, tracer_type in enumerate(TracerType):
        if tracer_type == kernel_dataset.tracer_type:
            ax = axs[i]
            break

    label = kernel_dataset.survey
    if kernel_dataset.radial_window_function is None:
        print(f"Kernel for {kernel_dataset} is not computed")
        continue

    chi = kernel_dataset.chi
    y = kernel_dataset.radial_window_function
    ax.plot(chi, y, label=label)
    ylabel = rf"$W^{{{kernel_dataset.tracer_type.value}}}(k)$"
    ax.set(xlabel=r"$\chi \, \rm [Mpc]$", ylabel=ylabel, xscale="log", yscale="linear")
    ax.grid()
    ax.legend(loc="best")

fig.tight_layout()

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 5

nrows = len(kernel_datasets)
figsize = get_figure_size(nrows, 1, width=colwidth)
fig, axs = plt.subplots(nrows, 1, figsize=figsize)

prefactors_per_tracer = {
    "u": {"ell": 1.5, "k": 1},
    "g": {"ell": 0, "k": 1},
    "b": {"ell": 0, "k": 1},
    "k": {"ell": 0.5, "k": 1},
}


def get_prefactor_label(symbol: str, exponent: float) -> str:
    if exponent == 0:
        return ""
    elif exponent == 1:
        return symbol
    else:
        return rf"{symbol}^{{{exponent}}}"


for i, (kernel_dataset, ax) in enumerate(zip(kernel_datasets, axs)):
    for j, ell in enumerate(kernel_dataset.ells):
        label = rf"{kernel_dataset.survey or ''} $\ell={ell}$"
        if kernel_dataset.kernel is None:
            print(f"Kernel for {kernel_dataset} is not computed")
            continue

        k = kernel_dataset.k
        k_exp = prefactors_per_tracer[kernel_dataset.tracer_type.value]["k"]
        ell_exp = prefactors_per_tracer[kernel_dataset.tracer_type.value]["ell"]
        y = kernel_dataset.kernel[j, ...] * k**k_exp * ell**ell_exp
        ax.plot(k, y, label=label)
        k_prefactor_label = get_prefactor_label("k", k_exp)
        ell_prefactor_label = get_prefactor_label(r"\ell", ell_exp)
        ylabel = rf"${k_prefactor_label}{ell_prefactor_label}\Delta^{{{kernel_dataset.tracer_type.value}}}_\ell (k)$"
        ax.set(
            xlabel=r"$k \, \rm [1/Mpc]$", ylabel=ylabel, xscale="log", yscale="linear"
        )
        ax.grid()
        ax.legend(loc="best")

fig.tight_layout()

# %% [markdown]
# In the cell below, we plot the products $k^2 \Delta^u_\ell(k)^2$ and $k^2 \Delta^u_\ell(k) \Delta^g_\ell(k)$ for $\ell = 4, 45, 180$, similar to Fig. 2 of the paper.

# %%
# colors = ["tab:blue", "tab:orange", "tab:green"]
# num_dex = 5

# nrows = len(surveys)
# figsize = get_figure_size(nrows, 2, width=colwidth)
# fig, axs = plt.subplots(nrows, 2, figsize=figsize)

# for i, (survey, kernels) in enumerate(kernels_per_survey.items()):
#     for j, (ell, color) in enumerate(zip(ell_targets_indices, colors)):
#         y_pv = (k_arr * kernels["u"][j, ...]) ** 2 * ells[ell] ** 3
#         y_gc = k_arr**2 * kernels["g"][j, ...] * kernels["u"][j, ...] * ells[ell] ** 2

#         # Clip lower values for log-plots
#         y_pv_max = y_pv.max()
#         y_pv = np.clip(y_pv, y_pv_max / 10**num_dex, a_max=None)
#         y_gc_max = y_gc.max()
#         y_gc = np.clip(y_gc, y_gc_max / 10**num_dex, a_max=None)

#         axs[i, 0].plot(k_arr, y_pv, label=rf"{survey} $\ell={ells[ell]}$", c=color)
#         axs[i, 1].plot(k_arr, y_gc, label=rf"{survey} $\ell={ells[ell]}$", c=color)
#         axs[i, 0].set_ylabel(r"$\ell^3 k^2 \Delta^{uu}_\ell(k)^2$")
#         axs[i, 1].set_ylabel(r"$\ell^2 k^2 \Delta^{ug}_\ell(k)^2$")

# for ax in axs.ravel():
#     ax.grid()
#     ax.legend(loc="upper left")
#     ax.set(xscale="log", yscale="linear", xlabel=r"$k \, \rm [1/Mpc]$")

# fig.tight_layout()

# %% [markdown]
# ## Angular power spectra
#
# We start by applying the damping factor to the power spectrum multipoles of binary black holes with other tracers:

# %%
ells = cls_run_data["ells"]
bbh_damping_factor_dict = cls_run_data["binary_black_hole_gaussian_beam_damping_factor"]
bbh_damping_factor_dict.keys()

# %%
bbh_damping_factor_array = bbh_damping_factor_dict["damping_factor"]
bbh_damping_factor_ell_scale = bbh_damping_factor_dict["ell"]

figsize = get_figure_size(1, 1, width=colwidth)
fig, ax = plt.subplots(figsize=figsize)
ax.semilogy(
    ells[:10],
    bbh_damping_factor_array[:10],
    label=rf"$\ell_{{\text{{dampen}}}} = {bbh_damping_factor_ell_scale:.0f}$",
)
ax.set(xlabel=r"$\ell$", title="BBH localization uncertainty damping factor")
ax.legend()
fig.tight_layout()

# %%
for cls_dataset in cls_datasets:
    if cls_dataset.tracer == "bb":
        cls_dataset.data *= bbh_damping_factor_array**2
    elif "b" in cls_dataset.tracer:
        cls_dataset.data *= bbh_damping_factor_array

# %% [markdown]
# Getting all tracers in the result file:

# %%
tracer_combinations = {dataset.tracer for dataset in cls_datasets}
tracer_labels = set()
for combination in tracer_combinations:
    tracer_labels.update(*combination)

tracer_labels, tracer_combinations

# %%
colors = ["tab:blue", "tab:orange", "tab:green"]
num_dex = 10

nrows = len(tracer_combinations)
figsize = get_figure_size(nrows, 1, width=colwidth)
fig, axs = plt.subplots(nrows, 1, figsize=figsize)

axs_by_combination = dict(zip(tracer_combinations, axs))
ax_lims_by_combination: dict[str, tuple[float, float]] = {}
for cls_dataset in cls_datasets:
    ax = axs_by_combination[cls_dataset.tracer]
    plot_kwargs = {}
    if cls_dataset.survey is not None:
        plot_kwargs["label"] = cls_dataset.survey_label
    y = np.abs(cls_dataset.data)
    ax.plot(ells, y, **plot_kwargs)

    ax.set(
        xlabel=r"$\ell$",
        ylabel=rf"$C^{{\text{{{cls_dataset.tracer}}}}}_\ell (k)$",
        xscale="log",
        yscale="log",
    )

    # Adjust plot limits to respect maximum number of dex
    y_max = y.max() * 10
    y_min = max(10 ** (np.log10(y_max) - num_dex), 1e-1 * y.min())
    if cls_dataset.tracer in ax_lims_by_combination:
        y_min_curr, y_max_curr = ax_lims_by_combination[cls_dataset.tracer]
        y_min = min(y_min_curr, y_min)
        y_max = max(y_max_curr, y_max)

    ax_lims_by_combination[cls_dataset.tracer] = (y_min, y_max)
    # ax.set_ylim([y_min, y_max])
    ax.grid()
    ax.legend(loc="best")

fig.tight_layout()

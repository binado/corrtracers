# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Euclid × BBH: FFTLog vs Limber per term
#
# Compares the per-term $C_\ell$ of the Euclid × BBH forecast under
# FFTLog (solid) and Limber (dashed). The Euclid photometric
# $n(z)$ and the ET 2L + 2CE BBH catalogue, binning and bias are copied from that
# notebook; each `Model` holds only the selected galaxy bin and BBH bin so
# `cl_slots` stays cheap. Limber integrates on the model's $\chi$ grid; RSD uses
# the Tanidis & Camera (2019) Bessel stencil, a near-cancellation that is
# $\mathcal{O}(\ell^{-2})$ of density and only reliable for
# $\ell \gg 1/\sigma_{\ln\chi}$ of the window edges.
#
# Change `G_BIN` and `BBH_BIN` below to pick another pair. Run as a notebook or:
#
# ```bash
# uv run --group notebooks python notebooks/euclid_bbh_limber.py
# ```

# %%
from __future__ import annotations

import logging
from enum import StrEnum
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from cosmograd import EisensteinHu, FlatLCDM
from matplotlib.lines import Line2D
from scipy.interpolate import CubicSpline

import corrtracers as ct
from corrtracers.utils.windows import lognormal_bin_probability

jax.config.update("jax_enable_x64", True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("euclid_bbh_limber")

# %config InlineBackend.figure_format = "retina"

# %% [markdown]
# ## Settings
#
# Defaults of `NotebookSettings` in the Euclid × BBH forecast. The bin indices are the
# pair used by that notebook's $C_\ell$ decomposition (`g[5]`, `bbh[5]`).

# %%
try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:  # running as a notebook from notebooks/
    ROOT_DIR = Path.cwd().parent
OUTPUT_DIR = ROOT_DIR / "outputs/euclid_bbh_limber"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

G_BIN = 5
BBH_BIN = 5

ZMIN = 1.0e-3
N_Z_GAL = 1024
N_Z_GW = 1536
LMIN = 5
LMAX = 1100
N_CHI = 2048
ELL_BATCH_SIZE = 8
EUCLID_SKY_AREA_DEG2 = 15_000.0
PHOTOZ_SIGMA_LN_Z = 0.05
OBSERVATION_TIME_YEARS = 5.0

H = 0.674
OMEGA_B_H2 = 0.02237
OMEGA_C_H2 = 0.1200
A_S = 2.10e-9
N_S = 0.965
N_EFF = 3.044
M_NU = 0.0

EUCLID_SKY_AREA_SR = EUCLID_SKY_AREA_DEG2 * (np.pi / 180.0) ** 2
ARCMIN2_TO_SR = (np.pi / 180.0 / 60.0) ** 2
SKY_AREA = {"g": EUCLID_SKY_AREA_SR, "bbh": 4.0 * np.pi}
ELLS = np.arange(LMIN, LMAX + 1)
FID_PHYSICAL = {
    "omega_b": OMEGA_B_H2,
    "omega_cdm": OMEGA_C_H2,
    "h": H,
    "n_s": N_S,
    "ln10As": float(np.log(1e10 * A_S)),
}

# %% [markdown]
# ## Paper tables
#
# Euclid photometric $n(z)$, $b(z)$ and $s(z)$ from Table 1 of
# [2110.05435](https://arxiv.org/abs/2110.05435) (Flagship), and the GW tables of
# 2504.10482.


# %%
class DetectorNetwork(StrEnum):
    ET_DELTA = "ET Delta"
    ET_2L = "ET 2L"
    ET_DELTA_LOC_CUT = "ET Delta (loc cut)"
    ET_2L_LOC_CUT = "ET 2L (loc cut)"
    ET_DELTA_1CE = "ET Delta + 1CE"
    ET_2L_1CE = "ET 2L + 1CE"
    ET_DELTA_2CE = "ET Delta + 2CE"
    ET_2L_2CE = "ET 2L + 2CE"

    def is_delta(self) -> bool:
        return self in (
            DetectorNetwork.ET_DELTA,
            DetectorNetwork.ET_DELTA_LOC_CUT,
            DetectorNetwork.ET_DELTA_1CE,
            DetectorNetwork.ET_DELTA_2CE,
        )

    def includes_ce(self) -> bool:
        return self in (
            DetectorNetwork.ET_DELTA_1CE,
            DetectorNetwork.ET_2L_1CE,
            DetectorNetwork.ET_DELTA_2CE,
            DetectorNetwork.ET_2L_2CE,
        )


NETWORK = DetectorNetwork.ET_2L_2CE

euclid_table = pd.DataFrame(
    [
        [0.0, 0.0, 0.0, 0.0],
        [0.14, 0.758, 0.624, 0.023],
        [0.26, 2.607, 0.921, 0.135],
        [0.39, 4.117, 1.116, 0.248],
        [0.53, 3.837, 1.350, 0.253],
        [0.69, 3.861, 1.539, 0.227],
        [0.84, 3.730, 1.597, 0.280],
        [1.0, 3.000, 1.836, 0.392],
        [1.14, 2.827, 1.854, 0.481],
        [1.3, 1.800, 2.096, 0.603],
        [1.44, 1.078, 2.270, 0.787],
        [1.62, 0.522, 2.481, 1.057],
        [1.78, 0.360, 2.193, 1.138],
        [1.91, 0.251, 2.160, 1.094],
        [2.5, 0.0, 0.0, 0.0],
    ],
    columns=["z_bar", "n_z_arcmin2", "b_z", "s_z"],
)
euclid_table["n_z"] = euclid_table["n_z_arcmin2"] * EUCLID_SKY_AREA_SR / ARCMIN2_TO_SR

gw_dndl_table = pd.DataFrame(
    [
        [DetectorNetwork.ET_DELTA, 5.3e4, 330.897, 6.352, 1.697, 0.922],
        [DetectorNetwork.ET_2L, 6.1e4, 155.232, 3.466, 2.152, 0.765],
        [DetectorNetwork.ET_DELTA_LOC_CUT, 1.05e4, 99.0, 6.89, 1.25, 0.97],
        [DetectorNetwork.ET_2L_LOC_CUT, 1.7e4, 61.34, 1.97, 1.93, 0.7],
        [DetectorNetwork.ET_DELTA_1CE, 1.0e5, 69.695, 1.79, 2.539, 0.658],
        [DetectorNetwork.ET_2L_1CE, 1.03e5, 626.25, 1.533, 2.619, 0.658],
        [DetectorNetwork.ET_DELTA_2CE, 1.1e5, 40.143, 1.364, 2.693, 0.625],
        [DetectorNetwork.ET_2L_2CE, 1.12e5, 412.11, 1.244, 2.729, 0.614],
    ],
    columns=["network", "N_GW_obs", "A", "d_L0", "alpha", "beta"],
).set_index("network")
gw_dndl_table["A"] *= 1e-3
gw_dndl_table["d_L0"] *= 1e3

_ell_columns = ["l_damp", "l_LOC_max"]
_delta_networks = [
    DetectorNetwork.ET_DELTA,
    DetectorNetwork.ET_DELTA_LOC_CUT,
    DetectorNetwork.ET_DELTA_1CE,
    DetectorNetwork.ET_DELTA_2CE,
]
_2l_networks = [
    DetectorNetwork.ET_2L,
    DetectorNetwork.ET_2L_LOC_CUT,
    DetectorNetwork.ET_2L_1CE,
    DetectorNetwork.ET_2L_2CE,
]
nan = np.nan
gw_table_delta = pd.DataFrame(
    [
        [0.0, 0.3, 0.117, 130, 50, 634, 108, 726, 677, nan, 1040, nan],
        [0.3, 0.38, 0.122, 171, 31, 294, 85, 304, 401, nan, 573, nan],
        [0.38, 0.47, 0.128, 214, 20, 259, 65, 305, 306, 950, 416, nan],
        [0.47, 0.55, 0.135, 263, 19, 223, 74, 241, 286, 740, 395, 897],
        [0.55, 0.63, 0.142, 315, 22, 171, 68, 238, 235, 628, 325, 836],
        [0.63, 0.72, 0.150, 373, 20, 172, 62, 197, 221, 572, 298, 755],
        [0.72, 0.8, 0.158, 431, 17, 159, 60, 195, 195, 507, 264, 657],
        [0.8, 0.9, 0.166, 495, 17, 150, 61, 180, 167, 459, 229, 578],
        [0.9, 1.0, 0.176, 568, 16, 130, 56, 172, 155, 415, 210, 535],
        [1.0, 1.1, 0.187, 654, 15, 117, 56, 155, 140, 378, 192, 469],
        [1.1, 1.22, 0.200, 750, 14, 113, 54, 143, 129, 344, 174, 432],
        [1.22, 1.41, 0.217, 880, 14, 99, 52, 128, 114, 300, 154, 378],
        [1.41, 2.5, 0.241, 1068, 12, 80, 48, 107, 83, 229, 110, 285],
        [2.5, 3.2, nan, nan, 10, 69, 46, 98, 62, 161, 80, 195],
        [3.2, 4.2, nan, nan, 10, 62, 46, 86, 51, 131, 66, 158],
        [4.2, 8.0, nan, nan, 8, 49, 43, 74, 38, 102, 49, 122],
    ],
    columns=["z_min", "z_max", "k_NL_max", "l_NL_max"]
    + [f"{n}_{c}" for n in _delta_networks for c in _ell_columns],
)
gw_table_2l = pd.DataFrame(
    [
        [0.0, 0.3, 0.117, 130, 165, 718, 179, 732, 877, nan, 1200, nan],
        [0.3, 0.38, 0.122, 171, 83, 395, 104, 400, 479, nan, 634, nan],
        [0.38, 0.47, 0.128, 214, 63, 399, 91, 413, 345, nan, 471, nan],
        [0.47, 0.55, 0.135, 263, 52, 287, 73, 308, 327, 822, 445, nan],
        [0.55, 0.63, 0.142, 315, 51, 207, 76, 224, 270, 751, 374, 935],
        [0.63, 0.72, 0.150, 373, 51, 224, 73, 229, 256, 697, 345, 861],
        [0.72, 0.8, 0.158, 431, 40, 241, 68, 255, 223, 625, 299, 756],
        [0.8, 0.9, 0.166, 495, 39, 196, 63, 209, 192, 551, 268, 679],
        [0.9, 1.0, 0.176, 568, 37, 184, 57, 215, 172, 487, 239, 612],
        [1.0, 1.1, 0.187, 654, 33, 161, 57, 182, 159, 462, 219, 546],
        [1.1, 1.22, 0.200, 750, 29, 141, 53, 162, 149, 414, 197, 497],
        [1.22, 1.41, 0.217, 880, 26, 135, 53, 169, 127, 355, 175, 441],
        [1.41, 2.5, 0.241, 1068, 20, 105, 49, 135, 94, 268, 125, 324],
        [2.5, 3.2, nan, nan, 15, 87, 49, 116, 70, 190, 92, 226],
        [3.2, 4.2, nan, nan, 13, 78, 48, 110, 58, 154, 75, 180],
        [4.2, 8.0, nan, nan, 9, 58, 46, 89, 43, 117, 56, 138],
    ],
    columns=["z_min", "z_max", "k_NL_max", "l_NL_max"]
    + [f"{n}_{c}" for n in _2l_networks for c in _ell_columns],
)
gw_table = gw_table_delta if NETWORK.is_delta() else gw_table_2l


def s_gw(z: npt.NDArray, network: DetectorNetwork) -> npt.NDArray:
    """Fiducial GW magnification bias, Table bias_GW of 2504.10482."""
    if network.includes_ce():
        c = (-5.59e-3, 29.2e-3, 3.44e-3, 2.58e-3)
    else:
        c = (-8.3e-3, 45.4e-3, 13.6e-3, -2.04e-3)
    return c[0] + c[1] * z + c[2] * z**2 + c[3] * z**3


def b_gw(z: npt.NDArray) -> npt.NDArray:
    """GW bias, Eq. (C.2) of 2504.10482."""
    return 1.20 * (1.0 + z) ** 0.59


def b_gal(z: npt.NDArray) -> npt.NDArray:
    """Euclid photometric galaxy bias (cubic fit)."""
    return 0.5125 + 1.377 * z + 0.222 * z**2 - 0.249 * z**3


def s_gal(z: npt.NDArray) -> npt.NDArray:
    """Euclid photometric magnification bias, Appendix popdetails of 2504.10482."""
    return 0.0842 + 0.0532 * z + 0.298 * z**2 - 0.0113 * z**3


# %% [markdown]
# ### Bins
#
# The 16 distance bins of Tables 3–4 are the BBH bins; the first 13 (up to
# $z = 2.5$) are also the galaxy bins.

# %%
binning_df = gw_table[["z_min", "z_max"]].copy()
binning_df["z_min"] = binning_df["z_min"].clip(lower=ZMIN)
binning_df.index = pd.RangeIndex(len(binning_df), name="bin")
binning_df["is_galaxy_bin"] = binning_df.index < len(binning_df) - 3
binning_df["z_center"] = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
binning_df["ell_damp"] = gw_table[f"{NETWORK}_l_damp"].to_numpy()
galaxy_bins = binning_df[binning_df["is_galaxy_bin"]]
bbh_bins = binning_df
logger.info(
    "g[%d]: z in [%.3f, %.3f]; bbh[%d]: z in [%.3f, %.3f]",
    G_BIN,
    galaxy_bins.iloc[G_BIN].z_min,
    galaxy_bins.iloc[G_BIN].z_max,
    BBH_BIN,
    bbh_bins.iloc[BBH_BIN].z_min,
    bbh_bins.iloc[BBH_BIN].z_max,
)

# %% [markdown]
# ## Fiducial cosmology
#
# Only $d_L(z) = (1+z)\,\chi(z)$ is needed to place the BBH bins in luminosity
# distance. Native EH98 supports the full redshift range of this survey.


# %%
def cosmology(p):
    """Physical densities omega_b, omega_cdm; h; ln10As = ln(1e10 As).

    Use EH98 for this forecast extending beyond z=5. CosmoPower growth
    is valid only through z=5 and cannot support these full windows.
    """
    return EisensteinHu(
        FlatLCDM(
            H0=100 * p["h"],
            omega_m=(p["omega_b"] + p["omega_cdm"]) / p["h"] ** 2,
            omega_b=p["omega_b"] / p["h"] ** 2,
            n_s=p["n_s"],
            ln10as=p["ln10As"],
            n_eff=N_EFF,
        )
    )


fiducial_cosmology = cosmology(
    {k: jnp.asarray(v) for k, v in FID_PHYSICAL.items()},
)


def luminosity_distance(z: npt.NDArray | float) -> npt.NDArray:
    """Fiducial :math:`d_L(z)` in Mpc."""
    z = np.asarray(z, dtype=float)
    return (1.0 + z) * np.asarray(
        fiducial_cosmology.background.comoving_distance(jnp.asarray(z))
    )


# %% [markdown]
# ## Redshift distributions
#
# Galaxies: tabulated $n(z)$, periodic spline, log-normal photo-z window. BBH:
# $dN/dd_L$ times the observing time, log-normal window in $d_L$. Counts per bin
# set the shot noise.

# %%
z_gal = np.linspace(ZMIN, galaxy_bins["z_max"].max(), N_Z_GAL)
z_gw = np.linspace(ZMIN, bbh_bins["z_max"].max(), N_Z_GW)
dl_gw = luminosity_distance(z_gw)

_galaxy_density_spline = CubicSpline(
    euclid_table["z_bar"], euclid_table["n_z"], bc_type="periodic"
)
_z_table = np.linspace(
    euclid_table["z_bar"].iloc[0], euclid_table["z_bar"].iloc[-1], 4096
)
_galaxy_density_norm = euclid_table["n_z"].sum() / np.trapezoid(
    np.clip(_galaxy_density_spline(_z_table), 0.0, None), _z_table
)


def galaxy_density(z: npt.NDArray) -> npt.NDArray:
    """Euclid :math:`dN/dz` over the whole survey, clipped at zero."""
    spline = np.clip(np.nan_to_num(_galaxy_density_spline(z)), 0.0, None)
    return _galaxy_density_norm * spline


def bbh_dndl(dl: npt.NDArray) -> npt.NDArray:
    """BBH :math:`dN/dd_L` over the observing time (Eq. 3.1), per Mpc."""
    row = gw_dndl_table.loc[NETWORK]
    x = dl / row["d_L0"]
    return (
        OBSERVATION_TIME_YEARS
        * row["A"]
        * x ** row["alpha"]
        * np.exp(-(x ** row["beta"]))
    )


_dl_edges = np.array([1_000.0, 5_000.0, 15_000.0])
_dl_sigmas = np.array([0.001, 0.01, 0.03, 0.1])
bbh_bins = bbh_bins.assign(
    sigma_ln_dl=_dl_sigmas[
        np.searchsorted(_dl_edges, luminosity_distance(bbh_bins["z_center"].to_numpy()))
    ]
)

nz_gal = np.stack(
    [
        galaxy_density(z_gal)
        * lognormal_bin_probability(z_gal, row.z_min, row.z_max, PHOTOZ_SIGMA_LN_Z)
        for row in galaxy_bins.itertuples()
    ]
)
_ddl_dz = np.gradient(dl_gw, z_gw)
nz_bbh = np.stack(
    [
        bbh_dndl(dl_gw)
        * lognormal_bin_probability(
            dl_gw,
            float(luminosity_distance(row.z_min)),
            float(luminosity_distance(row.z_max)),
            row.sigma_ln_dl,
        )
        * _ddl_dz
        for row in bbh_bins.itertuples()
    ]
)
galaxy_bins = galaxy_bins.assign(N_bin=np.trapezoid(nz_gal, z_gal, axis=1))
bbh_bins = bbh_bins.assign(N_bin=np.trapezoid(nz_bbh, z_gw, axis=1))
galaxy_bins = galaxy_bins.assign(shot_noise=SKY_AREA["g"] / galaxy_bins["N_bin"])
bbh_bins = bbh_bins.assign(shot_noise=SKY_AREA["bbh"] / bbh_bins["N_bin"])

# %% [markdown]
# ## Tracers and models
#
# One `galaxy_clustering` tracer per selected bin. The integrator is fixed at construction
# (`Model` is closed over it, not a pytree), so FFTLog and Limber are two
# models with the same tracers and fiducial $\theta$. Magnification uses its
# Limber window ($W/\chi$); RSD uses the extended-Limber Bessel stencil.


# %%
def sky_localization_deg2(ell_damp: float) -> float:
    r"""Localisation area with :math:`\ell_d = \ell_\mathrm{damp}`, Eq. (D.11)."""
    return float(np.pi**1.5 / ell_damp**2 / (np.pi / 180.0) ** 2)


def bin_terms(s: float) -> dict[str, bool | float]:
    """Term switches of a bin: density (default), RSD and magnification with slope ``s``."""
    return {"rsd": True, "magnification": s}


def build(integrator: ct.FFTLog | ct.Limber) -> tuple[ct.Model, dict]:
    """Model with only `g[G_BIN]` and `bbh[BBH_BIN]`; labels are `g.0` and `bbh.0`."""
    g_row = galaxy_bins.iloc[G_BIN]
    bbh_row = bbh_bins.iloc[BBH_BIN]
    b_g = float(b_gal(g_row.z_center))
    b_bbh = float(b_gw(bbh_row.z_center))
    tracers = {
        "g": [
            ct.galaxy_clustering(
                z_gal,
                nz_gal[G_BIN],
                ct.bias.Linear(b_g),
                **bin_terms(float(s_gal(g_row.z_center))),
                noise=ct.noise.Shot(n_bar=g_row.N_bin / SKY_AREA["g"]),
            )
        ],
        "bbh": [
            ct.galaxy_clustering(
                z_gw,
                nz_bbh[BBH_BIN],
                ct.bias.Linear(b_bbh),
                **bin_terms(float(s_gw(bbh_row.z_center, NETWORK))),
                noise=ct.noise.Shot(n_bar=bbh_row.N_bin / SKY_AREA["bbh"]),
                beam=ct.beam.SkyLocalization(sky_localization_deg2(bbh_row.ell_damp)),
            )
        ],
    }
    model = ct.Model(
        tracers, ELLS, cosmology, integrator, fiducial=FID_PHYSICAL, k_range=(1e-5, 1e3)
    )
    params = model.default_params()
    params["cosmo"] = dict(FID_PHYSICAL)
    return model, params


# %%
# zmax covers both redshift grids; the windows vanish beyond them.
Z_TOP = 1.05 * max(z_gal[-1], z_gw[-1])
model_fft, params = build(
    ct.FFTLog(zmax=Z_TOP, n_chi=N_CHI, ell_batch_size=ELL_BATCH_SIZE)
)
model_limber, _ = build(
    ct.Limber(zmax=Z_TOP, n_chi=N_CHI, ell_batch_size=ELL_BATCH_SIZE)
)
logger.info("labels: %s", model_fft.labels)

slots_fft = jax.jit(model_fft.cl_slots)(params)
slots_limber = jax.jit(model_limber.cl_slots)(params)
cl_fft = np.asarray(jax.jit(model_fft.cl)(params).signal)
cl_limber = np.asarray(jax.jit(model_limber.cl)(params).signal)
labels = list(model_fft.labels)
logger.info("slot labels: %s", slots_fft.labels)

# %% [markdown]
# ## Per-term comparison
#
# Cross terms of an auto-spectrum are counted twice, as in the Euclid × BBH forecast.
# Line style is the integrator (FFTLog solid, Limber dashed); a term whose
# mean is negative is marked `(-)` instead of being drawn dashed. The lower
# panel is $\mathrm{Limber}/\mathrm{FFTLog}-1$ on a `symlog` axis, masked where
# the FFTLog term is numerically a zero crossing.


# %%
def term_contributions(slots: ct.Cl, a: str, b: str) -> list[tuple[str, npt.NDArray]]:
    """Term-pair contributions to :math:`C_\\ell^{ab}`, labelled by term names."""
    signal = np.asarray(slots.signal)
    terms_a = [
        (k, s.rsplit(".", 1)[1])
        for k, s in enumerate(slots.labels)
        if s.startswith(f"{a}.")
    ]
    terms_b = [
        (k, s.rsplit(".", 1)[1])
        for k, s in enumerate(slots.labels)
        if s.startswith(f"{b}.")
    ]
    out = []
    for i, (ka, ta) in enumerate(terms_a):
        for j, (kb, tb) in enumerate(terms_b):
            if a == b and j < i:
                continue
            factor = 2.0 if (a == b and ka != kb) else 1.0
            contribution = factor * signal[:, ka, kb]
            if np.any(contribution):  # e.g. PNG terms vanish at fNL = 0
                out.append((ta if ta == tb else f"{ta}-{tb}", contribution))
    return out


def _ratio(limber: npt.NDArray, fft: npt.NDArray) -> npt.NDArray:
    floor = max(1e-20, 1e-6 * float(np.nanmax(np.abs(fft))))
    return np.where(np.abs(fft) > floor, limber / fft - 1.0, np.nan)


def plot_term_comparison(a: str, b: str, title: str) -> plt.Figure:
    fft = dict(term_contributions(slots_fft, a, b))
    limber = dict(term_contributions(slots_limber, a, b))
    i, j = labels.index(a), labels.index(b)
    total_fft = cl_fft[:, i, j]
    total_limber = cl_limber[:, i, j]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, height_ratios=[3, 1]
    )
    for n, name in enumerate(fft):
        c_fft = fft[name]
        c_lim = limber[name]
        color = f"C{n}"
        label = f"{name} (-)" if np.mean(c_fft) < 0 else name
        ax_top.loglog(ELLS, np.abs(c_fft), ls="-", color=color, label=label)
        ax_top.loglog(ELLS, np.abs(c_lim), ls="--", color=color)
        ax_bot.plot(ELLS, _ratio(c_lim, c_fft), color=color, lw=1.0)
    ax_top.loglog(ELLS, np.abs(total_fft), "k-", lw=1.5, label="total")
    ax_top.loglog(ELLS, np.abs(total_limber), "k--", lw=1.5)
    ax_bot.plot(ELLS, _ratio(total_limber, total_fft), "k", lw=1.5)

    ax_top.set(title=title, ylabel=r"$|C_\ell|$", ylim=(1e-10, 1e-3))
    ax_top.grid(alpha=0.2)
    color_legend = ax_top.legend(loc="upper right", fontsize="x-small")
    ax_top.add_artist(color_legend)
    ax_top.legend(
        handles=[
            Line2D([0], [0], color="k", ls="-", label="FFTLog"),
            Line2D([0], [0], color="k", ls="--", label="Limber"),
        ],
        loc="lower left",
        fontsize="x-small",
    )

    ax_bot.axhline(0.0, color="0.6", lw=0.8)
    ax_bot.set(
        xlabel=r"$\ell$",
        ylabel=r"$\mathrm{Limber}/\mathrm{FFTLog}-1$",
        xscale="log",
    )
    ax_bot.set_yscale("symlog", linthresh=0.05)
    ax_bot.grid(alpha=0.2)
    fig.tight_layout()
    return fig


# %% [markdown]
# ### Galaxy–galaxy
#
# Density should agree at the percent level once $\ell \gtrsim 50$. RSD is the
# term that Limber gets wrong at low $\ell$.

# %%
plot_term_comparison("g.0", "g.0", rf"$C_\ell^{{gg}}$ $g[{G_BIN}]$").savefig(
    OUTPUT_DIR / "cl_gg.png", dpi=150
)

# %% [markdown]
# ### BBH–BBH
#
# Same term pairs, with the sky-localisation beam on the BBH tracer.

# %%
plot_term_comparison(
    "bbh.0", "bbh.0", rf"$C_\ell^{{bb}}$ $\mathrm{{bbh}}[{BBH_BIN}]$"
).savefig(OUTPUT_DIR / "cl_bb.png", dpi=150)

# %% [markdown]
# ### Galaxy–BBH
#
# Cross-spectra mix the galaxy window with the damped BBH window. Off-diagonal
# term pairs are not double-counted.

# %%
plot_term_comparison(
    "g.0",
    "bbh.0",
    rf"$C_\ell^{{gb}}$ $g[{G_BIN}]\times\mathrm{{bbh}}[{BBH_BIN}]$",
).savefig(OUTPUT_DIR / "cl_gb.png", dpi=150)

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
# # Euclid × BBH: reproducing 2504.10482 with corrtracers v1
#
# An approximate reproduction of [arXiv:2504.10482](https://arxiv.org/abs/2504.10482):
#
# - Euclid photometric galaxies (group `g`) and the ET 2L + 2CE binary-black-hole
#   catalogue (group `bbh`), over 5 years of observing;
# - `gg`, `bb` and `gb` spectra with density, RSD and magnification terms
#   (optionally local PNG);
# - shot noise, GW sky-localisation damping, SNR maps, and AA, BB and joint
#   Fisher forecasts from one `jax.jacfwd`.
#
# This is the v1 port of `notebooks/legacy/run_euclid_bbh_analysis.py`. Host-side
# data preparation is plain NumPy; $C_\ell$ come from `ct.Model.cl` and the Fisher
# matrices from `ct.jacobian` + `ct.fisher_from_jacobian`. Observables are
# ordered by sorted group name (`bbh.*` before `g.*`), so everything below is
# indexed by label, never by position.
#
# Run it as a notebook or as a script:
#
# ```bash
# uv run --group notebooks python notebooks/euclid_bbh.py --config config/euclid-bbh-sweep/baseline.toml
# ```

# %%
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import time
import tomllib
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Sequence

import fimx
import fimx.io
import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from cosmograd import EisensteinHu, FlatLCDM
from jax.flatten_util import ravel_pytree
from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.interpolate import CubicSpline

import corrtracers as ct
from corrtracers.utils.windows import lognormal_bin_probability, photoz_bin_probability

jax.config.update("jax_enable_x64", True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("euclid_bbh")

# %config InlineBackend.figure_format = "retina"

# %% [markdown]
# ## Settings
#
# Flat ΛCDM with native EH98, supporting the full high-redshift windows.
# This forecast uses massless neutrinos.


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


CosmologyParameter = Literal["H0", "Omega_m", "omega_b", "A_s", "n_s"]


def get_root_dir() -> Path:
    try:
        return Path(__file__).resolve().parent.parent
    except NameError:  # running as a notebook from notebooks/
        return Path.cwd().parent


ROOT_DIR = get_root_dir()


class NotebookSettings(BaseSettings):
    """Run configuration, read from a TOML file (``--config``) or the defaults."""

    model_config = SettingsConfigDict(env_prefix="EUCLID_BBH_", extra="forbid")

    output_dir: Path = ROOT_DIR / "outputs/euclid_bbh"

    # Redshift and multipole grids.
    zmin: float = 1.0e-3
    zmax: float = 8.0
    n_z_gal: int = 1024
    # Points of the log-spaced BBH luminosity-distance grid.
    n_z_gw: int = 1536
    lmin: int = 5
    lmax: int = 1100
    # k grid of the Limber integrator (1/Mpc).
    kmin: float = 1.0e-4
    kmax: float = 20.0
    n_k: int = 512

    # Surveys.
    euclid_sky_area_deg2: float = 15_000.0
    # Photo-z error: "relative" is Gaussian in ln z, sigma_z = photoz_sigma * z
    # (Pedrotti+25 Fig. 3); "euclid" is sigma_z = photoz_sigma * (1 + z).
    photoz_error: Literal["relative", "euclid"] = "relative"
    photoz_sigma: float = 0.05
    observation_time_years: float = 5.0
    network: DetectorNetwork = DetectorNetwork.ET_2L_2CE
    ell_min_gal: int | None = None

    # Physics.
    include_fnl_png: bool = False
    include_rsd: bool = True
    include_galaxy_lensing: bool = True
    f_nl_fiducial: float = 0.0
    universality_relation_p: float = 1.0

    # Cosmology (flat LCDM, fixed neutrino mass).
    h: float = 0.674
    Omega_b_h2: float = 0.02237
    Omega_c_h2: float = 0.1200
    A_s: float = 2.10e-9
    n_s: float = 0.965
    N_eff: float = 3.044
    m_nu: float = 0.0
    active_cosmology_parameters: tuple[CosmologyParameter, ...] = (
        "H0",
        "Omega_m",
        "omega_b",
        "A_s",
        "n_s",
    )

    # Numerics.
    integrator: Literal["limber", "fftlog"] = "fftlog"
    n_chi: int = 2048
    fftlog_bias: float | None = None
    ell_batch_size: int = 8

    # What to run.
    fisher: bool = True
    make_plots: bool = True

    config_file: Path | None = None

    @model_validator(mode="after")
    def _check_neutrinos(self) -> NotebookSettings:
        if self.m_nu != 0.0:
            raise ValueError(
                f"This native EH98 forecast uses massless neutrinos; got m_nu={self.m_nu}. "
                "Set m_nu = 0."
            )
        return self

    @property
    def euclid_sky_area_sr(self) -> float:
        return self.euclid_sky_area_deg2 * (np.pi / 180.0) ** 2

    @classmethod
    def from_toml(cls, path: str | Path) -> NotebookSettings:
        with Path(path).open("rb") as f:
            data = tomllib.load(f)
        return cls.model_validate(data).model_copy(
            update={"config_file": Path(path).resolve()}
        )

    @classmethod
    def from_cli(cls, args: Sequence[str] | None = None) -> NotebookSettings:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", type=Path, default=None)
        parsed, _ = parser.parse_known_args(args=args)
        if parsed.config is None:
            logger.info("No --config given; using the default settings.")
            return cls()
        logger.info("Loading settings from %s", parsed.config)
        return cls.from_toml(parsed.config)


settings = NotebookSettings.from_cli()
settings.output_dir.mkdir(parents=True, exist_ok=True)

settings_json = settings.model_dump_json(exclude={"config_file"}, indent=2)
config_hash = hashlib.sha256(settings_json.encode("utf-8")).hexdigest()[:12]
run_id = f"{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}_{config_hash}"
logger.info("Run %s -> %s", run_id, settings.output_dir)

# %% [markdown]
# ## Paper tables
#
# Euclid photometric $n(z)$, $b(z)$ and $s(z)$ from Table 1 of
# [2110.05435](https://arxiv.org/abs/2110.05435) (Flagship), and the GW tables of
# 2504.10482: Table 1 (fit to $dN/dd_L$), Tables 3–4 (bins, $\ell_\mathrm{NL}$,
# $\ell_\mathrm{damp}$, $\ell_\mathrm{LOC}$).

# %%
# n_z in galaxies per bin per arcmin^2. The first and last rows are zeros added
# for a smoother interpolation onto finer redshift grids.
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
ARCMIN2_TO_SR = (np.pi / 180.0 / 60.0) ** 2
euclid_table["n_z"] = (
    euclid_table["n_z_arcmin2"] * settings.euclid_sky_area_sr / ARCMIN2_TO_SR
)
logger.info("Euclid galaxies in the table: %.3e", euclid_table["n_z"].sum())

# Table 1 of 2504.10482: dN/dd_L = A (d_L/d_L0)^alpha exp(-(d_L/d_L0)^beta),
# A in 1/Gpc and d_L0 in Gpc (converted to Mpc below).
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
# Table 3 (ET Delta) and Table 4 (ET 2L): z_min, z_max, k_NL_max, l_NL_max, then
# (l_damp, l_LOC_max) for each of the four networks of that geometry.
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
gw_table = gw_table_delta if settings.network.is_delta() else gw_table_2l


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
# ### Bins and multipole ranges
#
# The 16 distance bins of Tables 3–4 are the BBH bins; the first 13 (up to
# $z = 2.5$) are also the galaxy bins. Galaxies stop at $\ell_\mathrm{NL}$; BBH
# at $\min(\ell_\mathrm{NL}, \ell_\mathrm{LOC})$. $\ell_\mathrm{min}$ grows with
# redshift.

# %%
binning_df = gw_table[["z_min", "z_max"]].copy()
binning_df["z_min"] = binning_df["z_min"].clip(lower=settings.zmin)
binning_df.index = pd.RangeIndex(len(binning_df), name="bin")
binning_df["is_galaxy_bin"] = binning_df.index < len(binning_df) - 3
binning_df["z_center"] = 0.5 * (binning_df["z_min"] + binning_df["z_max"])
binning_df["ell_damp"] = gw_table[f"{settings.network}_l_damp"].to_numpy()
binning_df["ell_max_gal"] = gw_table["l_NL_max"].where(binning_df["is_galaxy_bin"])
binning_df["ell_max_bbh"] = pd.concat(
    [gw_table[f"{settings.network}_l_LOC_max"], gw_table["l_NL_max"]], axis=1
).min(axis=1, skipna=True)
_ell_min_edges = np.array([0.5, 0.75, 1.25])
_ell_min_values = np.array([5, 10, 15, 20])
binning_df["ell_min"] = _ell_min_values[
    np.searchsorted(_ell_min_edges, binning_df["z_center"])
]
binning_df["ell_min_gal"] = (
    settings.ell_min_gal if settings.ell_min_gal is not None else binning_df["ell_min"]
)
galaxy_bins = binning_df[binning_df["is_galaxy_bin"]]
bbh_bins = binning_df
binning_df

# %% [markdown]
# ## Fiducial cosmology
#
# The Fisher matrix is computed in the basis of Pedrotti et al. (2025), Fig. 4:
# $(H_0, \Omega_m, \omega_b = \Omega_b h^2, 10^9 A_s, n_s)$, with $H_0$ in
# km/s/Mpc and $\Omega_m$ held fixed while $H_0$ varies (massless neutrinos, so
# $\omega_\mathrm{cdm} = \Omega_m h^2 - \omega_b$); `reparam` maps it onto the
# physical-density basis. The only background quantity the data preparation needs is
# $d_L(z) = (1 + z)\, \chi(z)$, from the fiducial native perturbations.

# %%
fid_basis = {
    "H0": 100.0 * settings.h,
    "Omega_m": (settings.Omega_b_h2 + settings.Omega_c_h2) / settings.h**2,
    "omega_b": settings.Omega_b_h2,
    "A_s": 1e9 * settings.A_s,
    "n_s": settings.n_s,
}
fid_physical = {
    "omega_b": settings.Omega_b_h2,
    "omega_cdm": settings.Omega_c_h2,
    "h": settings.h,
    "n_s": settings.n_s,
    "ln10As": float(np.log(1e10 * settings.A_s)),
}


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
            n_eff=settings.N_eff,
        )
    )


fiducial_state = cosmology(
    {k: jnp.asarray(v) for k, v in fid_physical.items()},
)


def luminosity_distance(z: npt.NDArray | float) -> npt.NDArray:
    """Fiducial :math:`d_L(z)` in Mpc."""
    z = np.asarray(z, dtype=float)
    return (1.0 + z) * np.asarray(
        fiducial_state.background.comoving_distance(jnp.asarray(z))
    )


# %% [markdown]
# ## Redshift distributions
#
# Galaxies: the tabulated $n(z)$, interpolated with a periodic spline (as in v0)
# and selected with a photo-z error set by `photoz_error`: `"relative"` is
# log-normal, $\sigma_z = 0.05\,z$ (Eq. 2.17; reproduces the paper's Fig. 3),
# `"euclid"` is Gaussian with $\sigma_z = 0.05\,(1+z)$, about 2x wider at
# $z \sim 1$. BBH: $dN/dd_L$
# times the observing time, selected with a log-normal window in $d_L$ whose
# width is read off Fig. 9 of the paper. The BBH bins stay in $d_L$ (edges from
# the fiducial $d_L(z)$ of the galaxy bin edges): `DistanceCounts` maps them to
# redshift with the current cosmology, so their overlap with the galaxy bins
# carries the $d_L(z)$ information (Eq. 8 of the paper).
#
# The counts per bin $N_\mathrm{bin}$ set the shot noise $1/\bar n_\Omega$ with
# $\bar n_\Omega = N_\mathrm{bin} / \Omega$, and must be taken here, before
# the tracers normalise each distribution.
#
# The galaxy $dN/dz$ is rescaled so that it integrates to the table's total
# number of galaxies (see the comment in the next cell). v0 did not rescale,
# so its bins hold about 15% of these galaxies and its galaxy shot noise is
# about 7 times higher.

# %%
z_gal = np.linspace(settings.zmin, galaxy_bins["z_max"].max(), settings.n_z_gal)
dl_gw = np.geomspace(
    float(luminosity_distance(settings.zmin)),
    float(luminosity_distance(bbh_bins["z_max"].max())),
    settings.n_z_gw,
)

_galaxy_density_spline = CubicSpline(
    euclid_table["z_bar"], euclid_table["n_z"], bc_type="periodic"
)
# Table 1 gives counts *per bin*, not a density: splined as they are, they
# integrate to sum(n_z) * (bin width ~ 0.15), i.e. about 15% of the galaxies.
# The spline only sets the shape of dN/dz; rescale it so that its integral is
# the table's total (as v0's unused `NumberDensityInterp` intended; v0 itself
# used the spline unscaled).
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
    row = gw_dndl_table.loc[settings.network]
    x = dl / row["d_L0"]
    return (
        settings.observation_time_years
        * row["A"]
        * x ** row["alpha"]
        * np.exp(-(x ** row["beta"]))
    )


# Fractional d_L error per bin, read off Fig. 9 of the paper.
_dl_edges = np.array([1_000.0, 5_000.0, 15_000.0])
_dl_sigmas = np.array([0.001, 0.01, 0.03, 0.1])
bbh_bins = bbh_bins.assign(
    sigma_ln_dl=_dl_sigmas[
        np.searchsorted(_dl_edges, luminosity_distance(bbh_bins["z_center"].to_numpy()))
    ]
)

photoz_selection = (
    photoz_bin_probability
    if settings.photoz_error == "euclid"
    else lognormal_bin_probability
)
nz_gal = np.stack(
    [
        galaxy_density(z_gal)
        * photoz_selection(z_gal, row.z_min, row.z_max, settings.photoz_sigma)
        for row in galaxy_bins.itertuples()
    ]
)
ndl_bbh = np.stack(
    [
        bbh_dndl(dl_gw)
        * lognormal_bin_probability(
            dl_gw,
            float(luminosity_distance(row.z_min)),
            float(luminosity_distance(row.z_max)),
            row.sigma_ln_dl,
        )
        for row in bbh_bins.itertuples()
    ]
)
sky_area = {"g": settings.euclid_sky_area_sr, "bbh": 4.0 * np.pi}
galaxy_bins = galaxy_bins.assign(N_bin=np.trapezoid(nz_gal, z_gal, axis=1))
bbh_bins = bbh_bins.assign(N_bin=np.trapezoid(ndl_bbh, dl_gw, axis=1))
galaxy_bins = galaxy_bins.assign(shot_noise=sky_area["g"] / galaxy_bins["N_bin"])
bbh_bins = bbh_bins.assign(shot_noise=sky_area["bbh"] / bbh_bins["N_bin"])
logger.info(
    "Sources in bins: %.3e galaxies, %.3e BBH (%.3e BBH in total)",
    galaxy_bins["N_bin"].sum(),
    bbh_bins["N_bin"].sum(),
    np.trapezoid(bbh_dndl(dl_gw), dl_gw),
)


# %%
def plot_windows() -> plt.Figure:
    fig, (ax_gal, ax_gw) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax_gal.plot(z_gal, galaxy_density(z_gal), "k--", lw=2, label="all")
    for row, nz in zip(galaxy_bins.itertuples(), nz_gal):
        ax_gal.plot(z_gal, nz, alpha=0.85)
        ax_gal.axvline(row.z_min, color="0.8", lw=0.8, ls="--")
    ax_gal.set(xlabel=r"$z$", ylabel=r"$dN/dz$", title="Euclid photo-z bins")

    dl_gpc = 1e-3 * dl_gw
    ax_gw.semilogx(dl_gpc, bbh_dndl(dl_gw), "k--", lw=2, label="all")
    for row, ndl in zip(bbh_bins.itertuples(), ndl_bbh):
        ax_gw.semilogx(dl_gpc, ndl, alpha=0.85)
        ax_gw.axvline(
            1e-3 * luminosity_distance(row.z_min), color="0.8", lw=0.8, ls="--"
        )
    ax_gw.set(
        xlabel=r"$d_L\ [\mathrm{Gpc}]$",
        ylabel=r"$dN/dd_L$",
        title="BBH distance bins",
        xlim=(0.4, 100.0),
    )
    fig.tight_layout()
    return fig


if settings.make_plots:
    plot_windows().savefig(settings.output_dir / "windows.pdf", dpi=300)
galaxy_bins[["z_min", "z_max", "N_bin", "shot_noise"]]

# %% [markdown]
# ## Tracers and model
#
# One tracer per bin (`NumberCounts` for galaxies, `DistanceCounts` for BBH),
# with the fiducial bias and magnification slope at the bin centre. The BBH RSD
# and magnification terms use their redshift-space forms: the luminosity-distance
# versions (LSD, distance-space lensing) are not implemented. The BBH signal is damped by the sky-localisation beam
# $\exp(-\ell(\ell+1)/\ell_d^2)$, with the area that gives the tabulated
# $\ell_\mathrm{damp}$ (Eq. D.11). The integrator is chosen by `integrator`
# (Limber or FFTLog), independently of which terms are on.


# %%
def sky_localization_deg2(ell_damp: float) -> float:
    r"""Localisation area with :math:`\ell_d = \ell_\mathrm{damp}`, Eq. (D.11)."""
    return float(np.pi**1.5 / ell_damp**2 / (np.pi / 180.0) ** 2)


def bin_terms(s: float, b: float) -> dict[str, ct.Term]:
    terms: dict[str, ct.Term] = {"density": ct.Density()}
    if settings.include_rsd:
        terms["rsd"] = ct.RSD()
    if settings.include_galaxy_lensing:
        terms["magnification"] = ct.Magnification(s=s)
    if settings.include_fnl_png:
        terms["png"] = ct.PNG(
            bphi=float(ct.bias.universal_bphi(b, settings.universality_relation_p))
        )
    return terms


tracers = {
    "g": [
        ct.NumberCounts(
            z_gal,
            nz,
            bin_terms(float(s_gal(row.z_center)), float(b_gal(row.z_center))),
            ct.bias.Linear(float(b_gal(row.z_center))),
            noise=ct.noise.Shot(n_bar=row.N_bin / sky_area["g"]),
        )
        for row, nz in zip(galaxy_bins.itertuples(), nz_gal)
    ],
    "bbh": [
        ct.DistanceCounts(
            dl_gw,
            ndl,
            bin_terms(
                float(s_gw(row.z_center, settings.network)), float(b_gw(row.z_center))
            ),
            ct.bias.Linear(float(b_gw(row.z_center))),
            noise=ct.noise.Shot(n_bar=row.N_bin / sky_area["bbh"]),
            beam=ct.beam.SkyLocalization(sky_localization_deg2(row.ell_damp)),
        )
        for row, ndl in zip(bbh_bins.itertuples(), ndl_bbh)
    ],
}

integrator: Any
if settings.integrator == "fftlog":
    integrator = ct.FFTLog(
        n_chi=settings.n_chi,
        bias=settings.fftlog_bias,
        ell_batch_size=settings.ell_batch_size,
    )
else:
    integrator = ct.Limber(
        n_k=settings.n_k, n_chi=settings.n_chi, ell_batch_size=settings.ell_batch_size
    )
ells = np.arange(settings.lmin, settings.lmax + 1)
model = ct.Model(
    tracers, ells, cosmology, integrator, fiducial=fid_physical, k_range=(1e-5, 1e3)
)
logger.info(
    "%d observables, %d slots, %d multipoles, %s",
    len(model.labels),
    len(model.slot_labels),
    len(ells),
    type(integrator).__name__,
)

# %% [markdown]
# ### Free parameters and covariance
#
# θ holds one bias per bin, the active cosmological parameters (in the paper's basis)
# and, with PNG, $f_\mathrm{NL}$; inactive parameters stay at their fiducial
# values inside `reparam`. The Gaussian covariance uses Euclid's sky fraction
# for galaxies and the full sky for BBH (the smaller of the two for a pair), and
# each bin's own multipole range.

# %%
theta_cosmo: dict[str, float] = {
    name: fid_basis[name] for name in settings.active_cosmology_parameters
}
if settings.include_fnl_png:
    theta_cosmo["fNL"] = settings.f_nl_fiducial
theta: dict = {
    "b_g": jnp.asarray(b_gal(galaxy_bins["z_center"].to_numpy())),
    "b_bbh": jnp.asarray(b_gw(bbh_bins["z_center"].to_numpy())),
    "cosmo": {k: jnp.asarray(v) for k, v in theta_cosmo.items()},
}

# Universality sets fiducials only; bphi remains independent of runtime b.
if settings.include_fnl_png:
    for population in ("g", "bbh"):
        theta[f"bphi_{population}"] = ct.bias.universal_bphi(
            theta[f"b_{population}"], settings.universality_relation_p
        )


def reparam(theta: dict) -> dict:
    """Map θ in the paper's basis onto the model's parameter pytree."""
    c = {**fid_basis, "fNL": settings.f_nl_fiducial, **theta["cosmo"]}
    h = c["H0"] / 100.0
    params = model.default_params()
    params["cosmo"] = {
        "omega_b": c["omega_b"],
        "omega_cdm": c["Omega_m"] * h**2 - c["omega_b"],
        "h": h,
        "n_s": c["n_s"],
        "ln10As": jnp.log(10.0 * c["A_s"]),
    }
    params["fNL"] = c["fNL"]
    for population in ("g", "bbh"):
        for i, entry in enumerate(params["tracers"][population]):
            entry["b"] = theta[f"b_{population}"][i]
            if f"bphi_{population}" in theta:
                entry["terms"]["png"]["bphi"] = theta[f"bphi_{population}"][i]
    return params


ell_ranges = {
    f"g.{i}": (row.ell_min_gal, row.ell_max_gal)
    for i, row in enumerate(galaxy_bins.itertuples())
} | {
    f"bbh.{i}": (row.ell_min, row.ell_max_bbh)
    for i, row in enumerate(bbh_bins.itertuples())
}
covariance = ct.GaussianCovariance(
    f_sky={g: area / (4.0 * np.pi) for g, area in sky_area.items()},
    ell_ranges=ell_ranges,
)

# %% [markdown]
# ## Angular power spectra
#
# The Gaussian variance of each spectrum is
# $\sigma^2(C^{ij}_\ell) = (C^{ii}_\ell C^{jj}_\ell + (C^{ij}_\ell)^2) / ((2\ell+1) f^{ij}_\mathrm{sky})$,
# with noise in $C$; the per-pair SNR² sums $(S^{ij}_\ell)^2 / \sigma^2$ over the
# multipoles where both bins are active.

# %%
fiducial_params = reparam(theta)
t0 = time.perf_counter()
cl = jax.jit(model.cl)(fiducial_params)
cl_signal = np.asarray(cl.signal)
cl_noise = np.asarray(cl.noise)
cl_total = np.asarray(cl.total)
labels = cl.labels
logger.info("C_ell in %.1f s", time.perf_counter() - t0)

f_sky_pairs = covariance.f_sky_matrix(labels)
pair_mask = np.asarray(covariance.pair_mask(ells, labels))
_diag = np.einsum("lii->li", cl_total)
cl_variance = (_diag[:, :, None] * _diag[:, None, :] + cl_total**2) / (
    (2.0 * ells[:, None, None] + 1.0) * f_sky_pairs
)
snr_squared_summed = np.sum(
    np.where(pair_mask, cl_signal**2 / cl_variance, 0.0), axis=0
)

idx_g = np.array([labels.index(f"g.{i}") for i in range(len(galaxy_bins))])
idx_bbh = np.array([labels.index(f"bbh.{i}") for i in range(len(bbh_bins))])


# %% [markdown]
# ### SNR per pair of bins
#
# Compare with Fig. 5 of the paper. Totals sum the SNR² of every entry of each
# block, as in v0.


# %%
def plot_snr_maps() -> plt.Figure:
    z_ticks = np.round(galaxy_bins["z_center"].to_numpy(), 2)
    dl_ticks = np.round(1e-3 * luminosity_distance(bbh_bins["z_center"].to_numpy()), 2)
    blocks = [
        ("Galaxy - Galaxy", np.ix_(idx_g, idx_g), z_ticks, z_ticks, "$z$", "$z$"),
        (
            "GW - GW",
            np.ix_(idx_bbh, idx_bbh),
            dl_ticks,
            dl_ticks,
            "$d_L$ [Gpc]",
            "$d_L$ [Gpc]",
        ),
        (
            "Galaxy - GW",
            np.ix_(idx_bbh, idx_g),
            z_ticks,
            dl_ticks,
            "$z$",
            "$d_L$ [Gpc]",
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(24, 6))
    for ax, (title, block, xt, yt, xl, yl) in zip(axes, blocks):
        snr2 = snr_squared_summed[block]
        im = ax.imshow(np.sqrt(snr2), origin="lower", cmap="hot", aspect="auto")
        ax.set_title(title, fontsize=14)
        ax.set(xlabel=xl, ylabel=yl)
        ax.set_xticks(np.arange(len(xt)), xt, rotation=45)
        ax.set_yticks(np.arange(len(yt)), yt)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("SNR")
        ax.text(
            0.05,
            0.95,
            rf"$\mathrm{{SNR}}_\mathrm{{total}} = {np.sqrt(snr2.sum()):.2f}$",
            transform=ax.transAxes,
            fontsize=12,
            va="top",
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "edgecolor": "gray",
            },
        )
    fig.tight_layout()
    return fig


if settings.make_plots:
    plot_snr_maps().savefig(
        settings.output_dir / "snr.pdf", dpi=300, bbox_inches="tight"
    )

# %% [markdown]
# ### $C_\ell$ decomposition
#
# Per-term contributions from `Model.cl_slots` (density, RSD, magnification,
# cross terms) for one galaxy bin and one BBH bin, with the $1\sigma$ band of the
# total. Cross terms of an auto-spectrum are counted twice; negative
# contributions are drawn dashed, in absolute value.


# %%
def term_contributions(slots: ct.Cl, a: str, b: str) -> list[tuple[str, npt.NDArray]]:
    """Term-pair contributions to :math:`C_\\ell^{ab}`, labelled by term names."""
    signal = np.asarray(slots.signal)
    terms_a = [
        (k, s.rsplit(".", 1)[1])
        for k, s in enumerate(slots.labels)
        if s.startswith(f"{a}.terms.")
    ]
    terms_b = [
        (k, s.rsplit(".", 1)[1])
        for k, s in enumerate(slots.labels)
        if s.startswith(f"{b}.terms.")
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


# Colours follow Fig. 1 of Pedrotti et al. (arXiv:2504.10482). Keys are the sorted
# term names of a pair, so ``rsd-lensing`` and ``lensing-rsd`` share a style.
TERM_STYLE: dict[tuple[str, ...], dict[str, Any]] = {
    ("density",): {"color": "#2ec4a6", "lw": 1.5, "label": "Density"},
    ("rsd",): {"color": "#00a2e8", "lw": 2.5, "label": "RSD"},
    ("lensing",): {"color": "#1b2a6b", "lw": 1.5, "label": "Lensing"},
    ("density", "lensing"): {"color": "#8e44ad", "lw": 1.5, "label": "Density×Lensing"},
    ("density", "rsd"): {"color": "#2e8b57", "lw": 1.5, "label": "Density×RSD"},
}
_FALLBACK_COLORS = ["#d98c1f", "#b5495b", "#7f7f7f", "#9c755f", "#e377c2"]
ELL_MAX_PLOT = 300


def term_style(name: str, n: int) -> dict[str, Any]:
    """Style of a term-pair label (``"rsd-lensing"``), with a muted fallback."""
    key = tuple(
        sorted("lensing" if t == "magnification" else t for t in name.split("-"))
    )
    if key in TERM_STYLE:
        return TERM_STYLE[key]
    return {
        "color": _FALLBACK_COLORS[n % len(_FALLBACK_COLORS)],
        "lw": 1.5,
        "label": name,
    }


def plot_decomposition(slots: ct.Cl, g: str, bbh: str) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharex=True, sharey=True)
    keep = ells <= ELL_MAX_PLOT
    x = ells[keep]
    handles: dict[str, Any] = {}
    for ax, (title, a, b) in zip(
        axes,
        [
            ("Galaxy – Galaxy", g, g),
            ("BBH – BBH", bbh, bbh),
            ("Galaxy – BBH", g, bbh),
        ],
    ):
        i, j = labels.index(a), labels.index(b)
        sigma = np.sqrt(cl_variance[:, i, j])[keep]
        signal = np.abs(cl_signal[:, i, j])[keep]
        ax.fill_between(x, signal - sigma, signal + sigma, color="0.85", zorder=0)
        for n, (name, c) in enumerate(term_contributions(slots, a, b)):
            style = term_style(name, n)
            (line,) = ax.plot(
                x,
                np.abs(c)[keep],
                ls="--" if np.mean(c) < 0 else "-",
                color=style["color"],
                lw=style["lw"],
            )
            handles.setdefault(style["label"], line)
        (total,) = ax.plot(x, signal, "k", lw=1)
        handles.setdefault("Total", total)
        ax.set(title=title, xlabel=r"$\ell$", yscale="log")
    axes[0].set(ylabel=r"$C_\ell$", xlim=(x[0], x[-1]), ylim=(1e-10, 1e-3))
    fig.suptitle(f"{g}, {bbh}", y=0.99)
    fig.legend(
        list(handles.values()),
        list(handles),
        ncol=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        frameon=True,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.85))
    return fig


if settings.make_plots:
    slots = jax.jit(model.cl_slots)(fiducial_params)
    plot_decomposition(slots, "g.9", "bbh.9").savefig(
        settings.output_dir / "cl_decomposition.pdf", dpi=300
    )

# %% [markdown]
# ## Fisher matrices
#
# One `jacfwd` through the whole model gives $\partial_a C_\ell$ for every
# observable; the AA (galaxies), BB (BBH) and joint matrices are then masks of
# the same Jacobian. A survey-only matrix has zero rows for the other survey's
# biases, so those are fixed. AB and AA+AB (cross-spectra only) need a
# selected-spectra likelihood and are not computed yet.


# %%
def inversion_summary(diagnostics: xr.Dataset) -> dict[str, float | int | bool]:
    """Scalar summary of the ``fimx.inv`` diagnostics, plus the extreme eigenvalues."""
    eigenvalues = diagnostics["eigenvalues"].values
    return {
        "condition_number": float(diagnostics["condition_number"]),
        "residual": float(diagnostics["residual"]),
        "rank": int(diagnostics["rank"]),
        "positive_definite": bool(diagnostics["positive_definite"]),
        "eigenvalue_min": float(eigenvalues[0]),
        "eigenvalue_max": float(eigenvalues[-1]),
    }


def fix_matching(F: xr.DataArray, glob: str) -> xr.DataArray:
    """Hold the parameters matching ``glob`` fixed."""
    return fimx.fix(F, ct.matching(F.row.values.tolist(), glob))


fisher_results: dict[str, xr.DataArray] = {}
if settings.fisher:
    t0 = time.perf_counter()
    jac = ct.jacobian(lambda th: model.cl(reparam(th)), theta)
    jax.block_until_ready(jac)  # dispatch is asynchronous
    logger.info(
        "Jacobian (%d parameters) in %.1f s", len(jac[-1]), time.perf_counter() - t0
    )

    def labelled(observables: str | None = None) -> xr.DataArray:
        F = ct.fisher_from_jacobian(jac, covariance, observables=observables)
        return ct.to_fimx(F, jac[-1])

    fisher_results = {
        "joint": labelled(),
        "AA": fimx.fix(labelled("g*"), ct.matching(jac[-1], "b_bbh*", "bphi_bbh*")),
        "BB": fimx.fix(labelled("bbh*"), ct.matching(jac[-1], "b_g*", "bphi_g*")),
    }

# Retain full matrices for free-response/prior experiments. At fNL=0, bphi
# derivatives vanish; fix responses before the default Cholesky inversion.
full_fisher_results = fisher_results
fisher_results = {
    label: fix_matching(result, "bphi_*")
    for label, result in full_fisher_results.items()
}

fiducial_values = dict(zip(ct.path_names(theta), np.asarray(ravel_pytree(theta)[0])))
# Cholesky (fimx's default) fails loudly on a matrix that is not positive
# definite, where a plain inverse would return one anyway.
inverses = {
    label: fimx.inv(r, method="cholesky", return_diagnostics=True)
    for label, r in fisher_results.items()
}
covariances = {label: covariance for label, (covariance, _) in inverses.items()}
diagnostics = {
    label: inversion_summary(summary) for label, (_, summary) in inverses.items()
}
# Marginalized errors from the covariances above, not a second inversion.
marginalized_errors = {
    label: dict(
        zip(
            covariance.row.values.tolist(),
            np.sqrt(np.diag(covariance.values)),
            strict=True,
        )
    )
    for label, covariance in covariances.items()
}
uncertainties = pd.DataFrame(
    [
        {
            "matrix": label,
            "parameter": name,
            "value": fiducial_values[name],
            "fixed_uncertainty": 1.0 / np.sqrt(result.values[i, i]),
            "marginalized_uncertainty": marginalized_errors[label][name],
        }
        for label, result in fisher_results.items()
        for i, name in enumerate(result.row.values.tolist())
    ],
    # Explicit columns keep the empty table (fisher = false) well-formed.
    columns=[
        "matrix",
        "parameter",
        "value",
        "fixed_uncertainty",
        "marginalized_uncertainty",
    ],
)
pd.DataFrame(diagnostics).T

# %%
uncertainties[~uncertainties["parameter"].str.startswith("b_")]

# %% [markdown]
# ## Outputs
#
# `results.h5` holds the spectra and the SNR, with the settings in its
# attributes. Each Fisher matrix is its own HDF5 file,
# `<output_dir name>_<label>.h5`, written with `fimx.io.save_dataset` (`fisher`,
# `covariance` and `fiducials`); the Snakefile labels `fimx plot` overlays with
# `--analysis-label`. The `fimx.inv` diagnostics of each matrix go
# to `metadata.json`, which is written last: the Snakefile treats it as the
# completion marker.


# %%
def git_output(*args: str) -> str | None:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT_DIR,
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None
    return completed.stdout.strip()


git_commit = git_output("rev-parse", "HEAD")
git_dirty = bool(git_output("status", "--porcelain"))
string_dtype = h5py.string_dtype()

pd.concat([galaxy_bins.assign(group="g"), bbh_bins.assign(group="bbh")]).to_csv(
    settings.output_dir / "bins.csv"
)
uncertainties.to_csv(settings.output_dir / "multitracer_uncertainties.csv", index=False)

with h5py.File(settings.output_dir / "results.h5", "w") as f:
    f.attrs["run_id"] = run_id
    f.attrs["config_hash"] = config_hash
    f.attrs["settings_json"] = settings_json
    f.attrs["git_commit"] = git_commit or ""
    f.attrs["git_dirty"] = git_dirty
    f.create_dataset("ells", data=ells)
    f.create_dataset("labels", data=np.array(labels, dtype=object), dtype=string_dtype)
    f.create_dataset("cl_signal", data=cl_signal)
    f.create_dataset("cl_noise", data=cl_noise)
    f.create_dataset("snr_squared_summed", data=snr_squared_summed)

COSMO_LATEX = {
    "cosmo.H0": r"H_0",
    "cosmo.Omega_m": r"\Omega_\mathrm{m}",
    "cosmo.omega_b": r"\Omega_\mathrm{b} h^2",
    "cosmo.A_s": r"A_\mathrm{s}",
    "cosmo.n_s": r"n_\mathrm{s}",
    "cosmo.fNL": r"f_\mathrm{NL}",
}

BIAS_LATEX = {
    **{
        f"bphi_{population}.{i}": rf"b_{{\phi,{population},{i + 1}}}"
        for population in ("g", "bbh")
        for i in range(len(tracers[population]))
    },
    **{f"b_g.{index}": rf"b_{{g,{index + 1}}}" for index in range(len(tracers["g"]))},
    **{
        f"b_bbh.{index}": rf"b_{{GW,{index + 1}}}"
        for index in range(len(tracers["bbh"]))
    },
}
LATEX_SYMBOLS = COSMO_LATEX | BIAS_LATEX


def latex_label(name: str) -> str:
    """LaTeX axis label (without ``$``) for a parameter path name."""
    return LATEX_SYMBOLS.get(name, name.replace("_", r"\_"))


fiducials = xr.DataArray(
    np.asarray(ravel_pytree(theta)[0]),
    dims="row",
    coords={"row": list(ct.path_names(theta))},
)
for label, result in fisher_results.items():
    fimx.io.save_dataset(
        settings.output_dir / f"{settings.output_dir.name}_{label}.h5",
        result,
        covariance=covariances[label],
        fiducials=fiducials.sel(row=result.row),
        labels=[latex_label(name) for name in result.row.values.tolist()],
    )

metadata = {
    "run_id": run_id,
    "created_at": datetime.now(UTC).isoformat(),
    "config_hash": config_hash,
    "config_file": str(settings.config_file) if settings.config_file else None,
    "output_dir": str(settings.output_dir),
    "integrator": type(integrator).__name__,
    "git_commit": git_commit,
    "git_dirty": git_dirty,
    "labels": list(labels),
    "parameter_names": {
        label: r.row.values.tolist() for label, r in fisher_results.items()
    },
    "matrix_labels": list(fisher_results),
    "diagnostics": diagnostics,
}
(settings.output_dir / "metadata.json").write_text(
    json.dumps(metadata, indent=2) + "\n"
)
logger.info("Wrote run %s to %s", run_id, settings.output_dir)

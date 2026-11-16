# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # LSST 3×2pt + BBH: local PNG with corrtracers v1
#
# Survey inputs follow [2312.16289](https://arxiv.org/pdf/2312.16289), Tables 1
# and 3. This is a **linear-power, flat ΛCDM** forecast, not a numerical
# reproduction of the paper's Halofit results. No CMB lensing or wCDM is used.
# The v0 source and configuration remain in `notebooks/legacy/` and
# `config/fisher_3x2pt_bbh_fnl.toml` respectively.
#
# ```bash
# uv run --group notebooks python notebooks/fisher_3x2pt_bbh_fnl.py \
#     --config config/lsst_bbh/fixed.toml
# ```
#
# Table densities set noise directly: selecting and normalizing a window never
# reduces the tabulated counts a second time. LSST lens edges are inferred from
# table peak midpoints: the paper's equipopulation wording is inconsistent with
# its varying lens densities. Source edges are Smail quantiles on [0, 4].
# GW edges are SFR-volume quantiles within [0, .5], [.4, 1.3], [1.3, 3]. The
# last block starts at 1.3 to continue Setup 2 (the prose also mentions 1).
# Table 3 is authoritative: 3/12/19 bins, rather than the prose's 20 in Setup 3.
# Gaussian selection probabilities smooth the bins; these approximate the
# paper's convolution and subsequent Smail fits, which are not supplied.
# True-z grids extend to 6 with zero endpoints, retaining the smoothed tails.
# Galaxy and shear windows, and by default the GW ones (`bbh_window = "redshift"`,
# `NumberCounts`), are frozen at the fiducial cosmology, including the
# distance-to-redshift error. With `bbh_window = "luminosity_distance"` the GW bins
# are instead fixed in d_L (same fiducial edges, Gaussian sigma_dL = f d_L, the
# exact pre-image of the redshift-space sigma) and use `DistanceCounts`, so their
# redshift footprint moves with H0 and Omega_m, as in `euclid_bbh.py`.
#
# Default: Limber, density + PNG for counts, shear for sources. FFTLog, RSD,
# magnification and localization damping are optional extensions. Magnification
# uses explicitly configured constant slopes, not additional paper assumptions.

# %% [markdown]
# ## Imports

# %%
from __future__ import annotations

import argparse
import builtins
import hashlib
import json
import logging
import os
import subprocess
import tomllib
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

# A Python script run should not wait for plot windows; Jupyter retains its
# interactive backend. An explicitly selected backend is still respected.
if __name__ == "__main__" and not hasattr(builtins, "get_ipython"):
    os.environ.setdefault("MPLBACKEND", "Agg")

import fimx
import fimx.io
import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from cosmograd import EisensteinHu, FlatLCDM
from jax.flatten_util import ravel_pytree
from pydantic import AliasChoices, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from scipy.integrate import cumulative_trapezoid
from scipy.special import erf

import corrtracers as ct

jax.config.update("jax_enable_x64", True)
logger = logging.getLogger("lsst_bbh")
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if not (ROOT / "config").is_dir():
    ROOT = ROOT.parent
ARCMIN2_SR = (np.pi / (180 * 60)) ** 2
# Detections per year assumed by the paper for each GW setup (Sec. 3.2); Table 3
# densities correspond to these rates over ten years.
PAPER_BBH_RATE = {1: 1e4, 2: 1e5, 3: 1e6}
LIMITATIONS = [
    "Linear native EH98 power, massless neutrinos, flat LCDM; paper uses Halofit.",
    "Lens edges inferred from table centers despite equipopulation wording and varying densities.",
    "True-z grid [0,6], zero padded; source quantiles on [0,4]; GW block quantiles on [0,.5], [.4,1.3], [1.3,3].",
    "Table 3 overrides prose: 3/12/19 GW bins and tabulated bias/density/cuts.",
    "Gaussian selection windows approximate convolution and unpublished Smail fits; frozen under differentiation (GW windows are fixed in d_L instead when bbh_window = luminosity_distance).",
    "PNG response treatment (fixed, flat-marginalized or Gaussian prior) set by bphi_treatment; at fNL=0 the bphi rows vanish, so only a fixed or prior treatment is invertible. Full response Fisher saved without inversion.",
]


# %% [markdown]
# ## Settings and run identification
#
# Edit the configuration or replace `settings` here before running later cells.


# %%
DEFAULT_CONFIG = ROOT / "config/lsst_bbh/fixed.toml"


class Settings(BaseSettings):
    """Static notebook configuration; no finite-difference forecast settings.

    Read from a TOML file (``--config``, default
    ``config/lsst_bbh/fixed.toml``). Unknown keys and out-of-range
    values raise a ``ValidationError``. ``--output-dir`` overrides
    ``output_dir``; both ``--config`` and ``--output-dir`` have defaults, so the
    notebook also runs unmodified in Jupyter.

    Parameters
    ----------
    bbh_setup : {1, 2, 3}
        Cumulative GW survey setup from Table 3. Defaults to 3. Older
        TOMLs may use ``setup``. If both keys are set, ``bbh_setup`` takes precedence.
    integrator : {"limber", "fftlog"}
        Angular power spectrum integrator.
    n_z, n_chi, n_k : int
        Grid sizes; at least 32 nodes each.
    f_sky_lsst : float
        LSST sky fraction, in ``(0, 1]``.
    ell_min_lsst : int
        Minimum LSST multipole, in ``[2, 217]``.
    validation_ell_max : int or None
        Smoke-test multipole cap; must retain some LSST modes (>= 50).
    bphi_treatment : {"fixed", "marginalized", "prior"}
        PNG response treatment in the constraints. ``"fixed"`` holds every
        ``bphi`` at its fiducial value, ``"marginalized"`` leaves them free with
        a flat prior, and ``"prior"`` marginalizes with an independent Gaussian
        prior of relative width ``bphi_prior_rel`` on each ``bphi``.
    bphi_prior_rel : float or None
        Gaussian prior width as a fraction of ``|bphi|`` per bin; required for
        (and only allowed with) ``bphi_treatment = "prior"``.
    bbh_rate_per_year : float or None
        BBH detections per year. ``None`` keeps the paper's rate for the setup
        (``PAPER_BBH_RATE``). Table 3 densities are rescaled linearly, so the
        windows and their relative counts are unchanged; only shot noise moves.
    bbh_window : {"redshift", "luminosity_distance"}
        Space in which the GW bins are fixed. ``"redshift"`` freezes them at the
        fiducial cosmology (``NumberCounts``). ``"luminosity_distance"`` fixes
        them in :math:`d_L` (``DistanceCounts``), so their redshift footprint
        responds to H0 and Omega_m. RSD and magnification keep their redshift-space
        forms in this mode.
    """

    model_config = SettingsConfigDict(
        env_prefix="LSST_BBH_", env_prefix_target="all", extra="forbid", frozen=True
    )

    bbh_setup: int = Field(
        3, strict=True, ge=1, le=3, validation_alias=AliasChoices("bbh_setup", "setup")
    )
    output_dir: str = "outputs/lsst_bbh"
    h: float = 0.71
    Omega_b: float = 0.0448
    Omega_c: float = 0.22
    sigma8: float = 0.8
    n_s: float = 0.963
    fNL: float = 0.0
    f_sky_lsst: float = Field(0.3466, gt=0, le=1)
    ell_min_lsst: int = Field(50, ge=2, le=217)
    n_z: int = Field(2048, ge=32)
    n_chi: int = Field(2048, ge=32)
    n_k: int = Field(512, ge=32)
    ell_batch_size: int = 8
    integrator: Literal["limber", "fftlog"] = "limber"
    fftlog_bias: float = -0.3
    include_rsd: bool = False
    include_magnification: bool = False
    magnification_s_g: float = 0.4
    magnification_s_bbh: float = 0.0
    apply_damping: bool = False
    localization_deg2: float = 200.0
    fisher: bool = True
    make_plots: bool = True
    # Explicit smoke-test cap only; production uses all table multipoles.
    validation_ell_max: int | None = Field(None, ge=50)
    bphi_treatment: Literal["fixed", "marginalized", "prior"] = "fixed"
    bphi_prior_rel: float | None = Field(None, gt=0)
    bbh_rate_per_year: float | None = Field(None, gt=0)
    bbh_window: Literal["redshift", "luminosity_distance"] = "redshift"

    @model_validator(mode="after")
    def _check_bphi_prior(self) -> Settings:
        if (self.bphi_treatment == "prior") != (self.bphi_prior_rel is not None):
            raise ValueError("bphi_prior_rel is required iff bphi_treatment='prior'")
        return self

    @classmethod
    def from_toml(cls, path: str | Path, **overrides: Any) -> Settings:
        """Validate a TOML file, with keyword ``overrides`` taking precedence."""
        if "setup" in overrides:
            overrides.setdefault("bbh_setup", overrides.pop("setup"))
        with Path(path).open("rb") as f:
            return cls.model_validate({**tomllib.load(f), **overrides})

    @classmethod
    def from_cli(cls, args: Sequence[str] | None = None) -> Settings:
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        # Decoupled from the TOML so a workflow can route outputs per run.
        parser.add_argument("--output-dir", type=Path, default=None)
        parsed, _ = parser.parse_known_args(args=args)
        logger.info("Loading settings from %s", parsed.config)
        overrides = (
            {} if parsed.output_dir is None else {"output_dir": str(parsed.output_dir)}
        )
        return cls.from_toml(parsed.config, **overrides)


# %%
settings = Settings.from_cli()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
directory = Path(settings.output_dir)
directory.mkdir(parents=True, exist_ok=True)
settings_json = json.dumps(settings.model_dump(mode="json"), sort_keys=True)
config_hash = hashlib.sha256(settings_json.encode()).hexdigest()[:12]
run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + config_hash
logger.info("Building BBH setup %s (%s)", settings.bbh_setup, run_id)


# %% [markdown]
# ## Tables and normalized host-side windows
#
# LSST table endpoints are inclusive; strict GW cuts become 3..29, 3..59,
# 3..89 or 3..56. Densities are arcmin⁻², integrated over each bin (GW: ten
# years); conversion to sr⁻¹ is independent of window area.

# %%
LENS = np.array(
    [
        [0.255, 2.63, 1.09, 217],
        [0.355, 3.54, 1.15, 294],
        [0.455, 4.10, 1.21, 369],
        [0.545, 4.32, 1.27, 432],
        [0.645, 4.29, 1.33, 499],
        [0.745, 4.08, 1.40, 562],
        [0.845, 3.76, 1.46, 622],
        [0.945, 3.39, 1.53, 679],
        [1.045, 2.99, 1.60, 732],
        [1.145, 2.60, 1.67, 783],
    ]
)
GW_PEAK = np.array(
    [
        0.27,
        0.36,
        0.43,
        0.48,
        0.59,
        0.70,
        0.79,
        0.86,
        0.93,
        0.98,
        1.04,
        1.25,
        1.43,
        1.60,
        1.75,
        1.91,
        2.06,
        2.22,
        2.40,
    ]
)
GW_BIAS = np.array(
    [
        1.31,
        1.44,
        1.48,
        1.57,
        1.60,
        1.64,
        1.69,
        1.73,
        1.77,
        1.80,
        1.83,
        1.94,
        2.03,
        2.11,
        2.19,
        2.26,
        2.33,
        2.50,
        2.58,
    ]
)


def normalized(z, nz):
    """Normalize a host-side redshift density to unit integral."""
    norm = np.trapezoid(nz, z)
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError("Empty or nonfinite window")
    return nz / norm


def quantile_edges(z, density, lo, hi, n):
    """Integrate on a dense host grid including both exact block endpoints."""
    grid = np.linspace(lo, hi, 16385)
    cdf = cumulative_trapezoid(np.interp(grid, z, density), grid, initial=0)
    return np.interp(np.linspace(0, 1, n + 1), cdf / cdf[-1], grid)


def gaussian_selection(z, lo, hi, sigma):
    """Probability of assignment to a bin at each true redshift."""
    return np.clip(
        0.5
        * (erf((hi - z) / (np.sqrt(2) * sigma)) - erf((lo - z) / (np.sqrt(2) * sigma))),
        0,
        1,
    )


def calibrate_amplitude(s, power):
    r"""Match sigma8 via :math:`\int d\ln k\,k^3 P(k)W^2(8k/h)/(2\pi^2)`.

    Only the fiducial amplitude is calibrated. Runtime amplitudes remain free;
    varying cosmology does not renormalize the power back to fixed sigma8.
    """
    fid = dict(
        h=s.h,
        omega_b=s.Omega_b * s.h**2,
        omega_cdm=s.Omega_c * s.h**2,
        n_s=s.n_s,
        ln10As=np.log(21.0),
    )
    k = np.geomspace(K_RANGE[0], K_RANGE[1], 8192)
    x = 8 * k / s.h
    w = np.where(
        x < 0.01, 1 - x * x / 10 + x**4 / 280, 3 * (np.sin(x) - x * np.cos(x)) / x**3
    )

    def sigma():
        return float(
            np.sqrt(
                np.trapezoid(
                    k**3
                    * np.asarray(power(fid).linear_matter_power_spectrum(k, 0.0))
                    * w**2,
                    np.log(k),
                )
                / (2 * np.pi**2)
            )
        )

    # Emulator amplitude scaling is approximately, not exactly, linear.
    for _ in range(5):
        fid["ln10As"] += 2 * np.log(s.sigma8 / sigma())
    measured = sigma()
    if not np.isclose(measured, s.sigma8, rtol=1e-6):
        raise ValueError(f"sigma8 calibration did not converge: {measured}")
    return fid, {
        "sigma8_integral": measured,
        "k_range": list(K_RANGE),
        "A_s": float(np.exp(fid["ln10As"]) * 1e-10),
    }


def prepare_windows(s: Settings, state):
    """Prepare frozen redshift grids, normalized windows and survey bins."""
    # Dense host preparation avoids quantile edges depending on runtime grids.
    host_z = np.linspace(0, 6, 49153)
    z = np.linspace(0, 6, s.n_z)
    lens_density = z**2 * np.exp(-((z / 0.26) ** 0.9))
    source_density = z**2 * np.exp(-((z / 0.11) ** 0.68))
    source_host = host_z**2 * np.exp(-((host_z / 0.11) ** 0.68))
    sfr = (1 + host_z) ** 2.6 / (1 + ((1 + host_z) / 3.2) ** 6.2)
    host_chi = np.asarray(state.background.comoving_distance(host_z))
    host_hubble = np.asarray(state.background.hubble_parameter(host_z))
    gw_host = sfr * host_chi**2 / host_hubble / (1 + host_z)
    lens_edges = np.r_[0.205, (LENS[:-1, 0] + LENS[1:, 0]) / 2, 1.195]
    source_edges = quantile_edges(host_z, source_host, 0, 4, 5)
    n_gw = {1: 3, 2: 12, 3: 19}[s.bbh_setup]
    blocks = [(0, 0.5, 3), (0.4, 1.3, 9), (1.3, 3, 7)][: s.bbh_setup]
    edges = [quantile_edges(host_z, gw_host, lo, hi, n) for lo, hi, n in blocks]
    gw_edges = [(a, b) for edge in edges for a, b in zip(edge[:-1], edge[1:])]
    rate = s.bbh_rate_per_year or PAPER_BBH_RATE[s.bbh_setup]
    gw_density = (
        np.r_[np.full(3, 1.14e-5), np.full(9, 1.6e-5), np.full(7, 4.2e-5)][:n_gw]
        * 10 ** (s.bbh_setup - 1)
        * rate
        / PAPER_BBH_RATE[s.bbh_setup]
    )
    gw_lmax = np.full(n_gw, {1: 29, 2: 59, 3: 89}[s.bbh_setup])
    gw_lmax[12:] = 56
    fractional_error = 0.05 if s.bbh_setup == 3 else 0.13
    chi = np.asarray(state.background.comoving_distance(z))
    sigma_gw = (
        fractional_error
        * (1 + z)
        * chi
        / (chi + (1 + z) / np.asarray(state.background.hubble_parameter(z)))
    )
    rows, windows = [], {"g": [], "shear": [], "bbh": []}
    grids = {"g": z, "shear": z, "bbh": z}

    # In luminosity-distance mode the GW bins keep the fiducial z-quantile edges
    # but live on a d_L grid: dN/dd_L = dN/dz / (dd_L/dz), dd_L/dz = chi + (1+z)/H,
    # and the Gaussian error is sigma_dL = f d_L, the pre-image of the sigma_z above.
    dl_mode = s.bbh_window == "luminosity_distance"
    host_dl = (1 + host_z) * host_chi
    if dl_mode:
        grids["bbh"] = np.linspace(0, host_dl[-1], s.n_z)
        gw_base_dl = np.interp(
            grids["bbh"], host_dl, gw_host / (host_chi + (1 + host_z) / host_hubble)
        )

    def add(
        group, i, peak, density, bias, lo, hi, lmin, lmax, base, sigma, dl_edges=None
    ):
        # Zero padding keeps moving cosmology queries away from hard nonzero
        # endpoints. Source photo-z edges still end at 4; true-z tails extend to 6.
        grid = grids[group]
        a, b = (lo, hi) if dl_edges is None else dl_edges
        selected = base * gaussian_selection(grid, a, b, np.maximum(sigma, 1e-12))
        selected[[0, -1]] = 0.0
        nz = normalized(grid, selected)
        windows[group].append(nz)
        rows.append(
            dict(
                label=f"{group}.{i}",
                group=group,
                z_peak=peak,
                z_min=lo,
                z_max=hi,
                **({} if dl_edges is None else dict(dl_min=a, dl_max=b)),
                n_arcmin2=density,
                n_sr=density / ARCMIN2_SR,
                N_bin=density
                / ARCMIN2_SR
                * 4
                * np.pi
                * (1.0 if group == "bbh" else s.f_sky_lsst),
                sigma_e=0.26 if group == "shear" else 0.0,
                bias=bias,
                ell_min=lmin,
                ell_max=lmax,
                sigma_dl=fractional_error if group == "bbh" else 0.0,
            )
        )

    for i, (peak, density, bias, lmax) in enumerate(LENS):
        add(
            "g",
            i,
            peak,
            density,
            bias,
            lens_edges[i],
            lens_edges[i + 1],
            s.ell_min_lsst,
            int(lmax),
            lens_density,
            0.03 * (1 + z),
        )
    for i, peak in enumerate([0.335, 0.585, 0.855, 1.195, 1.675]):
        add(
            "shear",
            i,
            peak,
            5.4,
            0.0,
            source_edges[i],
            source_edges[i + 1],
            s.ell_min_lsst,
            500,
            source_density,
            0.05 * (1 + z),
        )
    for i, (lo, hi) in enumerate(gw_edges):
        add(
            "bbh",
            i,
            GW_PEAK[i],
            gw_density[i],
            GW_BIAS[i],
            lo,
            hi,
            3,
            int(gw_lmax[i]),
            gw_base_dl if dl_mode else np.interp(z, host_z, gw_host),
            fractional_error * grids["bbh"] if dl_mode else sigma_gw,
            dl_edges=tuple(np.interp([lo, hi], host_z, host_dl)) if dl_mode else None,
        )
    bins = pd.DataFrame(rows).set_index("label", drop=False)
    return z, bins, windows, grids


def windows_in_z(s: Settings, state, z, windows, grids):
    r"""Windows on the redshift grid ``z``, for plotting and comparison.

    Redshift-space windows pass through. Luminosity-distance GW windows are mapped
    with the fiducial :math:`d_L(z)`, :math:`n(z) = n(d_L)\,(\chi + (1+z)/H)`.
    """
    if s.bbh_window == "redshift":
        return windows
    chi = np.asarray(state.background.comoving_distance(z))
    jacobian = chi + (1 + z) / np.asarray(state.background.hubble_parameter(z))
    bbh = [
        normalized(z, np.interp((1 + z) * chi, grids["bbh"], w) * jacobian)
        for w in windows["bbh"]
    ]
    return {**windows, "bbh": bbh}


def build_tracers(s: Settings, grids, bins, windows):
    """Construct tracers with the configured count terms, noise and beams.

    ``grids`` holds the native grid of each group's windows (redshift, or
    luminosity distance for GW bins with ``bbh_window = "luminosity_distance"``).
    """
    if s.bbh_window == "luminosity_distance" and (
        s.include_rsd or s.include_magnification
    ):
        logger.info(
            "GW RSD/magnification keep their redshift-space forms in DistanceCounts."
        )
    tracers: dict[str, list] = {g: [] for g in windows}
    for row in [SimpleNamespace(**r) for r in bins.to_dict("records")]:
        i = len(tracers[row.group])
        nz = windows[row.group][i]
        grid = grids[row.group]
        if row.group == "shear":
            tracer = ct.WeakLensing(grid, nz, noise=ct.noise.Shape(0.26, row.n_sr))
        else:
            terms: dict[str, ct.Term] = {
                "density": ct.Density(),
                "png": ct.PNG(bphi=float(ct.bias.universal_bphi(row.bias, p=1.0))),
            }
            if s.include_rsd:
                terms["rsd"] = ct.RSD()
            if s.include_magnification:
                terms["magnification"] = ct.Magnification(
                    s=s.magnification_s_g if row.group == "g" else s.magnification_s_bbh
                )
            beam = (
                ct.beam.SkyLocalization(s.localization_deg2)
                if s.apply_damping and row.group == "bbh"
                else None
            )
            counts = (
                ct.DistanceCounts
                if row.group == "bbh" and s.bbh_window == "luminosity_distance"
                else ct.NumberCounts
            )
            tracer = counts(
                grid,
                nz,
                terms,
                ct.bias.Linear(row.bias),
                noise=ct.noise.Shot(row.n_sr),
                beam=beam,
            )
        tracers[row.group].append(tracer)
    return tracers


# %% [markdown]
# ## Cosmology and amplitude calibration
#
# Calibrate the fiducial amplitude once; runtime cosmological amplitudes remain free.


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
            n_eff=3.044,
        )
    )


K_RANGE = (1e-5, 1e3)
fid, calibration = calibrate_amplitude(settings, cosmology)
state = cosmology(fid)


# %% [markdown]
# ## Redshift windows
#
# The bin table and normalized windows are available for inspection before model construction.

# %%
z, bins, windows, grids = prepare_windows(settings, state)
bins


# %% [markdown]
# ## Tracers
#
# Count tracers include density and PNG, plus the configured optional terms.

# %%
tracers = build_tracers(settings, grids, bins, windows)


# %% [markdown]
# ## Model and parameter mapping
#
# Only the forecast parameters are traced; the grids, multipoles and model are static.

# %%
integrator = (
    ct.Limber(
        n_chi=settings.n_chi, n_k=settings.n_k, ell_batch_size=settings.ell_batch_size
    )
    if settings.integrator == "limber"
    else ct.FFTLog(
        n_chi=settings.n_chi,
        bias=settings.fftlog_bias,
        ell_batch_size=settings.ell_batch_size,
    )
)
ellmax = (
    783
    if settings.validation_ell_max is None
    else min(783, settings.validation_ell_max)
)
ells = np.arange(2, ellmax + 1)
model = ct.Model(
    tracers, ells, cosmology, integrator, fiducial=fid, k_range=(1e-5, 1e3)
)
theta: dict[str, Any] = {
    "cosmo": {
        "h": jnp.asarray(settings.h),
        "Omega_b": jnp.asarray(settings.Omega_b),
        "Omega_c": jnp.asarray(settings.Omega_c),
        "ln1e9As": jnp.asarray(fid["ln10As"] - np.log(10)),
        "n_s": jnp.asarray(settings.n_s),
        "fNL": jnp.asarray(settings.fNL),
    }
}
for g in ("g", "bbh"):
    theta[f"b_{g}"] = jnp.asarray(bins.loc[bins.group == g, "bias"].to_numpy())
    theta[f"bphi_{g}"] = ct.bias.universal_bphi(theta[f"b_{g}"], p=1.0)


def reparam(th):
    c = th["cosmo"]
    params = model.default_params()
    params["cosmo"] = dict(
        h=c["h"],
        omega_b=c["Omega_b"] * c["h"] ** 2,
        omega_cdm=c["Omega_c"] * c["h"] ** 2,
        ln10As=c["ln1e9As"] + jnp.log(10.0),
        n_s=c["n_s"],
    )
    params["fNL"] = c["fNL"]
    for g in ("g", "bbh"):
        for i, entry in enumerate(params["tracers"][g]):
            entry["b"] = th[f"b_{g}"][i]
            entry["terms"]["png"]["bphi"] = th[f"bphi_{g}"][i]
    return params


covariance = ct.GaussianCovariance(
    f_sky={"g": settings.f_sky_lsst, "shear": settings.f_sky_lsst, "bbh": 1.0},
    ell_ranges={
        r["label"]: (r["ell_min"], r["ell_max"]) for r in bins.to_dict("records")
    },
)

# Convenient bundle for numerical helpers; all analysis objects also live above.
work = dict(
    model=model,
    theta=theta,
    reparam=reparam,
    covariance=covariance,
    bins=bins,
    z=z,
    windows=windows,
    grids=grids,
    windows_z=windows_in_z(settings, state, z, windows, grids),
    calibration=calibration,
    settings=settings,
)
# %% [markdown]
# ## Derivatives and bias policy
#
# The basis is h, Omega_b, Omega_c, ln(10⁹ A_s), n_s, fNL plus independent
# linear biases and PNG responses per count bin. Physical densities and
# ln(10¹⁰ A_s) are computed inside a pure JAX map. Universality (p=1) initializes
# bphi only; varying b never changes bphi. At fNL=0 response derivatives vanish;
# away from zero a simultaneous free fNL/response fit is degenerate.
# One ct.jacobian per setup feeds gg-only, LSST, GW and joint selections. Survey-only
# matrices fix irrelevant population parameters. Default constraints fix bphi,
# then compare linear biases marginalized or fixed. Full Fisher matrices keep
# responses and are saved separately without inversion. Cholesky failures are
# reported and saved; there is no pseudoinverse fallback.
#
# The ``bphi_treatment`` setting selects fixed, flat-marginalized or
# Gaussian-prior bphi per run (one config file each). At fNL=0 the bphi rows
# vanish, so flat marginalization fails and a prior leaves sigma(fNL) unchanged;
# use a nonzero fiducial fNL for the marginalized and prior runs.


# %%
def fix_patterns(matrix, *patterns):
    """Fix only parameter names present in this labeled matrix."""
    names = ct.matching(matrix.row.values.tolist(), *patterns)
    return fimx.fix(matrix, names) if names else matrix


CONSISTENCY_TOL = 1e-3  # relative ``F C F = F`` error; matches fimx.io save check


def invert(matrix):
    """Cholesky covariance and scalar diagnostics, or an explicit failure."""
    eig = np.linalg.eigvalsh(matrix.values)
    info = {
        "eigenvalue_min": float(eig[0]),
        "eigenvalue_max": float(eig[-1]),
        "rank": int(np.linalg.matrix_rank(matrix.values)),
        "condition_number": float(np.linalg.cond(matrix.values)),
        "positive_definite": bool(eig[0] > 0),
    }
    try:
        cov, diag = fimx.inv(matrix, method="cholesky", return_diagnostics=True)
        if not np.isfinite(cov.values).all() or np.any(np.diag(cov.values) <= 0):
            raise ValueError("Cholesky returned nonfinite or nonpositive covariance")
        # Near-singular matrices (e.g. flat bphi with fNL-bphi degeneracy) can
        # pass Cholesky yet return a numerically meaningless inverse.
        consistency = np.max(
            np.abs(matrix.values @ cov.values @ matrix.values - matrix.values)
        ) / np.max(np.abs(matrix.values))
        info["consistency_error"] = float(consistency)
        if consistency > CONSISTENCY_TOL:
            raise ValueError(f"Inverse inconsistent with Fisher: {consistency:.2e}")
        info.update(status="ok", residual=float(diag["residual"]))
        return cov, info
    except (ValueError, np.linalg.LinAlgError) as error:
        info.update(status="failed", error=str(error))
        logger.warning("Cholesky failed: %s", error)
        return None, info


def fiducial_values(theta):
    """Fiducial parameter values labeled by flattened path name."""
    return xr.DataArray(
        np.asarray(ravel_pytree(theta)[0]),
        dims="row",
        coords={"row": list(ct.path_names(theta))},
    )


def add_gaussian_prior(matrix, fiducials, rel_width, *patterns):
    r"""Add :math:`1/\sigma_i^2` with :math:`\sigma_i = r|x_i|` to the diagonal.

    Only parameters present in ``matrix`` and matching ``patterns`` are touched.
    """
    names = ct.matching(matrix.row.values.tolist(), *patterns)
    out = matrix.copy(deep=True)
    values = np.array(out.values)
    for name in names:
        i = matrix.row.values.tolist().index(name)
        sigma = rel_width * abs(float(fiducials.sel(row=name)))
        if sigma == 0:
            raise ValueError(f"Zero fiducial for {name}: relative prior undefined")
        values[i, i] += 1.0 / sigma**2
    out.values = values
    return out


def treat_bphi(matrix, settings, fiducials):
    """Apply the configured ``bphi`` treatment to a full-response Fisher matrix."""
    if settings.bphi_treatment == "fixed":
        return fix_patterns(matrix, "bphi_*")
    if settings.bphi_treatment == "prior":
        return add_gaussian_prior(matrix, fiducials, settings.bphi_prior_rel, "bphi_*")
    return matrix


def fisher_matrices(work, jac):
    """Reuse one Jacobian for gg-only, LSST, GW and joint constraints."""
    fiducials = fiducial_values(work["theta"])
    full, constraints, covariances, diagnostics = {}, {}, {}, {}
    for survey, selection, irrelevant in [
        ("gg", "g*", ("b_bbh*", "bphi_bbh*")),
        ("LSST", ["g*", "shear*"], ("b_bbh*", "bphi_bbh*")),
        ("GW", "bbh*", ("b_g*", "bphi_g*")),
        ("joint", None, ()),
    ]:
        raw = ct.to_fimx(
            ct.fisher_from_jacobian(jac, work["covariance"], observables=selection),
            jac[-1],
        )
        full[survey] = fix_patterns(raw, *irrelevant) if irrelevant else raw
        response_fixed = treat_bphi(full[survey], work["settings"], fiducials)
        for treatment in ("bias_marginalized", "bias_fixed"):
            label = f"{survey}_{treatment}"
            matrix = (
                response_fixed
                if treatment == "bias_marginalized"
                else fix_patterns(response_fixed, "b_g*", "b_bbh*")
            )
            constraints[label] = matrix
            covariances[label], diagnostics[label] = invert(matrix)
    return full, constraints, covariances, diagnostics


def spectra_and_snr(work):
    """Evaluate fiducial signal, noise, exact masks and per-pair SNR squared."""
    cl = jax.jit(work["model"].cl)(work["reparam"](work["theta"]))
    total, signal = np.asarray(cl.total), np.asarray(cl.signal)
    diagonal = np.einsum("lii->li", total)
    sky = work["covariance"].f_sky_matrix(cl.labels)
    variance = (diagonal[:, :, None] * diagonal[:, None, :] + total**2) / (
        (2 * np.asarray(cl.ells)[:, None, None] + 1) * sky
    )
    mask = np.asarray(work["covariance"].pair_mask(cl.ells, cl.labels))
    snr2 = np.sum(np.where(mask, signal**2 / variance, 0.0), axis=0)
    return cl, mask, snr2


# %% [markdown]
# ## Spectra and SNR
#
# Evaluate the fiducial signal, noise and exact survey masks.

# %%
cl, mask, snr2 = spectra_and_snr(work)


# %% [markdown]
# ## Fisher forecasts
#
# Compute one Jacobian and reuse it for all survey selections and bias treatments.

# %%
jac = None
full, matrices, covariances, diagnostics = {}, {}, {}, {}
if settings.fisher:
    logger.info("Computing one Jacobian for %d parameters", len(ct.path_names(theta)))
    jac = ct.jacobian(lambda th: model.cl(reparam(th)), theta)
    jax.block_until_ready(jac[:3])

# %% [markdown]
# ### Matrices, covariances and inversion diagnostics
#
# Cholesky failures remain explicit in `diagnostics`; failed covariances are None.

# %%
if settings.fisher:
    full, matrices, covariances, diagnostics = fisher_matrices(work, jac)
diagnostics


# %%
def git_output(*args):
    try:
        return subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


COSMO_LATEX = {
    "cosmo.h": r"h",
    "cosmo.Omega_b": r"\Omega_\mathrm{b}",
    "cosmo.Omega_c": r"\Omega_\mathrm{c}",
    "cosmo.ln1e9As": r"\ln(10^9 A_\mathrm{s})",
    "cosmo.n_s": r"n_\mathrm{s}",
    "cosmo.fNL": r"f_\mathrm{NL}",
}


def parameter_labels(theta):
    """Map parameter paths to LaTeX axis labels without dollar signs."""
    labels = dict(COSMO_LATEX)
    for population, symbol in (("g", "g"), ("bbh", "GW")):
        for i in range(len(theta[f"b_{population}"])):
            labels[f"b_{population}.{i}"] = rf"b_{{{symbol},{i + 1}}}"
            labels[f"bphi_{population}.{i}"] = rf"b_{{\phi,{population},{i + 1}}}"
    return labels


# %% [markdown]
# ### Parameter uncertainties
#
# Retain the same labeled columns even when Fisher forecasts are disabled.

# %%
fiducials = fiducial_values(theta)
latex_symbols = parameter_labels(theta)


def latex_label(name):
    return latex_symbols.get(name, name.replace("_", r"\_"))


rows = []
for label, matrix in matrices.items():
    cov = covariances[label]
    for i, name in enumerate(matrix.row.values.tolist()):
        rows.append(
            dict(
                matrix=label,
                parameter=name,
                value=float(fiducials.sel(row=name)),
                fixed_uncertainty=1 / np.sqrt(matrix.values[i, i])
                if matrix.values[i, i] > 0
                else np.nan,
                marginalized_uncertainty=np.sqrt(cov.values[i, i])
                if cov is not None
                else np.nan,
            )
        )
uncertainties = pd.DataFrame(
    rows,
    columns=[
        "matrix",
        "parameter",
        "value",
        "fixed_uncertainty",
        "marginalized_uncertainty",
    ],
)
uncertainties


# %% [markdown]
# ## Normalized windows
#
# Inspect the normalized redshift distributions of the configured survey bins.


# %%
def plot_windows(work) -> plt.Figure:
    """Inspect the normalized redshift distributions of the configured survey bins."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (group, values) in zip(axes, work["windows_z"].items()):
        for window in values:
            ax.plot(work["z"], window)
        ax.set(xlabel="z", ylabel="normalized n(z)", title=group)
    fig.tight_layout()
    return fig


if settings.make_plots:
    windows_figure = plot_windows(work)
    windows_figure.savefig(directory / "windows.png", dpi=160)
    plt.show()


# %% [markdown]
# ## Representative PNG spectra
#
# Compare representative spectra at three local PNG amplitudes.


# %%
def plot_png_spectra(work, cl) -> plt.Figure:
    """Compare representative spectra at three local PNG amplitudes."""
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    pairs = [
        ("g.2", "g.2"),
        ("g.2", "shear.4"),
        ("shear.4", "shear.4"),
        ("bbh.0", "bbh.0"),
    ]
    cl_fn = jax.jit(lambda th: work["model"].cl(work["reparam"](th)))
    for fnl in (-500.0, 0.0, 500.0):
        theta = {
            **work["theta"],
            "cosmo": {**work["theta"]["cosmo"], "fNL": jnp.asarray(fnl)},
        }
        signal = np.asarray(cl_fn(theta).signal)
        for ax, (a, b) in zip(axes, pairs):
            ax.loglog(
                cl.ells,
                np.abs(signal[:, cl.labels.index(a), cl.labels.index(b)]),
                label=f"fNL={fnl:g}",
            )
            ax.set(xlabel="ell", ylabel="|C_ell|", title=f"{a} × {b}")
    axes[0].legend()
    fig.tight_layout()
    return fig


if settings.make_plots:
    png_spectra_figure = plot_png_spectra(work, cl)
    png_spectra_figure.savefig(directory / "png_spectra.png", dpi=160)
    plt.show()


# %% [markdown]
# ## SNR map
#
# Each entry shows the SNR of a spectrum; different pairs remain correlated.


# %%
def plot_snr(cl, snr2) -> plt.Figure:
    """Each entry shows the SNR of a spectrum; different pairs remain correlated."""
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(np.sqrt(snr2), origin="lower")
    ax.set_xticks(range(len(cl.labels)), cl.labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cl.labels)), cl.labels, fontsize=7)
    fig.colorbar(im, ax=ax, label="SNR per spectrum (pairs are correlated)")
    fig.tight_layout()
    return fig


if settings.make_plots:
    snr_figure = plot_snr(cl, snr2)
    snr_figure.savefig(directory / "snr.png", dpi=160)
    plt.show()


# %% [markdown]
# ## Bias comparison
#
# Compare the fNL uncertainties with linear biases marginalized or fixed, under the configured bphi treatment.


# %%
def plot_bias_comparison(uncertainties, work_settings) -> plt.Figure:
    """Compare the available fNL constraints for each bias treatment."""
    rows = uncertainties[uncertainties.parameter == "cosmo.fNL"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(rows.matrix, rows.marginalized_uncertainty)
    ax.tick_params(axis="x", rotation=30)
    ax.set(ylabel=f"sigma(fNL), bphi {work_settings.bphi_treatment}")
    fig.tight_layout()
    return fig


if settings.make_plots and not uncertainties.empty:
    bias_comparison_figure = plot_bias_comparison(uncertainties, settings)
    bias_comparison_figure.savefig(directory / "bias_comparison.png", dpi=160)
    plt.show()
# %% [markdown]
# ## Paper figures 1–3
#
# These diagnostics use the paper's one-based bin numbers, independent of the
# Fisher scale cuts and configured GW setup. Figure 1 averages integer modes
# in ten logarithmic bins over 10 <= ell <= 500, weighting by 2 ell + 1;
# its shaded regions are Gaussian 1-sigma errors including shot/shape noise.
# Figure 3 shows unbinned diagonal covariance and separates the C^2, 2CN,
# and N^2 contributions. Setup 3 supplies the GW windows and noise even when
# the forecast uses a different setup. These are paper-style comparisons, not
# exact reproductions: the window and linear-power approximations above apply.


# %%
if settings.make_plots:
    paper_settings = settings.model_copy(
        update={"bbh_setup": 3, "bbh_rate_per_year": None}
    )
    paper_z, paper_bins, paper_windows, paper_grids = prepare_windows(
        paper_settings, state
    )
    paper_tracers = build_tracers(
        paper_settings, paper_grids, paper_bins, paper_windows
    )
    paper = dict(
        z=paper_z,
        windows=windows_in_z(
            paper_settings, state, paper_z, paper_windows, paper_grids
        ),
    )
    paper_model = ct.Model(
        {
            "lens3": paper_tracers["g"][2],
            "lens7": paper_tracers["g"][6],
            "source5": paper_tracers["shear"][4],
            "gw6": paper_tracers["bbh"][5],
        },
        np.arange(10, 501),
        cosmology,
        integrator,
        fiducial=fid,
        k_range=(1e-5, 1e3),
    )
    paper_params = paper_model.default_params()
    paper_full_params = reparam(theta)
    paper_params["cosmo"] = dict(paper_full_params["cosmo"])
    paper_cl_fn = jax.jit(paper_model.cl)
    paper_spectra = {}
    for paper_fnl in (-500.0, 0.0, 500.0):
        paper_parameters = {
            **paper_params,
            "fNL": jnp.asarray(paper_fnl),
        }
        paper_spectra[paper_fnl] = paper_cl_fn(paper_parameters)
    paper_ell = np.asarray(paper_spectra[0.0].ells)
    paper_edges = np.geomspace(10, 501, 11)
    paper_weights = 2 * paper_ell + 1
    paper_selections = [
        (paper_ell >= lo) & (paper_ell < hi)
        for lo, hi in zip(paper_edges[:-1], paper_edges[1:])
    ]
    paper_centers = np.array(
        [np.average(paper_ell[m], weights=paper_weights[m]) for m in paper_selections]
    )


# %% [markdown]
# ## Paper Figure 1
#
# Binned PNG spectra with Gaussian errors including shot and shape noise.


# %%
def plot_paper_figure_1(spectra, centers, weights, selections, s) -> plt.Figure:
    """Binned PNG spectra with Gaussian errors including shot and shape noise."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    pairs = [
        ("lens3", "lens3", r"$C_\ell^{gg}$"),
        ("lens3", "source5", r"$C_\ell^{g\gamma}$"),
        ("source5", "source5", r"$C_\ell^{\gamma\gamma}$"),
    ]
    for fnl, cl in spectra.items():
        signal, total = np.asarray(cl.signal), np.asarray(cl.total)
        for ax, (a, b, ylabel) in zip(axes, pairs):
            i, j = cl.labels.index(a), cl.labels.index(b)
            values = signal[:, i, j]
            variance = (total[:, i, i] * total[:, j, j] + total[:, i, j] ** 2) / (
                weights * s.f_sky_lsst
            )
            mean = np.array(
                [np.average(values[m], weights=weights[m]) for m in selections]
            )
            error = np.array(
                [
                    np.sqrt(np.sum(weights[m] ** 2 * variance[m])) / np.sum(weights[m])
                    for m in selections
                ]
            )
            (line,) = ax.plot(centers, mean, label=rf"$f_{{\rm NL}}={fnl:g}$")
            ax.fill_between(
                centers,
                np.maximum(mean - error, 1e-30),
                mean + error,
                color=line.get_color(),
                alpha=0.15,
            )
            ax.set(xscale="log", yscale="log", xlabel=r"$\ell$", ylabel=ylabel)
    axes[0].legend()
    fig.tight_layout()
    return fig


if settings.make_plots:
    paper_figure_1 = plot_paper_figure_1(
        paper_spectra, paper_centers, paper_weights, paper_selections, paper_settings
    )
    paper_figure_1.savefig(directory / "paper_figure_1.png", dpi=160)
    plt.show()


# %% [markdown]
# ## Paper Figure 2
#
# LSST and Setup 3 GW redshift windows, independent of the forecast setup.


# %%
def plot_paper_figure_2(paper) -> plt.Figure:
    """LSST and Setup 3 GW redshift windows, independent of the forecast setup."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, group, title, xmax in zip(
        axes,
        ("g", "shear", "bbh"),
        ("LSST lenses", "LSST sources", "GW setups"),
        (1.6, 4, 3),
    ):
        for i, window in enumerate(paper["windows"][group]):
            color = (
                None
                if group != "bbh"
                else ("#d36a96" if i < 3 else "#e99442" if i < 12 else "#477ca8")
            )
            ax.plot(paper["z"], window, color=color)
        ax.set(xlabel="z", ylabel="normalized n(z)", title=title, xlim=(0, xmax))
    fig.tight_layout()
    return fig


if settings.make_plots:
    paper_figure_2 = plot_paper_figure_2(paper)
    paper_figure_2.savefig(directory / "paper_figure_2.png", dpi=160)
    plt.show()


# %% [markdown]
# ## Paper Figure 3
#
# Unbinned diagonal covariance split into cosmic variance, shot noise and mixed terms.


# %%
def plot_paper_figure_3(spectra, ell, weights, s) -> plt.Figure:
    """Unbinned diagonal covariance split into cosmic variance, shot noise and mixed terms."""
    cl = spectra[0.0]
    signal, noise = np.asarray(cl.signal), np.asarray(cl.noise)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, label, sky, title in zip(
        axes,
        ("lens7", "gw6"),
        (s.f_sky_lsst, 1.0),
        ("LSST lens bin 7", "Setup 3 GW bin 6"),
    ):
        i = cl.labels.index(label)
        c, n = signal[:, i, i], noise[:, i]
        factor = 2 / (weights * sky)
        ax.semilogy(ell, factor * (c + n) ** 2, label="Total")
        ax.semilogy(ell, factor * n**2, label="Shot noise")
        ax.semilogy(ell, factor * c**2, label="Cosmic variance")
        ax.semilogy(ell, factor * 2 * c * n, label="Mixed term", linestyle=":")
        ax.set(xlabel=r"$\ell$", ylabel=r"$\mathrm{Var}(C_\ell)$", title=title)
        ax.legend()
    fig.tight_layout()
    return fig


if settings.make_plots:
    paper_figure_3 = plot_paper_figure_3(
        paper_spectra, paper_ell, paper_weights, paper_settings
    )
    paper_figure_3.savefig(directory / "paper_figure_3.png", dpi=160)
    plt.show()


# %% [markdown]
# ## Exports: labeled Fisher matrices
#
# HDF5 files preserve fiducials, LaTeX labels and successful Cholesky covariances. Full-response matrices are saved separately without inversion.

# %%
for label, matrix in matrices.items():
    fimx.io.save_dataset(
        directory / f"{directory.name}_{label}.h5",
        matrix,
        covariance=covariances[label],
        fiducials=fiducials.sel(row=matrix.row),
        labels=[latex_label(name) for name in matrix.row.values.tolist()],
    )
for label, matrix in full.items():
    fimx.io.save_dataset(
        directory / f"{directory.name}_{label}_full_response.h5",
        matrix,
        fiducials=fiducials.sel(row=matrix.row),
        labels=[latex_label(name) for name in matrix.row.values.tolist()],
    )


# %% [markdown]
# ## Exports: tables, spectra and windows
#
# CSV files retain the bin table and uncertainty columns, including an empty uncertainty table when Fisher forecasts are disabled. HDF5 stores spectra, noise, masks, windows and SNR.

# %%
uncertainties.to_csv(directory / "multitracer_uncertainties.csv", index=False)
bins.to_csv(directory / "bins.csv", index=False)
git_commit, git_status = (
    git_output("rev-parse", "HEAD"),
    git_output("status", "--porcelain"),
)
with h5py.File(directory / "results.h5", "w") as f:
    f.attrs.update(
        run_id=run_id,
        config_hash=config_hash,
        settings_json=settings_json,
        git_commit=git_commit or "",
        git_dirty=bool(git_status),
    )
    for name, value in dict(
        ells=np.asarray(cl.ells),
        cl_signal=np.asarray(cl.signal),
        cl_noise=np.asarray(cl.noise),
        pair_mask=mask,
        snr_squared_summed=snr2,
        z=z,
    ).items():
        f.create_dataset(name, data=value)
    f.create_dataset(
        "labels",
        data=np.asarray(cl.labels, dtype=object),
        dtype=h5py.string_dtype(),
    )
    for group, group_windows in windows.items():
        f.create_dataset(f"windows/{group}", data=np.asarray(group_windows))
    if settings.bbh_window == "luminosity_distance":
        f.create_dataset("dl_bbh", data=grids["bbh"])


# %% [markdown]
# ## Exports: metadata and provenance
#
# Write metadata.json last, after the figures and data exports are complete.

# %%
metadata = dict(
    run_id=run_id,
    config_hash=config_hash,
    created_at=datetime.now(UTC).isoformat(),
    settings=settings.model_dump(mode="json"),
    git_commit=git_commit,
    git_dirty=bool(git_status),
    source="https://arxiv.org/pdf/2312.16289",
    limitations=LIMITATIONS,
    calibration=calibration,
    bins=bins.astype(object).where(bins.notna(), None).to_dict("records"),
    labels=list(cl.labels),
    parameter_names=list(ct.path_names(theta)),
    matrix_parameters={
        label: matrix.row.values.tolist() for label, matrix in (full | matrices).items()
    },
    diagnostics=diagnostics,
)
(directory / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
logger.info(
    "Wrote %s; inversion status: %s",
    directory,
    {k: v["status"] for k, v in diagnostics.items()},
)
print(uncertainties[uncertainties.parameter == "cosmo.fNL"].to_string(index=False))

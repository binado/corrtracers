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
# uv run --group notebooks python notebooks/fisher_3x2pt_bbh_fnl.py --config config/fisher_3x2pt_bbh_fnl_v1.toml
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
# All windows, including distance-to-redshift errors, are frozen at fiducial
# cosmology. GW uses NumberCounts, not a runtime distance-selected observable.
#
# Default: Limber, density + PNG for counts, shear for sources. FFTLog, RSD,
# magnification and localization damping are optional extensions. Magnification
# uses explicitly configured constant slopes, not additional paper assumptions.

# %%
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import tomllib
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import fimx
import fimx.io
import h5py
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from jax.flatten_util import ravel_pytree
from scipy.integrate import cumulative_trapezoid
from scipy.special import erf

import corrtracers as ct

jax.config.update("jax_enable_x64", True)
logger = logging.getLogger("lsst_bbh")
ROOT = Path(__file__).resolve().parents[1] if "__file__" in globals() else Path.cwd()
if not (ROOT / "config").is_dir():
    ROOT = ROOT.parent
ARCMIN2_SR = (np.pi / (180 * 60)) ** 2
LIMITATIONS = [
    "Linear CosmoPower-JAX power, massless neutrinos, flat LCDM; paper uses Halofit.",
    "Lens edges inferred from table centers despite equipopulation wording and varying densities.",
    "True-z grid [0,6], zero padded; source quantiles on [0,4]; GW block quantiles on [0,.5], [.4,1.3], [1.3,3].",
    "Table 3 overrides prose: 3/12/19 GW bins and tabulated bias/density/cuts.",
    "Gaussian selection windows approximate convolution and unpublished Smail fits; frozen under differentiation.",
    "PNG response held fixed for constraints even at nonzero fiducial fNL; full response Fisher saved without inversion.",
]


@dataclass(frozen=True)
class Settings:
    """Static notebook configuration; no finite-difference forecast settings."""

    setup: Literal[1, 2, 3] = 3
    output_dir: str = "outputs/lsst_bbh_v1"
    h: float = 0.71
    Omega_b: float = 0.0448
    Omega_c: float = 0.22
    sigma8: float = 0.8
    n_s: float = 0.963
    fNL: float = 0.0
    f_sky_lsst: float = 0.3466
    ell_min_lsst: int = 50
    n_z: int = 2048
    n_chi: int = 2048
    n_k: int = 512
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
    validation_ell_max: int | None = None

    def __post_init__(self):
        if self.setup not in (1, 2, 3) or self.integrator not in ("limber", "fftlog"):
            raise ValueError("setup must be 1/2/3 and integrator limber/fftlog")
        if min(self.n_z, self.n_chi, self.n_k) < 32:
            raise ValueError("Use at least 32 grid nodes")
        if not 0 < self.f_sky_lsst <= 1 or not 2 <= self.ell_min_lsst <= 217:
            raise ValueError("Require 0 < f_sky_lsst <= 1 and 2 <= ell_min_lsst <= 217")
        if self.validation_ell_max is not None and self.validation_ell_max < 50:
            raise ValueError("Validation cap must retain some LSST modes (>=50)")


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
        fNL=s.fNL,
    )
    k = np.geomspace(power.k_range[0], power.k_range[1], 8192)
    x = 8 * k / s.h
    w = np.where(
        x < 0.01, 1 - x * x / 10 + x**4 / 280, 3 * (np.sin(x) - x * np.cos(x)) / x**3
    )

    def sigma():
        return float(
            np.sqrt(
                np.trapezoid(k**3 * np.asarray(power(fid, k)) * w**2, np.log(k))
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
        "k_range": list(power.k_range),
        "A_s": float(np.exp(fid["ln10As"]) * 1e-10),
    }


def build_forecast(s: Settings) -> dict[str, Any]:
    """Build one static model and a pure map from the forecast basis to v1."""
    power = ct.pk.CosmoPowerJAX()
    fid, calibration = calibrate_amplitude(s, power)
    cosmology = ct.Cosmology(pk=power, m_nu=0.0)
    state = cosmology(fid, ct.Grids.background_only())
    # Dense host preparation avoids quantile edges depending on runtime grids.
    host_z = np.linspace(0, 6, 49153)
    z = np.linspace(0, 6, s.n_z)
    lens_density = z**2 * np.exp(-((z / 0.26) ** 0.9))
    source_density = z**2 * np.exp(-((z / 0.11) ** 0.68))
    source_host = host_z**2 * np.exp(-((host_z / 0.11) ** 0.68))
    sfr = (1 + host_z) ** 2.6 / (1 + ((1 + host_z) / 3.2) ** 6.2)
    chi = np.asarray(state.chi(host_z))
    gw_host = sfr * chi**2 / np.asarray(state.H(host_z)) / (1 + host_z)
    lens_edges = np.r_[0.205, (LENS[:-1, 0] + LENS[1:, 0]) / 2, 1.195]
    source_edges = quantile_edges(host_z, source_host, 0, 4, 5)
    n_gw = {1: 3, 2: 12, 3: 19}[s.setup]
    blocks = [(0, 0.5, 3), (0.4, 1.3, 9), (1.3, 3, 7)][: s.setup]
    edges = [quantile_edges(host_z, gw_host, lo, hi, n) for lo, hi, n in blocks]
    gw_edges = [(a, b) for edge in edges for a, b in zip(edge[:-1], edge[1:])]
    gw_density = np.r_[np.full(3, 1.14e-5), np.full(9, 1.6e-5), np.full(7, 4.2e-5)][
        :n_gw
    ] * 10 ** (s.setup - 1)
    gw_lmax = np.full(n_gw, {1: 29, 2: 59, 3: 89}[s.setup])
    gw_lmax[12:] = 56
    fractional_error = 0.05 if s.setup == 3 else 0.13
    chi = np.asarray(state.chi(z))
    sigma_gw = (
        fractional_error * (1 + z) * chi / (chi + (1 + z) / np.asarray(state.H(z)))
    )
    rows, windows = [], {"g": [], "shear": [], "bbh": []}

    def add(group, i, peak, density, bias, lo, hi, lmin, lmax, base, sigma):
        # Zero padding keeps moving cosmology queries away from hard nonzero
        # endpoints. Source photo-z edges still end at 4; true-z tails extend to 6.
        selected = base * gaussian_selection(z, lo, hi, np.maximum(sigma, 1e-12))
        selected[[0, -1]] = 0.0
        nz = normalized(z, selected)
        windows[group].append(nz)
        rows.append(
            dict(
                label=f"{group}[{i}]",
                group=group,
                z_peak=peak,
                z_min=lo,
                z_max=hi,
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
            np.interp(z, host_z, gw_host),
            sigma_gw,
        )
    bins = pd.DataFrame(rows).set_index("label", drop=False)
    tracers: dict[str, list] = {g: [] for g in windows}
    for row in [SimpleNamespace(**r) for r in bins.to_dict("records")]:
        i = len(tracers[row.group])
        nz = windows[row.group][i]
        if row.group == "shear":
            tracer = ct.WeakLensing(z, nz, noise=ct.noise.Shape(0.26, row.n_sr))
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
            tracer = ct.NumberCounts(
                z,
                nz,
                terms,
                ct.bias.Linear(row.bias),
                noise=ct.noise.Shot(row.n_sr),
                beam=beam,
            )
        tracers[row.group].append(tracer)
    integrator = (
        ct.Limber(n_chi=s.n_chi, n_k=s.n_k, ell_batch_size=s.ell_batch_size)
        if s.integrator == "limber"
        else ct.FFTLog(
            n_chi=s.n_chi, bias=s.fftlog_bias, ell_batch_size=s.ell_batch_size
        )
    )
    ellmax = 783 if s.validation_ell_max is None else min(783, s.validation_ell_max)
    ells = np.arange(2, ellmax + 1)
    model = ct.Model(tracers, ells, cosmology, integrator, fiducial=fid)
    theta: dict[str, Any] = {
        "cosmo": {
            "h": jnp.asarray(s.h),
            "Omega_b": jnp.asarray(s.Omega_b),
            "Omega_c": jnp.asarray(s.Omega_c),
            "ln1e9As": jnp.asarray(fid["ln10As"] - np.log(10)),
            "n_s": jnp.asarray(s.n_s),
            "fNL": jnp.asarray(s.fNL),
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
            fNL=c["fNL"],
        )
        for g in ("g", "bbh"):
            for i, entry in enumerate(params["tracers"][g]):
                entry["b"] = th[f"b_{g}"][i]
                entry["terms"]["png"]["bphi"] = th[f"bphi_{g}"][i]
        return params

    covariance = ct.GaussianCovariance(
        f_sky={"g": s.f_sky_lsst, "shear": s.f_sky_lsst, "bbh": 1.0},
        ell_ranges={
            r["label"]: (r["ell_min"], r["ell_max"]) for r in bins.to_dict("records")
        },
    )
    return dict(
        model=model,
        theta=theta,
        reparam=reparam,
        covariance=covariance,
        bins=bins,
        z=z,
        windows=windows,
        calibration=calibration,
        settings=s,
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


# %%
def fix_patterns(matrix, *patterns):
    """Fix only parameter names present in this labeled matrix."""
    names = ct.matching(matrix.row.values.tolist(), *patterns)
    return fimx.fix(matrix, names) if names else matrix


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
        info.update(status="ok", residual=float(diag["residual"]))
        return cov, info
    except (ValueError, np.linalg.LinAlgError) as error:
        info.update(status="failed", error=str(error))
        logger.warning("Cholesky failed: %s", error)
        return None, info


def fisher_matrices(work, jac):
    """Reuse one Jacobian for gg-only, LSST, GW and joint constraints."""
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
        response_fixed = fix_patterns(full[survey], "bphi_*")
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
# ## Plots and exports
#
# results.h5 contains spectra, noise, exact masks, windows and SNR. Labeled
# NetCDF files contain Fisher matrices, fiducials and (when Cholesky succeeds)
# covariance. Response-containing matrices have `_full_response.nc` names.
# CSV uncertainties compare marginalized and fixed linear biases, with bphi
# fixed throughout. metadata.json records settings, bin tables, approximations,
# calibration, parameter names, inversion failures and git provenance.


# %%
def make_plots(work, cl, snr2, uncertainties, directory):
    """Window, representative PNG spectra, SNR and bias-comparison plots."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (group, values) in zip(axes, work["windows"].items()):
        for window in values:
            ax.plot(work["z"], window)
        ax.set(xlabel="z", ylabel="normalized n(z)", title=group)
    fig.tight_layout()
    fig.savefig(directory / "windows.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    pairs = [
        ("g[2]", "g[2]"),
        ("g[2]", "shear[4]"),
        ("shear[4]", "shear[4]"),
        ("bbh[0]", "bbh[0]"),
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
    fig.savefig(directory / "png_spectra.png", dpi=160)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(np.sqrt(snr2), origin="lower")
    ax.set_xticks(range(len(cl.labels)), cl.labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(cl.labels)), cl.labels, fontsize=7)
    fig.colorbar(im, ax=ax, label="SNR per spectrum (pairs are correlated)")
    fig.tight_layout()
    fig.savefig(directory / "snr.png", dpi=160)
    plt.close(fig)
    if not uncertainties.empty:
        rows = uncertainties[uncertainties.parameter == "cosmo.fNL"]
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.bar(rows.matrix, rows.marginalized_uncertainty)
        ax.tick_params(axis="x", rotation=30)
        ax.set(ylabel="sigma(fNL), bphi fixed")
        fig.tight_layout()
        fig.savefig(directory / "bias_comparison.png", dpi=160)
        plt.close(fig)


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
def make_paper_figures(work, directory):
    """Generate paper-style spectra, redshift windows and covariance plots."""
    s = work["settings"]
    paper = work if s.setup == 3 else build_forecast(replace(s, setup=3))
    original = paper["model"]
    tracers = {
        "lens3": original.tracers["g"][2],
        "lens7": original.tracers["g"][6],
        "source5": original.tracers["shear"][4],
        "gw6": original.tracers["bbh"][5],
    }
    model = ct.Model(
        tracers,
        np.arange(10, 501),
        original.cosmology,
        original.integrator,
        fiducial=original.fiducial,
    )
    full_params = paper["reparam"](paper["theta"])
    params = {
        "cosmo": dict(full_params["cosmo"]),
        "tracers": {
            "lens3": full_params["tracers"]["g"][2],
            "lens7": full_params["tracers"]["g"][6],
            "source5": full_params["tracers"]["shear"][4],
            "gw6": full_params["tracers"]["bbh"][5],
        },
    }
    cl_fn = jax.jit(model.cl)
    spectra = {}
    for fnl in (-500.0, 0.0, 500.0):
        parameters = {**params, "cosmo": {**params["cosmo"], "fNL": jnp.asarray(fnl)}}
        spectra[fnl] = cl_fn(parameters)
    ell = np.asarray(spectra[0.0].ells)
    edges = np.geomspace(10, 501, 11)
    weights = 2 * ell + 1
    selections = [(ell >= lo) & (ell < hi) for lo, hi in zip(edges[:-1], edges[1:])]
    centers = np.array([np.average(ell[m], weights=weights[m]) for m in selections])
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
    fig.savefig(directory / "paper_figure_1.png", dpi=160)
    plt.close(fig)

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
    fig.savefig(directory / "paper_figure_2.png", dpi=160)
    plt.close(fig)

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
    fig.savefig(directory / "paper_figure_3.png", dpi=160)
    plt.close(fig)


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
            labels[f"b_{population}[{i}]"] = rf"b_{{{symbol},{i + 1}}}"
            labels[f"bphi_{population}[{i}]"] = rf"b_{{\phi,{population},{i + 1}}}"
    return labels


def run(s: Settings):
    """Run and export one configured setup; return objects for live exploration."""
    directory = Path(s.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    settings_json = json.dumps(asdict(s), sort_keys=True)
    config_hash = hashlib.sha256(settings_json.encode()).hexdigest()[:12]
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ") + "_" + config_hash
    logger.info("Building setup %s (%s)", s.setup, run_id)
    work = build_forecast(s)
    cl, mask, snr2 = spectra_and_snr(work)
    full, matrices, covariances, diagnostics = {}, {}, {}, {}
    if s.fisher:
        logger.info(
            "Computing one Jacobian for %d parameters",
            len(ct.path_names(work["theta"])),
        )
        jac = ct.jacobian(
            lambda theta: work["model"].cl(work["reparam"](theta)), work["theta"]
        )
        jax.block_until_ready(jac[:3])
        full, matrices, covariances, diagnostics = fisher_matrices(work, jac)
    fiducials = xr.DataArray(
        np.asarray(ravel_pytree(work["theta"])[0]),
        dims="row",
        coords={"row": list(ct.path_names(work["theta"]))},
    )
    latex_symbols = parameter_labels(work["theta"])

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
        fimx.io.save_dataset(
            directory / f"{directory.name}_{label}.nc",
            matrix,
            covariance=cov,
            fiducials=fiducials.sel(row=matrix.row),
            labels=[latex_label(name) for name in matrix.row.values.tolist()],
        )
    for label, matrix in full.items():
        fimx.io.save_dataset(
            directory / f"{directory.name}_{label}_full_response.nc",
            matrix,
            fiducials=fiducials.sel(row=matrix.row),
            labels=[latex_label(name) for name in matrix.row.values.tolist()],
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
    uncertainties.to_csv(directory / "multitracer_uncertainties.csv", index=False)
    work["bins"].to_csv(directory / "bins.csv", index=False)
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
            z=work["z"],
        ).items():
            f.create_dataset(name, data=value)
        f.create_dataset(
            "labels",
            data=np.asarray(cl.labels, dtype=object),
            dtype=h5py.string_dtype(),
        )
        for group, windows in work["windows"].items():
            f.create_dataset(f"windows/{group}", data=np.asarray(windows))
    if s.make_plots:
        make_plots(work, cl, snr2, uncertainties, directory)
        make_paper_figures(work, directory)
    metadata = dict(
        run_id=run_id,
        config_hash=config_hash,
        created_at=datetime.now(UTC).isoformat(),
        settings=asdict(s),
        git_commit=git_commit,
        git_dirty=bool(git_status),
        source="https://arxiv.org/pdf/2312.16289",
        limitations=LIMITATIONS,
        calibration=work["calibration"],
        bins=work["bins"].to_dict("records"),
        labels=list(cl.labels),
        parameter_names=list(ct.path_names(work["theta"])),
        matrix_parameters={
            label: matrix.row.values.tolist()
            for label, matrix in (full | matrices).items()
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
    return dict(
        work=work,
        cl=cl,
        full=full,
        matrices=matrices,
        covariances=covariances,
        diagnostics=diagnostics,
        uncertainties=uncertainties,
    )


# %%
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "config/fisher_3x2pt_bbh_fnl_v1.toml"
    )
    args, _ = parser.parse_known_args()
    with args.config.open("rb") as stream:
        settings = Settings(**tomllib.load(stream))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    return run(settings)


if __name__ == "__main__":
    results = main()

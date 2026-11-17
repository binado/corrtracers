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
# # FFTLog diagnostics for galaxy bin `g[5]`
#
# Looks for FFTLog artefacts (ringing, wrap-around, edge and bias effects) at low
# $\ell$ in the per-term projected sources
#
# $$S_a(\ell, k) = \mathrm{amp}_a(k) \int d\chi\, W_a(\chi)\, j_\ell^{(n_a)}(k\chi)$$
#
# of the Euclid galaxy bin `g[5]` of the Euclid × BBH forecast (baseline settings:
# density, RSD and magnification, `ET 2L + 2CE`). `FFTLog.spectra` contracts these
# arrays with the primordial spectrum straight away, so here `FFTLog.sources` is
# called directly, on the windows and grid that `FFTLog.spectra` uses.
#
# The data preparation is copied from the Euclid × BBH forecast for this one bin. The model also
# holds a dummy `bbh` tracer reaching $z = 8$ only so that the fixed $\chi$ grid (and
# hence the FFTLog grids) equals the script's.

# %%
from __future__ import annotations

import logging
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from cosmograd import EisensteinHu, FlatLCDM
from scipy.interpolate import CubicSpline
from scipy.special import spherical_jn

import corrtracers as ct
from corrtracers.model import _supported_windows
from corrtracers.terms import TERMS
from corrtracers.transfers import linear_fields
from corrtracers.utils.windows import lognormal_bin_probability

jax.config.update("jax_enable_x64", True)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("fftlog_terms")

# %config InlineBackend.figure_format = "retina"

# %% [markdown]
# ## Settings

# %%
try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:  # running as a notebook from notebooks/
    ROOT_DIR = Path.cwd().parent
OUTPUT_DIR = ROOT_DIR / "outputs/fftlog_terms"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ELLS = np.array([5, 10, 20, 50])
BIN = 5  # g[5]
N_CHI = 2048
N_REF_K = 80  # k points of the brute-force reference

# Fiducial cosmology and survey, as in the Euclid × BBH forecast.
h, Omega_b_h2, Omega_c_h2, A_s, n_s, N_eff = (
    0.674,
    0.02237,
    0.1200,
    2.10e-9,
    0.965,
    3.044,
)
fid_physical = {
    "omega_b": Omega_b_h2,
    "omega_cdm": Omega_c_h2,
    "h": h,
    "n_s": n_s,
    "ln10As": float(np.log(1e10 * A_s)),
}
ZMIN, N_Z_GAL, N_Z_GW = 1.0e-3, 1024, 1536
SKY_AREA_SR = 15_000.0 * (np.pi / 180.0) ** 2
PHOTOZ_SIGMA = 0.05
ARCMIN2_TO_SR = (np.pi / 180.0 / 60.0) ** 2

# %% [markdown]
# ## Bin data (copied from the Euclid × BBH forecast)

# %%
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
euclid_table["n_z"] = euclid_table["n_z_arcmin2"] * SKY_AREA_SR / ARCMIN2_TO_SR

# Galaxy bin edges: the first 13 rows of Tables 3-4.
z_edges = np.array(
    [0.0, 0.3, 0.38, 0.47, 0.55, 0.63, 0.72, 0.8, 0.9, 1.0, 1.1, 1.22, 1.41, 2.5]
)
z_edges[0] = ZMIN
z_min, z_max = z_edges[BIN], z_edges[BIN + 1]
z_center = 0.5 * (z_min + z_max)

_spline = CubicSpline(euclid_table["z_bar"], euclid_table["n_z"], bc_type="periodic")
_z_table = np.linspace(
    euclid_table["z_bar"].iloc[0], euclid_table["z_bar"].iloc[-1], 4096
)
_norm = euclid_table["n_z"].sum() / np.trapezoid(
    np.clip(_spline(_z_table), 0.0, None), _z_table
)


def galaxy_density(z):
    return _norm * np.clip(np.nan_to_num(_spline(z)), 0.0, None)


def b_gal(z):
    return 0.5125 + 1.377 * z + 0.222 * z**2 - 0.249 * z**3


def s_gal(z):
    return 0.0842 + 0.0532 * z + 0.298 * z**2 - 0.0113 * z**3


z_gal = np.linspace(ZMIN, z_edges[-1], N_Z_GAL)
nz_gal = galaxy_density(z_gal) * lognormal_bin_probability(
    z_gal, z_min, z_max, PHOTOZ_SIGMA
)
b_bin, s_bin = float(b_gal(z_center)), float(s_gal(z_center))
logger.info(
    "g[%d]: z in [%.2f, %.2f], b = %.3f, s = %.3f", BIN, z_min, z_max, b_bin, s_bin
)

# %% [markdown]
# ## Model builder
#
# `build(integrator)` returns the model, the fiducial parameters and the indices of the
# `g[5]` slots.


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
            n_eff=N_eff,
        )
    )


Z_TOP = 8.0  # the integrators' zmax, as in the script


def build(integrator, ells=ELLS):
    tracers = {
        "g": [
            ct.galaxy_clustering(
                z_gal,
                nz_gal,
                ct.bias.Linear(b_bin),
                rsd=True,
                magnification=s_bin,
            )
        ],
    }
    model = ct.Model(
        tracers, ells, cosmology, integrator, fiducial=fid_physical, k_range=(1e-5, 1e3)
    )
    params = model.default_params()
    params["cosmo"] = dict(fid_physical)
    g_slots = np.array(
        [i for i, s in enumerate(model.slot_labels) if s.startswith("g.0.")]
    )
    names = [model.slot_labels[i].rsplit(".", 1)[1] for i in g_slots]
    return model, params, g_slots, names


def ell_factors(model, params):
    """The slots' ell factors, shape ``(n_ell, n_slots)``."""
    return np.asarray(
        model._ell_factors(
            model._treedef.flatten_up_to(params["tracers"]), jnp.asarray(model.ells)
        )
    )


def sources(model, params, g_slots):
    """Per-term sources ``S_a(k)`` (with the ell prefactor) and integrands for every ell.

    Returns ``(out, win, cosmology, chi)``: ``out`` maps ``ell -> dict(k, raw, src,
    integrand, cl)``, where ``raw`` excludes the ell prefactor, ``src`` includes it,
    and ``integrand[a]`` is :math:`dC_\\ell/d\\ln k` of term ``a`` against the total
    source; ``win`` and ``chi`` are the windows and the (padded) FFTLog grid.
    """
    integ = model.integrator
    cosmo = cosmology(params["cosmo"])
    chi = integ.chi_grid(model.chi_range)
    edge = cosmo.background.comoving_distance(integ.zmax)
    tracer_params = model._treedef.flatten_up_to(params["tracers"])
    wins = [
        _supported_windows(t, jnp.asarray(chi), edge, cosmo, p, params["fNL"])
        for t, p in zip(model._observables, tracer_params)
    ]
    win = jnp.concatenate(wins, axis=0)  # physical windows, (n_slots, n_chi)

    def transfers(fields):
        return [
            jnp.stack([out[name] for name in t.terms])
            for t in model._observables
            for out in [t.transfers(fields, cosmo)]
        ]

    source_at = jax.jit(
        integ.sources(
            model.slot_terms,
            win,
            chi,
            float(np.min(model.ells)),
            cosmo,
            model.k_range,
            transfers,
        )
    )
    ell_pref = ell_factors(model, params)
    dlnk = float(np.log(chi[-1] / chi[0]) / (chi.shape[0] - 1))
    out = {}
    for i, ell in enumerate(model.ells):
        src, k = source_at(jnp.asarray(ell))
        raw = np.asarray(src)[g_slots]
        pref = ell_pref[i, g_slots][:, None]
        s = raw * pref
        w = np.full(k.shape[-1], dlnk)
        w[[0, -1]] *= 0.5
        weight = 4.0 * np.pi * np.asarray(cosmo.primordial_power_spectrum(k)) * w
        total = s.sum(axis=0)
        out[int(ell)] = dict(
            k=np.asarray(k),
            raw=raw,
            src=s,
            integrand=s * total[None] * weight[None] / dlnk,  # dC/dlnk per term
            cl=float(np.sum(total * total * weight)),
            weight=weight,
        )
    return out, win, cosmo, chi


# %%
integrator = ct.FFTLog(zmax=Z_TOP, n_chi=N_CHI)
model, params, g_slots, names = build(integrator)
res, win, cosmo, chi_grid = sources(model, params, g_slots)
logger.info("terms: %s, chi grid: %d points", names, chi_grid.shape[0])

# %% [markdown]
# ## Per-term sources and integrands
#
# Columns: $\ell = 5, 10, 20, 50$. Row 1: $|S_a(k)|$ (dashed where negative). Row 2:
# the integrand $dC_\ell/d\ln k$ of each term against the total source. The grey band is
# the Bessel-peak range $k \in [(\ell+\tfrac12)/\chi_\mathrm{max}, (\ell+\tfrac12)/\chi_\mathrm{min}]$
# of the bin's window (support where $W > 10^{-3}$ of its maximum); features far outside
# it are suspicious. Dotted lines are the ends of the FFTLog $k$ grid.

# %%
win_g = np.asarray(win)[g_slots]
w_env = np.abs(win_g).max(axis=0)
supp = chi_grid[w_env > 1e-3 * w_env.max()]
chi_lo, chi_hi = supp.min(), supp.max()


def style(ax, ell, k):
    ax.axvspan((ell + 0.5) / chi_hi, (ell + 0.5) / chi_lo, color="0.85", zorder=0)
    ax.axvline(k[0], color="0.4", ls=":")
    ax.axvline(k[-1], color="0.4", ls=":")
    ax.set_xscale("log")
    ax.set_xlabel(r"$k\ [1/\mathrm{Mpc}]$")
    ax.grid(alpha=0.2)


def plot_terms(res, title=""):
    fig, axes = plt.subplots(2, len(ELLS), figsize=(4.5 * len(ELLS), 8), sharex="col")
    for col, ell in enumerate(ELLS):
        r = res[int(ell)]
        k = r["k"]
        for a, name in enumerate(names):
            for row, y in enumerate((r["src"][a], r["integrand"][a])):
                ax = axes[row, col]
                neg = y < 0
                ax.plot(
                    k,
                    np.where(neg, np.nan, np.abs(y)),
                    color=f"C{a}",
                    label=name if not col and not row else None,
                )
                ax.plot(k, np.where(neg, np.abs(y), np.nan), color=f"C{a}", ls="--")
        for row in range(2):
            ax = axes[row, col]
            ax.set_yscale("log")
            style(ax, ell, k)
        axes[0, col].set_title(rf"$\ell = {ell}$")
        ymax = np.abs(r["integrand"]).max()
        axes[1, col].set_ylim(1e-12 * ymax, 3 * ymax)
        axes[0, col].set_ylim(
            1e-12 * np.abs(r["src"]).max(), 3 * np.abs(r["src"]).max()
        )
    axes[0, 0].set_ylabel(r"$|S_a(k)|$")
    axes[1, 0].set_ylabel(r"$|dC_\ell/d\ln k|$ (term $\times$ total)")
    axes[0, 0].legend()
    fig.suptitle(title or f"g[{BIN}] FFTLog terms")
    fig.tight_layout()
    return fig


plot_terms(res).savefig(OUTPUT_DIR / "terms.png", dpi=150)

# %% [markdown]
# ## Linear view of the integrand
#
# The part of the integral that matters, on a linear $y$ axis, zoomed on the Bessel band.

# %%
fig, axes = plt.subplots(1, len(ELLS), figsize=(4.5 * len(ELLS), 4))
for ax, ell in zip(axes, ELLS):
    r = res[int(ell)]
    for a, name in enumerate(names):
        ax.plot(r["k"], r["integrand"][a], color=f"C{a}", label=name)
    ax.plot(r["k"], r["integrand"].sum(axis=0), "k", lw=1, label="total")
    style(ax, ell, r["k"])
    ax.set_xlim(0.2 * (ell + 0.5) / chi_hi, 5 * (ell + 0.5) / chi_lo)
    ax.set_title(rf"$\ell = {ell}$")
axes[0].legend(fontsize="small")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "integrand_linear.png", dpi=150)

# %% [markdown]
# ## Brute-force reference
#
# Direct quadrature of $\int d\chi\, W_a(\chi) j_\ell^{(n_a)}(k\chi)$ on the FFTLog
# (padded) $\chi$ grid, with SciPy's spherical Bessel functions, times the same
# amplitude. If the transform is correct the ratio to the FFTLog source is 1 up to
# quadrature error, which grows at high $k\chi$ (oscillations beyond the grid
# resolution). Only $k$ points inside the FFTLog grid are tested.

# %%
dlnchi = np.log(chi_grid[1] / chi_grid[0])


def jn_derivative(ell, x, order):
    j = spherical_jn(ell, x)
    if order == 0:
        return j
    jp = spherical_jn(ell, x, derivative=True)
    if order == 1:
        return jp
    return -2.0 / x * jp + (ell * (ell + 1.0) / x**2 - 1.0) * j  # order 2


def reference(ell, k_ref, a):
    row = TERMS[model.slot_terms[g_slots[a]]]
    x = k_ref[:, None] * chi_grid[None, :]
    j = jn_derivative(ell, x, row.bessel_derivative)
    # int dchi W(chi) j(k chi) = int dlnchi chi W(chi) j(k chi), with the physical window
    integral = np.trapezoid(
        win_g[a][None, :] * j * chi_grid[None, :], dx=dlnchi, axis=1
    )
    fields = linear_fields(cosmo, jnp.asarray(k_ref), (1e-5, 1e3))
    return integral * np.asarray(row.k_part(fields, cosmo))


def quad_sources(model, cosmo, win_g, g_slots, res):
    """Compute brute-force quadrature sources on the exact same k grids as FFTLog."""
    ell_pref = ell_factors(model, params)
    out = {}
    for i, ell in enumerate(model.ells):
        r = res[int(ell)]
        k = r["k"]
        raw_list = []
        for a in range(len(names)):
            raw_list.append(reference(int(ell), k, a))
        raw = np.stack(raw_list, axis=0)
        pref = ell_pref[i, g_slots][:, None]
        s = raw * pref
        dlnk = float(np.log(k[1] / k[0]))
        w = np.full(k.shape[-1], dlnk)
        w[[0, -1]] *= 0.5
        weight = 4.0 * np.pi * np.asarray(cosmo.primordial_power_spectrum(k)) * w
        total = s.sum(axis=0)
        out[int(ell)] = dict(
            k=k,
            raw=raw,
            src=s,
            integrand=s * total[None] * weight[None] / dlnk,
            cl=float(np.sum(total * total * weight)),
            weight=weight,
        )
    return out


res_quad = quad_sources(model, cosmo, win_g, g_slots, res)
plot_terms(res_quad, title=f"g[{BIN}] Quadrature terms").savefig(
    OUTPUT_DIR / "terms_quad.png", dpi=150
)


def plot_comparison(res_fft, res_q):
    """Overlay FFTLog (solid/dashed) vs Quadrature (dotted) for direct visual inspection."""
    fig, axes = plt.subplots(2, len(ELLS), figsize=(4.5 * len(ELLS), 8), sharex="col")
    for col, ell in enumerate(ELLS):
        rf = res_fft[int(ell)]
        rq = res_q[int(ell)]
        k = rf["k"]
        for a, name in enumerate(names):
            for row, key in enumerate(("src", "integrand")):
                ax = axes[row, col]
                yf = rf[key][a]
                yq = rq[key][a]
                neg_f = yf < 0
                neg_q = yq < 0
                # FFTLog: solid positive, dashed negative
                ax.plot(
                    k,
                    np.where(neg_f, np.nan, np.abs(yf)),
                    color=f"C{a}",
                    lw=1.5,
                    label=f"{name} (FFTLog)" if not col and not row else None,
                )
                ax.plot(
                    k,
                    np.where(neg_f, np.abs(yf), np.nan),
                    color=f"C{a}",
                    ls="--",
                    lw=1.5,
                )
                # Quadrature: dotted lines (black / alpha or matched color)
                ax.plot(
                    k,
                    np.where(neg_q, np.nan, np.abs(yq)),
                    color=f"C{a}",
                    ls=":",
                    lw=2.0,
                    alpha=0.9,
                    label=f"{name} (Quad)" if not col and not row else None,
                )
                ax.plot(
                    k,
                    np.where(neg_q, np.abs(yq), np.nan),
                    color=f"C{a}",
                    ls="-.",
                    lw=2.0,
                    alpha=0.9,
                )
        for row in range(2):
            ax = axes[row, col]
            ax.set_yscale("log")
            style(ax, ell, k)
        axes[0, col].set_title(rf"$\ell = {ell}$")
        ymax = np.abs(rf["integrand"]).max()
        axes[1, col].set_ylim(1e-12 * ymax, 3 * ymax)
        axes[0, col].set_ylim(
            1e-12 * np.abs(rf["src"]).max(), 3 * np.abs(rf["src"]).max()
        )
    axes[0, 0].set_ylabel(r"$|S_a(k)|$")
    axes[1, 0].set_ylabel(r"$|dC_\ell/d\ln k|$ (term $\times$ total)")
    axes[0, 0].legend(fontsize="x-small")
    fig.suptitle(f"g[{BIN}] FFTLog (solid/dashed) vs Quadrature (dotted/-.)")
    fig.tight_layout()
    return fig


plot_comparison(res, res_quad).savefig(OUTPUT_DIR / "terms_comparison.png", dpi=150)

# Residuals plot against quadrature
fig, axes = plt.subplots(1, len(ELLS), figsize=(4.5 * len(ELLS), 4), sharey=True)
for ax, ell in zip(axes, ELLS):
    r = res[int(ell)]
    rq = res_quad[int(ell)]
    k = r["k"]
    k_ref = np.geomspace(k[0] * 1.5, k[-1] / 1.5, N_REF_K)
    for a, name in enumerate(names):
        ref = reference(int(ell), k_ref, a)
        fft = np.interp(np.log(k_ref), np.log(k), r["raw"][a])
        scale = np.abs(r["raw"][a]).max()
        ax.plot(k_ref, (fft - ref) / scale, color=f"C{a}", label=name)
    style(ax, ell, k)
    ax.set_title(rf"$\ell = {ell}$")
axes[0].set_ylabel(r"$(S^\mathrm{FFTLog} - S^\mathrm{quad}) / \max|S|$")
axes[0].set_yscale("symlog", linthresh=1e-6)
axes[0].legend(fontsize="small")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "reference.png", dpi=150)

# %% [markdown]
# ## Sensitivity to the FFTLog settings
#
# Overlay of $|S_a|$ for a few settings of `bias`, `pad`, `n_chi` and `log_kr_offset`.
# Curves that move reveal artefacts of the transform rather than physics.

# %%
variants = {
    "default": dict(),
    "bias=0": dict(bias=0.0),
    "bias=-0.3": dict(bias=-0.3),
    "bias=0.3": dict(bias=0.3),
    "pad=0": dict(pad=0.0),
    "pad=0.5": dict(pad=0.5),
    "n_chi=4096": dict(n_chi=4096),
    "offset=0.5": dict(log_kr_offset=0.5),
}
variant_res = {}
for label, kw in variants.items():
    m, p, gs, _ = build(ct.FFTLog(**{"zmax": Z_TOP, "n_chi": N_CHI, **kw}))
    variant_res[label], _, _, _ = sources(m, p, gs)
    logger.info(
        "%s: C_l = %s",
        label,
        [f"{variant_res[label][int(ell_val)]['cl']:.4e}" for ell_val in ELLS],
    )

# %%
fig, axes = plt.subplots(
    len(names), len(ELLS), figsize=(4.5 * len(ELLS), 3.5 * len(names)), sharex="col"
)
for col, ell in enumerate(ELLS):
    for a, name in enumerate(names):
        ax = axes[a, col]
        for label, vr in variant_res.items():
            r = vr[int(ell)]
            ax.loglog(r["k"], np.abs(r["src"][a]), label=label, lw=1)
        style(ax, ell, res[int(ell)]["k"])
        ax.set_ylim(
            1e-10 * np.abs(res[int(ell)]["src"][a]).max(),
            3 * np.abs(res[int(ell)]["src"][a]).max(),
        )
        if a == 0:
            ax.set_title(rf"$\ell = {ell}$")
        if col == 0:
            ax.set_ylabel(rf"$|S_a|$, {name}")
axes[0, 0].legend(fontsize="x-small")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "sensitivity.png", dpi=150)

# %%
summary = pd.DataFrame(
    {
        label: {int(ell_val): vr[int(ell_val)]["cl"] for ell_val in ELLS}
        for label, vr in variant_res.items()
    }
).T
summary / summary.loc["default"] - 1.0

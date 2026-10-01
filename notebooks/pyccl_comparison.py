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
# # corrtracers v1 vs pyccl
#
# Validation of the JAX pipeline against CCL (CAMB linear P(k)):
#
# 1. density + magnification + shear + CMB lensing under **Limber**;
# 2. scale-dependent **PNG** bias against a custom CCL tracer;
# 3. **FFTLog** against CCL's exact non-Limber integration (density, RSD,
#    magnification, CMB lensing).
#
# The `Tabulated` backend isolates pipeline differences from the power-spectrum
# backend. Peculiar velocities have no CCL counterpart and were checked against
# brute-force quadrature of the same model.

# %%
import jax
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl
from scipy.integrate import quad

import corrtracers as ct

jax.config.update("jax_enable_x64", True)

# %% [markdown]
# ## Setup

# %%
P = ct.PLANCK18
h = P["h"]
cc = ccl.Cosmology(
    Omega_b=P["omega_b"] / h**2,
    Omega_c=P["omega_cdm"] / h**2,
    h=h,
    n_s=P["n_s"],
    A_s=np.exp(P["ln10As"]) * 1e-10,
    m_nu=0.0,
    T_CMB=2.7255,
    Neff=3.044,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="linear",
)
pk = ct.pk.Tabulated.from_ccl(cc, np.geomspace(1e-5, 50, 4000))
cosmology = ct.Cosmology(pk=pk, n_eff=3.044)

z = np.linspace(0.0, 2.5, 500)
nzs = [np.exp(-0.5 * ((z - zc) / s) ** 2) for zc, s in [(0.4, 0.1), (0.9, 0.2)]]
bias = [1.3, 2.0]
s_mag, fnl = 0.4, 50.0
z_star = 1091.85  # matches Hu & Sugiyama (1996) at the fiducial cosmology
ells = np.unique(
    np.concatenate([np.arange(2, 30), np.geomspace(30, 500, 20).astype(int)])
)


def rel(a, ref):
    return np.asarray(a) / np.asarray(ref) - 1.0


def summary(name, r):
    print(f"{name:14s} max |Δ| = {np.abs(r).max():.4f}")


# %% [markdown]
# ## Limber: density + magnification, shear, CMB lensing

# %%
tracers = {
    "g": [
        ct.NumberCounts(
            z, nz, (ct.Density(), ct.Magnification(s_mag)), ct.bias.Linear(b)
        )
        for nz, b in zip(nzs, bias)
    ],
    "wl": [ct.WeakLensing(z, nz) for nz in nzs],
    "kappa": [ct.CMBLensing()],
}
model = ct.Model(tracers, ells, cosmology, ct.Limber())
cl = model.cl(model.default_params())

g_ccl = [
    ccl.NumberCountsTracer(
        cc,
        has_rsd=False,
        dndz=(z, nz),
        bias=(z, b * np.ones_like(z)),
        mag_bias=(z, s_mag * np.ones_like(z)),
    )
    for nz, b in zip(nzs, bias)
]
wl_ccl = [ccl.WeakLensingTracer(cc, dndz=(z, nz), has_shear=True) for nz in nzs]
kappa_ccl = ccl.CMBLensingTracer(cc, z_source=z_star)

pairs = {
    "g0 g0": ("g[0]", "g[0]", g_ccl[0], g_ccl[0]),
    "g0 g1": ("g[0]", "g[1]", g_ccl[0], g_ccl[1]),
    "wl1 wl1": ("wl[1]", "wl[1]", wl_ccl[1], wl_ccl[1]),
    "wl0 kappa": ("wl[0]", "kappa[0]", wl_ccl[0], kappa_ccl),
    "kappa kappa": ("kappa[0]", "kappa[0]", kappa_ccl, kappa_ccl),
}
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, (a, b, ta, tb) in pairs.items():
    r = rel(cl[a, b], ccl.angular_cl(cc, ta, tb, ells))
    summary(name, r)
    ax.semilogx(ells, r, label=name)
ax.set(xlabel=r"$\ell$", ylabel="v1 / CCL − 1", title="Limber")
ax.legend(fontsize=7)

# %% [markdown]
# ## Scale-dependent PNG bias
#
# The reference is a CCL tracer whose transfer is `b + Δb(k, a)`. `D_md` is
# computed independently by quadrature (CCL's unnormalised growth factor is not
# normalised to `a` in matter domination).

# %%
om = cc["Omega_m"]
H0 = 100 * h / 299792.458


def E(a):
    return np.sqrt(om * a**-3 + 1 - om)


a_arr = np.linspace(1 / 3.6, 1, 120)
kk = np.geomspace(1e-5, 40, 400)
T = np.sqrt(ccl.linear_power(cc, kk, 1.0) / kk ** P["n_s"])
T /= T[0]
d_md = np.array(
    [2.5 * om * E(a) * quad(lambda x: 1 / (x * E(x)) ** 3, 0, a)[0] for a in a_arr]
)
chi_arr = ccl.comoving_radial_distance(cc, a_arr)

for p_png in (1.0, 1.6):
    tr = {
        "g": [
            ct.NumberCounts(z, nz, (ct.Density(), ct.PNG(p_png)), ct.bias.Linear(b))
            for nz, b in zip(nzs, bias)
        ]
    }
    m = ct.Model(tr, ells, cosmology, ct.Limber())
    params = m.default_params()
    params["cosmo"]["fNL"] = fnl
    cl_png = m.cl(params)
    refs = []
    for nz, b in zip(nzs, bias):
        w = (
            np.interp(1 / a_arr - 1, z, nz / np.trapezoid(nz, z))
            * np.array([ccl.h_over_h0(cc, a) for a in a_arr])
            * H0
        )
        db = (
            2
            * 1.686
            * (b - p_png)
            * fnl
            * 1.5
            * om
            * H0**2
            / (kk[None, :] ** 2 * T[None, :] * d_md[:, None])
        )
        t = ccl.Tracer()
        t.add_tracer(
            cc, kernel=(chi_arr[::-1], w[::-1]), transfer_ka=(a_arr, np.log(kk), b + db)
        )
        refs.append(t)
    for i, j in [(0, 0), (0, 1), (1, 1)]:
        summary(
            f"p={p_png} g{i}g{j}",
            rel(
                cl_png[f"g[{i}]", f"g[{j}]"], ccl.angular_cl(cc, refs[i], refs[j], ells)
            ),
        )

# %% [markdown]
# ## FFTLog vs CCL non-Limber
#
# `l_limber=600` makes CCL integrate exactly for every ℓ ≤ 500 (`l_limber=-1`
# would mean Limber everywhere). Differences at ℓ ≲ 20 in the small cross-spectra
# between well-separated bins are at the level of CCL's own accuracy settings.

# %%
tracers = {
    "g": [
        ct.NumberCounts(
            z, nz, (ct.Density(), ct.RSD(), ct.Magnification(s_mag)), ct.bias.Linear(b)
        )
        for nz, b in zip(nzs, bias)
    ],
    "kappa": [ct.CMBLensing()],
}
model = ct.Model(tracers, ells, cosmology, ct.FFTLog(n_chi=2048))
cl = model.cl(model.default_params())
g_rsd = [
    ccl.NumberCountsTracer(
        cc,
        has_rsd=True,
        dndz=(z, nz),
        bias=(z, b * np.ones_like(z)),
        mag_bias=(z, s_mag * np.ones_like(z)),
    )
    for nz, b in zip(nzs, bias)
]
pairs = {
    "g0 g0": ("g[0]", "g[0]", g_rsd[0], g_rsd[0]),
    "g1 g1": ("g[1]", "g[1]", g_rsd[1], g_rsd[1]),
    "g0 kappa": ("g[0]", "kappa[0]", g_rsd[0], kappa_ccl),
    "kappa kappa": ("kappa[0]", "kappa[0]", kappa_ccl, kappa_ccl),
}
fig, ax = plt.subplots(figsize=(6, 3.5))
for name, (a, b, ta, tb) in pairs.items():
    r = rel(cl[a, b], ccl.angular_cl(cc, ta, tb, ells, l_limber=600))
    summary(name, r)
    ax.semilogx(ells, r, label=name)
ax.set(xlabel=r"$\ell$", ylabel="v1 FFTLog / CCL − 1", title="Non-Limber")
ax.legend(fontsize=7)

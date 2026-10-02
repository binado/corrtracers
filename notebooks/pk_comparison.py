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
# # Linear $P(k)$ comparison: Eisenstein–Hu, CosmoPower-JAX and CAMB
#
# This notebook compares the linear matter power spectrum backends of
# `corrtracers` against CAMB at $z=0$:
#
# 1. $P(k)$ from `EisensteinHu`, `CosmoPowerJAX` and CAMB, overlaid, with the
#    residuals relative to CAMB;
# 2. the derivatives of $P(k)$ with respect to $H_0$, $\Omega_m$, $A_s$ and
#    $n_s$. The JAX backends are differentiated with `jax.jacfwd`; the CAMB
#    reference is a central finite difference. Emulators are not trained on
#    derivatives, so this is the check that matters for Fisher forecasts.
#
# $P(k)$ is in $\mathrm{Mpc}^3$ and $k$ in $1/\mathrm{Mpc}$ (no $h$ units).

# %%
import camb
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import corrtracers as ct
from corrtracers.cosmology.state import PLANCK18

jax.config.update("jax_enable_x64", True)

# %config InlineBackend.figure_format = 'retina'

# %% [markdown]
# ## Setup
#
# The fiducial cosmology is Planck 2018. The $k$ grid is restricted to the range
# covered by the emulator.

# %%
EH = ct.pk.EisensteinHu()
CP = ct.pk.CosmoPowerJAX()

FIDUCIAL = {key: float(value) for key, value in PLANCK18.items()}
K_MIN, K_MAX = 1e-4, 1.0
K = np.geomspace(max(K_MIN, CP.k_range[0]), min(K_MAX, CP.k_range[1]), 300)

BACKENDS = {"Eisenstein–Hu": EH, "CosmoPower-JAX": CP}
COLORS = {"Eisenstein–Hu": "C0", "CosmoPower-JAX": "C1", "CAMB": "black"}
STYLES = {
    "Eisenstein–Hu": {"lw": 2.0},
    "CosmoPower-JAX": {"lw": 2.0},
    "CAMB": {"lw": 1.8, "ls": "--"},
}


def camb_pk(cosmo, k):
    """Linear CAMB :math:`P(k, z=0)` in Mpc^3, interpolated onto ``k`` [1/Mpc]."""
    pars = camb.CAMBparams()
    pars.set_cosmology(
        ombh2=float(cosmo["omega_b"]),
        omch2=float(cosmo["omega_cdm"]),
        H0=100.0 * float(cosmo["h"]),
        mnu=0.0,
        num_massive_neutrinos=0,
        nnu=3.044,
        TCMB=2.7255,
    )
    pars.InitPower.set_params(
        As=float(np.exp(cosmo["ln10As"]) * 1e-10), ns=float(cosmo["n_s"])
    )
    pars.set_accuracy(AccuracyBoost=2.0)
    pars.set_matter_power(redshifts=[0.0], kmax=2.0, nonlinear=False)
    kk, _, pk = camb.get_results(pars).get_linear_matter_power_spectrum(
        hubble_units=False, k_hunit=False
    )
    return np.exp(np.interp(np.log(k), np.log(kk), np.log(pk[0])))


# %% [markdown]
# ## 1. $P(k)$ at the fiducial cosmology

# %%
pk_camb = camb_pk(FIDUCIAL, K)
pk_all = {name: np.asarray(pk(FIDUCIAL, K)) for name, pk in BACKENDS.items()}

fig, (ax, axr) = plt.subplots(
    2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
)
for name, pk in pk_all.items():
    ax.loglog(K, pk, color=COLORS[name], label=name, **STYLES[name])
    axr.semilogx(K, pk / pk_camb - 1.0, color=COLORS[name], **STYLES[name])
ax.loglog(K, pk_camb, color=COLORS["CAMB"], label="CAMB", **STYLES["CAMB"])
axr.axhline(0.0, color=COLORS["CAMB"], ls="--", lw=1)
ax.set_ylabel(r"$P(k)\ [\mathrm{Mpc}^3]$")
axr.set_ylabel(r"$P / P_{\rm CAMB} - 1$")
axr.set_xlabel(r"$k\ [1/\mathrm{Mpc}]$")
ax.legend()
fig.tight_layout()

for name, pk in pk_all.items():
    res = pk / pk_camb - 1.0
    print(
        f"{name:15s} max |res| = {np.abs(res).max():.2e}, rms = {np.sqrt(np.mean(res**2)):.2e}"
    )

# %% [markdown]
# ## 2. Derivatives with respect to $H_0$, $\Omega_m$, $A_s$, $n_s$
#
# The backends take $(\omega_b, \omega_{\rm cdm}, h, n_s, \ln 10^{10}A_s)$, so we
# differentiate through a reparametrisation. $\omega_b = \Omega_b h^2$ is held
# fixed, so varying $H_0$ at fixed $\Omega_m$ moves $\omega_{\rm cdm} =
# \Omega_m h^2 - \omega_b$. The same map is used for CAMB, so all three derivatives are
# taken along the same direction in parameter space.
#
# We plot the log-derivative $\partial \ln P / \partial \ln\theta$, which is
# dimensionless and comparable across parameters. For the residuals we show
# $\theta\,(\partial P_x - \partial P_{\rm CAMB}) / P_{\rm CAMB}$ instead of
# dividing by the CAMB derivative, which crosses zero (e.g. $n_s$ at the pivot,
# BAO wiggles). The CAMB derivative is a central difference with relative step
# `FD_STEP` (CAMB run with `AccuracyBoost=2` to suppress numerical noise); a second step is compared to show it is converged.

# %%
OMEGA_B_H2 = FIDUCIAL["omega_b"]
THETA0 = {
    "H0": 100.0 * FIDUCIAL["h"],
    "Omega_m": (FIDUCIAL["omega_b"] + FIDUCIAL["omega_cdm"]) / FIDUCIAL["h"] ** 2,
    "A_s": float(np.exp(FIDUCIAL["ln10As"]) * 1e-10),
    "n_s": FIDUCIAL["n_s"],
}
LABELS = {
    "H0": r"H_0",
    "Omega_m": r"\Omega_m",
    "A_s": r"A_s",
    "n_s": r"n_s",
}
FD_STEP = 0.02


def to_native(theta):
    """Map ``(H0, Omega_m, A_s, n_s)`` to the backend parameter dict."""
    h = theta["H0"] / 100.0
    return {
        "omega_b": OMEGA_B_H2,
        "omega_cdm": theta["Omega_m"] * h**2 - OMEGA_B_H2,
        "h": h,
        "n_s": theta["n_s"],
        "ln10As": jnp.log(1e10 * theta["A_s"]),
    }


def jax_dpk(backend, k):
    """``{name: dP/dtheta}`` via forward-mode autodiff."""
    theta = {key: jnp.asarray(value) for key, value in THETA0.items()}
    return jax.jacfwd(lambda t: backend(to_native(t), k))(theta)


def camb_dpk(name, k, step=FD_STEP):
    """Central finite difference of CAMB along parameter ``name``."""
    delta = step * THETA0[name]
    out = []
    for sign in (+1, -1):
        theta = dict(THETA0, **{name: THETA0[name] + sign * delta})
        out.append(camb_pk({k_: float(v) for k_, v in to_native(theta).items()}, k))
    return (out[0] - out[1]) / (2.0 * delta)


# %%
jax_derivs = {name: jax_dpk(pk, K) for name, pk in BACKENDS.items()}
camb_derivs = {name: camb_dpk(name, K) for name in THETA0}
camb_derivs_half = {name: camb_dpk(name, K, FD_STEP / 2) for name in THETA0}

for name in THETA0:
    d = camb_derivs[name]
    step_err = np.abs((camb_derivs_half[name] - d) * THETA0[name] / pk_camb).max()
    print(f"{name:8s} CAMB FD step sensitivity: max {step_err:.1e}")

# %%
for name, theta0 in THETA0.items():
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [2, 1]}
    )
    dcamb = camb_derivs[name]
    ref = theta0 / pk_camb
    for backend_name in BACKENDS:
        d = np.asarray(jax_derivs[backend_name][name])
        c, s = COLORS[backend_name], STYLES[backend_name]
        ax.semilogx(K, d * ref, color=c, label=backend_name, **s)
        axr.semilogx(K, (d - dcamb) * ref, color=c, **s)
    ax.semilogx(
        K,
        dcamb * ref,
        color=COLORS["CAMB"],
        label="CAMB (finite diff.)",
        **STYLES["CAMB"],
    )
    axr.axhline(0.0, color=COLORS["CAMB"], ls="--", lw=1)
    lab = LABELS[name]
    ax.set_ylabel(rf"$\partial \ln P / \partial \ln {lab}$")
    axr.set_ylabel(rf"$\Delta(\partial \ln P / \partial \ln {lab})$")
    axr.set_xlabel(r"$k\ [1/\mathrm{Mpc}]$")
    ax.legend()
    fig.tight_layout()

    for backend_name in BACKENDS:
        res = (np.asarray(jax_derivs[backend_name][name]) - dcamb) * ref
        print(
            f"{name:8s} {backend_name:15s} max |res| = {np.abs(res).max():.2e}, rms = {np.sqrt(np.mean(res**2)):.2e}"
        )

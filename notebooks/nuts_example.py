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
# # NUTS on a Gaussian $C_\ell$ likelihood
#
# `ct.gaussian_loglike` turns `Model.cl` into a log-likelihood that is pure JAX,
# so gradient-based samplers can use it directly. This notebook:
#
# - builds a small model (three galaxy-clustering bins and CMB lensing, Limber,
#   Eisenstein–Hu) and noiseless (Asimov) data at the fiducial;
# - times `cl`, `jax.grad(loglike)` (reverse mode, what NUTS calls) and
#   `jax.jacfwd(loglike)` (forward mode, what `ct.fisher` uses);
# - samples three cosmological parameters and the three biases with blackjax
#   NUTS, in coordinates whitened by the Fisher covariance;
# - compares the posterior with the Fisher Gaussian.
#
# Samplers are not corrtracers dependencies; blackjax is in the `notebooks`
# group:
#
# ```bash
# uv run --group notebooks python notebooks/nuts_example.py
# ```

# %%
from __future__ import annotations

import time
from typing import Any, Callable

import blackjax
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from blackjax.diagnostics import effective_sample_size, potential_scale_reduction
from getdist import MCSamples, plots
from getdist.gaussian_mixtures import GaussianND
from jax import Array
from jax.flatten_util import ravel_pytree

jax.config.update("jax_enable_x64", True)

from cosmograd import EisensteinHu, FlatLCDM  # noqa: E402

import corrtracers as ct  # noqa: E402

N_CHAINS = 4
N_WARMUP = 500
N_SAMPLES = 1000
SEED = 0

# %% [markdown]
# ## Model and data
#
# Three Gaussian $n(z)$ bins with shot noise and CMB lensing with a toy
# reconstruction noise. The covariance is Knox at the fiducial, with the
# galaxies on 40% of the sky and CMB lensing on 60%: cross-spectra with the
# galaxies are measured on the overlap.

# %%
z = np.linspace(1e-3, 3.0, 600)
n_bar = 3.0 * (180.0 * 60.0 / np.pi) ** 2  # 3 per arcmin^2, per steradian


def gaussian_nz(z0: float, sigma: float = 0.15) -> npt.NDArray:
    return np.exp(-0.5 * ((z - z0) / sigma) ** 2)


ells = np.arange(20, 401)
tracers = {
    "g": [
        ct.NumberCounts(
            z,
            gaussian_nz(z0),
            terms={"density": ct.Density()},
            bias=ct.bias.Linear(b),
            noise=ct.noise.Shot(n_bar),
        )
        for z0, b in [(0.4, 1.2), (0.8, 1.5), (1.2, 1.8)]
    ],
    "cmb": ct.CMBLensing(
        noise=ct.noise.Table(
            ell=jnp.asarray(ells), nl=2e-8 * (1.0 + (jnp.asarray(ells) / 1500.0) ** 2)
        )
    ),
}


def cosmology(p):
    """Physical densities omega_b, omega_cdm; h; ln10As = ln(1e10 As).

    Native EH98 supports the full redshift range used here.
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


FIDUCIAL = dict(omega_b=0.02237, omega_cdm=0.12, h=0.6736, n_s=0.9649, ln10As=3.044)
model = ct.Model(
    tracers, ells, cosmology, ct.Limber(n_k=512), fiducial=FIDUCIAL, k_range=(1e-5, 1e3)
)
cov = ct.GaussianCovariance({"g": 0.4, "cmb": 0.6})
fid = model.default_params()
print(model.labels)

# %% [markdown]
# The sampled parameters $\theta$ are a sub-pytree; everything else is closed
# over at the fiducial.

# %%
COSMO = ("omega_cdm", "h", "ln10As")
theta_fid = {
    "cosmo": {k: jnp.asarray(fid["cosmo"][k]) for k in COSMO},
    "b": jnp.array([g["b"] for g in fid["tracers"]["g"]]),
}


def params_of(theta: dict) -> dict:
    """Full ``Model.cl`` parameters with ``theta`` substituted."""
    tracers = {
        "g": [{**g, "b": theta["b"][i]} for i, g in enumerate(fid["tracers"]["g"])],
        "cmb": fid["tracers"]["cmb"],
    }
    return {**fid, "cosmo": {**fid["cosmo"], **theta["cosmo"]}, "tracers": tracers}


def cl_fn(theta: dict) -> ct.Cl:
    return model.cl(params_of(theta))


data = jax.jit(cl_fn)(theta_fid)  # Asimov: the model at the fiducial
loglike = jax.jit(ct.gaussian_loglike(cl_fn, data, cov))
print("ln L(fid) =", float(loglike(theta_fid)))

# %% [markdown]
# ## Forward vs reverse mode
#
# For a scalar likelihood with $P$ parameters, `jax.grad` costs a few forward
# passes whatever $P$ is, while `jacfwd` carries $P$ tangents. The integrator
# checkpoints its multipole map, so `grad` stores only each batch's inputs and
# recomputes the sources on the backward sweep: memory stays bounded by the
# integrator's `ell_batch_size` as under `jacfwd`.

# %%
flat_fid, unravel = ravel_pytree(theta_fid)
names = ct.path_names(theta_fid)


def timed(
    fn: Callable[[Array], Any], x: Array, repeat: int = 10
) -> tuple[float, float]:
    """Compile time and mean run time (seconds) of ``jax.jit(fn)`` at ``x``."""
    jitted = jax.jit(fn)
    t0 = time.perf_counter()
    jax.block_until_ready(jitted(x))
    compile_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(jitted(x))
    return compile_s, (time.perf_counter() - t0) / repeat


def flat_loglike(x: Array) -> Array:
    return loglike(unravel(x))


for label, fn in [
    ("cl", lambda x: cl_fn(unravel(x)).signal),
    ("loglike", flat_loglike),
    ("grad(loglike)", jax.grad(flat_loglike)),
    ("jacfwd(loglike)", jax.jacfwd(flat_loglike)),
]:
    compile_s, run_s = timed(fn, flat_fid)
    print(f"{label:>16}: compile {compile_s:6.2f} s, run {1e3 * run_s:7.2f} ms")

grad_rev = jax.grad(flat_loglike)(flat_fid + 1e-3)
grad_fwd = jax.jacfwd(flat_loglike)(flat_fid + 1e-3)
print(
    "max |grad - jacfwd| / max |jacfwd| =",
    float(jnp.max(jnp.abs(grad_rev - grad_fwd)) / jnp.max(jnp.abs(grad_fwd))),
)

# %% [markdown]
# ## Fisher matrix
#
# On Asimov data the Hessian of $\ln L$ is the Fisher matrix; with unequal sky
# fractions it differs slightly from `ct.fisher`, whose trace form only
# approximates the footprint overlap. We use the Hessian: it is exactly the
# curvature NUTS will see.

# %%
fisher = -np.asarray(jax.jit(jax.hessian(flat_loglike))(flat_fid))
fisher_cov = np.linalg.inv(fisher)
sigma_fisher = np.sqrt(np.diag(fisher_cov))
trace_form = np.asarray(ct.fisher(cl_fn, theta_fid, cov))
sigma_trace = np.sqrt(np.diag(np.linalg.inv(trace_form)))
for name, s, s_tr in zip(names, sigma_fisher, sigma_trace):
    print(f"{name:>16}: sigma = {s:.4g}  (ct.fisher: {s_tr:.4g})")

# %% [markdown]
# ## Priors
#
# Flat boxes, wide compared with the Fisher errors. The log-density is
# $-\infty$ outside, which NUTS handles by rejecting the trajectory.

# %%
lower = ravel_pytree(
    {"cosmo": {"omega_cdm": 0.08, "h": 0.5, "ln10As": 2.5}, "b": jnp.full(3, 0.5)}
)[0]
upper = ravel_pytree(
    {"cosmo": {"omega_cdm": 0.16, "h": 0.9, "ln10As": 3.5}, "b": jnp.full(3, 3.0)}
)[0]


def logdensity(x: Array) -> Array:
    inside = jnp.all((x > lower) & (x < upper))
    return jnp.where(inside, flat_loglike(x), -jnp.inf)


# %% [markdown]
# ## NUTS
#
# The parameters differ in scale by orders of magnitude ($\sigma \approx 0.002$
# for `omega_cdm`, $0.01$ for the biases). blackjax regularises its mass-matrix
# estimate towards $10^{-3}\,\mathbb{1}$, which swamps a variance of $10^{-6}$,
# so we sample whitened coordinates $u = L^{-1}(x - x_\mathrm{fid})$ with
# $L L^\mathsf{T}$ the Fisher covariance: the posterior is then close to a unit
# Gaussian. One window adaptation (step size and dense mass matrix), then
# `N_CHAINS` chains from over-dispersed starts.

# %%
chol = jnp.asarray(np.linalg.cholesky(fisher_cov))


def to_params(u: Array) -> Array:
    return flat_fid + chol @ u


def logdensity_u(u: Array) -> Array:
    return logdensity(to_params(u))  # constant Jacobian, dropped


key = jax.random.key(SEED)
key, k_warm, k_init, k_run = jax.random.split(key, 4)

warmup = blackjax.window_adaptation(
    blackjax.nuts, logdensity_u, is_mass_matrix_diagonal=False
)
u_fid = jnp.zeros_like(flat_fid)
t0 = time.perf_counter()
# blackjax's `RunFn` protocol omits `num_steps`, which `run` accepts.
(warm_state, tuned), _ = warmup.run(k_warm, u_fid, num_steps=N_WARMUP)  # ty: ignore[unknown-argument]
jax.block_until_ready(warm_state)
print(
    f"warmup: {time.perf_counter() - t0:.1f} s, step size {float(tuned['step_size']):.3g}"
)

nuts = blackjax.nuts(logdensity_u, **tuned)


def run_chain(key: Array, u0: Array) -> tuple[Array, Array, Array]:
    """``N_SAMPLES`` positions, acceptance rates and step counts of one chain."""

    def step(state, key):
        state, info = nuts.step(key, state)
        return state, (state.position, info.acceptance_rate, info.num_integration_steps)

    keys = jax.random.split(key, N_SAMPLES)
    _, out = jax.lax.scan(step, nuts.init(u0), keys)
    return out


u0 = 2.0 * jax.random.normal(k_init, (N_CHAINS, flat_fid.size))
t0 = time.perf_counter()
u_chains, accept, n_steps = jax.jit(jax.vmap(run_chain))(
    jax.random.split(k_run, N_CHAINS), u0
)
u_chains = jax.block_until_ready(u_chains)
print(
    f"sampling: {time.perf_counter() - t0:.1f} s, mean acceptance "
    f"{float(accept.mean()):.2f}, mean leapfrog steps {float(n_steps.mean()):.1f}"
)
positions = jax.vmap(jax.vmap(to_params))(u_chains)

# %% [markdown]
# ## Diagnostics
#
# $\hat R$ close to 1 and posterior widths close to the Fisher errors: the
# likelihood is nearly Gaussian in these parameters.

# %%
burn = N_SAMPLES // 5
chains = positions[:, burn:]
r_hat = np.asarray(potential_scale_reduction(chains))
ess = np.asarray(effective_sample_size(chains))
samples = np.asarray(chains.reshape(-1, flat_fid.size))
sigma_post = samples.std(axis=0)
print(
    f"{'parameter':>16} {'R_hat':>7} {'ESS':>7} {'sigma_post':>11} {'sigma_F':>9} {'ratio':>6}"
)
for i, name in enumerate(names):
    print(
        f"{name:>16} {r_hat[i]:7.4f} {ess[i]:7.0f} {sigma_post[i]:11.4g} "
        f"{sigma_fisher[i]:9.4g} {sigma_post[i] / sigma_fisher[i]:6.2f}"
    )

# %%
labels = [n.replace("cosmo.", "").replace("[", "_").replace("]", "") for n in names]
mc = MCSamples(samples=samples, names=labels, labels=labels, label="NUTS")
gauss = GaussianND(
    np.asarray(flat_fid), fisher_cov, names=labels, labels=labels, label="Fisher"
)
g = plots.get_subplot_plotter()
g.triangle_plot([mc, gauss], filled=[True, False])
plt.show()

# %% [markdown]
# ## numpyro
#
# The same log-likelihood works with numpyro through `numpyro.factor`:
#
# ```python
# import numpyro
# import numpyro.distributions as dist
#
# def numpyro_model():
#     x = jnp.stack([numpyro.sample(n, dist.Uniform(lo, hi))
#                    for n, lo, hi in zip(labels, lower, upper)])
#     numpyro.factor("loglike", flat_loglike(x))
#
# mcmc = numpyro.infer.MCMC(numpyro.infer.NUTS(numpyro_model), num_warmup=500, num_samples=1000)
# mcmc.run(jax.random.key(0))
# ```

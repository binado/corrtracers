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
# # Euclid g[9] term by term: corrtracers vs pyccl
#
# The Euclid photometric bin $z \in [1, 1.1]$ (g[9] of the Euclid × BBH forecast, the bin
# of Fig. 1 of Pedrotti et al. 2025, arXiv:2504.10482) split into density, RSD
# and magnification contributions, computed by corrtracers and by pyccl with the
# same $n(z)$, bias, magnification slope and linear $P(k)$.
#
# corrtracers reads the CCL linear $P(k, z=0)$ through `ct.Tabulated`, so
# the residuals measure the projection (windows, growth, Limber/FFTLog), not the
# Boltzmann solver. A last section compares native CosmoPower on low-z windows.
#
# Both photo-z conventions of the Euclid × BBH forecast are compared: `"relative"`
# ($\sigma_z = 0.05\,z$, which reproduces the paper's Fig. 3) and `"euclid"`
# ($\sigma_z = 0.05\,(1+z)$). Pedrotti+25 values read by eye off their Fig. 1
# are used only for the printed density×RSD ratio below; they are rough
# (about 20%).

# %%
from pathlib import Path
from typing import Any

import jax
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyccl as ccl
from cosmograd import EisensteinHu, FlatLCDM
from cosmograd.perturbations.cosmopower import CosmoPower
from scipy.interpolate import CubicSpline

import corrtracers as ct
from corrtracers.utils.windows import lognormal_bin_probability, photoz_bin_probability

jax.config.update("jax_enable_x64", True)

# %config InlineBackend.figure_format = 'retina'

try:
    ROOT_DIR = Path(__file__).resolve().parent.parent
except NameError:  # running as a notebook
    cwd = Path.cwd()
    ROOT_DIR = cwd.parent if cwd.name == "notebooks" else cwd
OUTPUT_DIR = ROOT_DIR / "outputs/euclid_g9_pyccl"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## Setup
#
# Cosmology, bin edges, $b(z)$ and $s(z)$ follow a Euclid × BBH forecast baseline
# setup; $b$ and $s$ are taken at the bin centre, as there.

# %%
ELLS = np.arange(5, 301)
Z = np.linspace(1e-3, 2.5, 1024)
Z_MIN, Z_MAX = 1.0, 1.1
Z_CENTER = 0.5 * (Z_MIN + Z_MAX)
PHOTOZ_SIGMA = 0.05
N_CHI = 2048

h = 0.674
Omega_b_h2 = 0.02237
Omega_c_h2 = 0.1200
A_s = 2.10e-9
n_s = 0.965
FIDUCIAL = {
    "omega_b": Omega_b_h2,
    "omega_cdm": Omega_c_h2,
    "h": h,
    "n_s": n_s,
    "ln10As": float(np.log(1e10 * A_s)),
}

pyccl_cosmology: Any = ccl.Cosmology(
    Omega_c=Omega_c_h2 / h**2,
    Omega_b=Omega_b_h2 / h**2,
    h=h,
    n_s=n_s,
    A_s=A_s,
    m_nu=0.0,
    Neff=3.044,
    T_CMB=2.7255,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="linear",
)


def native_cosmology(p):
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


TABLE_K = np.geomspace(1e-5, 50.0, 4000)
TABLE_P = np.asarray(pyccl_cosmology.linear_power(TABLE_K, 1.0))


def cosmology(p):
    return ct.Tabulated(native_cosmology(p), TABLE_K, TABLE_P)


def emulator_cosmology(p):
    return CosmoPower(native_cosmology(p).background)


def b_gal(z: float) -> float:
    """Euclid photometric galaxy bias (cubic fit of the Euclid × BBH forecast)."""
    return 0.5125 + 1.377 * z + 0.222 * z**2 - 0.249 * z**3


def s_gal(z: float) -> float:
    """Euclid photometric magnification slope (the Euclid × BBH forecast)."""
    return 0.0842 + 0.0532 * z + 0.298 * z**2 - 0.0113 * z**3


B_BIN = b_gal(Z_CENTER)
S_BIN = s_gal(Z_CENTER)
print(f"b = {B_BIN:.3f}, s = {S_BIN:.3f}")

# %% [markdown]
# Euclid $dN/dz$ from Table 1 of arXiv:2110.05435, splined as in the Euclid × BBH forecast
# (the overall normalisation drops out of $C_\ell$), times each photo-z
# selection.

# %%
euclid_table = pd.DataFrame(
    [
        [0.0, 0.0],
        [0.14, 0.758],
        [0.26, 2.607],
        [0.39, 4.117],
        [0.53, 3.837],
        [0.69, 3.861],
        [0.84, 3.730],
        [1.0, 3.000],
        [1.14, 2.827],
        [1.3, 1.800],
        [1.44, 1.078],
        [1.62, 0.522],
        [1.78, 0.360],
        [1.91, 0.251],
        [2.5, 0.0],
    ],
    columns=["z_bar", "n_z"],
)
dndz_total = np.clip(
    CubicSpline(euclid_table["z_bar"], euclid_table["n_z"], bc_type="periodic")(Z),
    0.0,
    None,
)
PHOTOZ = {
    "relative": lognormal_bin_probability(Z, Z_MIN, Z_MAX, PHOTOZ_SIGMA),
    "euclid": photoz_bin_probability(Z, Z_MIN, Z_MAX, PHOTOZ_SIGMA),
}
NZ = {name: dndz_total * sel for name, sel in PHOTOZ.items()}

fig, ax = plt.subplots(figsize=(6, 3.5))
for name, nz in NZ.items():
    ax.plot(Z, nz / np.trapezoid(nz, Z), label=name)
ax.axvspan(Z_MIN, Z_MAX, color="0.9", zorder=0)
ax.set(xlim=(0.6, 1.6), xlabel="$z$", ylabel=r"normalised $n(z)$")
ax.legend(title="photo-z error")
fig.savefig(OUTPUT_DIR / "redshift_distribution.pdf", dpi=300)

# %% [markdown]
# ## Term-by-term spectra
#
# corrtracers: `Model.cl_slots` of one `NumberCounts` with density, RSD and
# magnification terms. pyccl: one `NumberCountsTracer` per term (``bias=None``
# switches the density term off), crossed pairwise. Cross terms of the
# auto-spectrum are counted twice. pyccl's Limber uses ``l_limber=0``; its
# non-Limber spectra use FKEM up to the largest multipole.

# %%
TERMS: dict[str, ct.Term] = {
    "density": ct.Density(),
    "rsd": ct.RSD(),
    "magnification": ct.Magnification(s=S_BIN),
}
PAIRS = [
    ("density", "density"),
    ("density", "rsd"),
    ("rsd", "rsd"),
    ("density", "magnification"),
    ("magnification", "magnification"),
    ("rsd", "magnification"),
]


def pair_label(a: str, b: str) -> str:
    return a if a == b else f"{a}×{b}"


def corrtracers_terms(
    nz: npt.NDArray,
    integrator: ct.Limber | ct.FFTLog,
    model_cosmology=cosmology,
    *,
    k_range=(1e-5, 50.0),
) -> dict[str, npt.NDArray]:
    """Term-pair contributions to :math:`C_\\ell^{gg}` from corrtracers."""
    tracer = ct.NumberCounts(Z, nz, TERMS, ct.bias.Linear(B_BIN))
    model = ct.Model(
        {"g": [tracer]},
        ELLS,
        model_cosmology,
        integrator,
        fiducial=FIDUCIAL,
        k_range=k_range,
    )
    params = model.default_params()
    params["cosmo"] = dict(FIDUCIAL)
    slots = jax.jit(model.cl_slots)(params)
    signal = np.asarray(slots.signal)
    index = {label.rsplit(".", 1)[1]: i for i, label in enumerate(slots.labels)}
    return {
        pair_label(a, b): (1.0 if a == b else 2.0) * signal[:, index[a], index[b]]
        for a, b in PAIRS
    }


def pyccl_terms(nz: npt.NDArray, *, non_limber: bool) -> dict[str, npt.NDArray]:
    """Term-pair contributions to :math:`C_\\ell^{gg}` from pyccl."""
    chi = ccl.comoving_radial_distance(pyccl_cosmology, 1.0 / (1.0 + Z))
    common = {"dndz": (Z, nz), "n_samples": len(Z)}
    tracers = {
        "density": ccl.NumberCountsTracer(
            pyccl_cosmology,
            has_rsd=False,
            bias=(Z, np.full_like(Z, B_BIN)),
            **common,
        ),
        "rsd": ccl.NumberCountsTracer(pyccl_cosmology, has_rsd=True, **common),
        "magnification": ccl.NumberCountsTracer(
            pyccl_cosmology,
            has_rsd=False,
            mag_bias=(Z, np.full_like(Z, S_BIN)),
            **common,
        ),
    }
    kwargs: dict[str, Any] = {"l_limber": 0}
    if non_limber:
        kwargs = {
            "l_limber": int(ELLS[-1] + 10),
            "fkem_chi_min": float(chi[1]),
            "fkem_Nchi": N_CHI,
        }
    return {
        pair_label(a, b): (1.0 if a == b else 2.0)
        * ccl.angular_cl(
            pyccl_cosmology,
            tracers[a],
            tracers[b],
            ELLS,
            p_of_k_a="delta_matter:delta_matter",
            **kwargs,
        )
        for a, b in PAIRS
    }


limber = ct.Limber(n_chi=N_CHI)
fftlog = ct.FFTLog(n_chi=N_CHI)
results: dict[tuple[str, str], dict[str, npt.NDArray]] = {}
for name, nz in NZ.items():
    results[name, "ct limber"] = corrtracers_terms(nz, limber)
    results[name, "ct fftlog"] = corrtracers_terms(nz, fftlog)
    results[name, "ccl limber"] = pyccl_terms(nz, non_limber=False)
    results[name, "ccl non-limber"] = pyccl_terms(nz, non_limber=True)

# %% [markdown]
# ### Pedrotti+25 Fig. 1, read by eye
#
# Galaxy–galaxy panel; all contributions plotted there are positive.

# %%
PAPER = {
    "density": {10: 2.0e-6, 50: 3.5e-6, 100: 2.6e-6, 200: 1.4e-6, 300: 8.0e-7},
    "density×rsd": {10: 2.0e-7, 50: 3.0e-8, 100: 1.2e-8, 200: 2.5e-9, 300: 8.0e-10},
    "rsd": {10: 5.0e-8, 30: 6.0e-9, 50: 2.0e-9, 100: 1.0e-10},
    "magnification": {10: 1.9e-8, 100: 6.0e-9, 300: 1.7e-9},
    "density×magnification": {10: 7.0e-10, 75: 2.3e-9, 300: 1.2e-9},
}

# %% [markdown]
# ## Comparison
#
# Top: $|C_\ell|$ per contribution. Bottom: absolute relative residual against pyccl's
# non-Limber (FKEM) spectra, the exact reference, for both corrtracers
# integrators and for pyccl's own Limber (whose RSD terms are far off).

# %%
STYLES = {
    "ct limber": {"color": "C0", "lw": 2.0},
    "ct fftlog": {"color": "C1", "lw": 2.0},
    "ccl limber": {"color": "C0", "lw": 1.2, "ls": ":"},
    "ccl non-limber": {"color": "C1", "lw": 1.2, "ls": ":"},
}
REFERENCE = "ccl non-limber"


def plot_comparison(photoz: str) -> plt.Figure:
    labels = [pair_label(a, b) for a, b in PAIRS]
    fig, axes = plt.subplots(
        2,
        len(labels),
        figsize=(3.2 * len(labels), 5.5),
        sharex=True,
        gridspec_kw={"height_ratios": [2.5, 1]},
    )
    for col, label in enumerate(labels):
        ax, ax_res = axes[:, col]
        for method, style in STYLES.items():
            cl = results[photoz, method][label]
            ax.plot(ELLS, np.abs(cl), label=method, **style)
        b = results[photoz, REFERENCE][label]
        for method in ("ct limber", "ct fftlog", "ccl limber"):
            a = results[photoz, method][label]
            res = np.divide(a - b, b, out=np.full_like(a, np.nan), where=b != 0)
            ax_res.plot(ELLS, np.abs(res) + 1e-30, **STYLES[method])
        ax.set(yscale="log", title=label.replace("×", r" $\times$ "))
        ax_res.set(yscale="log", xlabel=r"$\ell$")
        ax.grid(alpha=0.3)
        ax_res.grid(alpha=0.3)
    axes[0, 0].set_ylabel(r"$|C_\ell|$")
    axes[1, 0].set_ylabel("Residuals")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(rf"g[9], $z \in [{Z_MIN}, {Z_MAX}]$, photo-z error: {photoz}")
    fig.tight_layout()
    return fig


for photoz in NZ:
    fig = plot_comparison(photoz)
    fig.savefig(OUTPUT_DIR / f"comparison_{photoz}.pdf", dpi=300)

# %% [markdown]
# ### Summary at a few multipoles

# %%
rows = []
for (photoz, method), terms in results.items():
    for label, cl in terms.items():
        row: dict[str, Any] = {"photoz": photoz, "method": method, "term": label}
        row |= {f"ℓ={ell}": cl[ELLS == ell][0] for ell in (10, 50, 100, 300)}
        rows.append(row)
summary = pd.DataFrame(rows).set_index(["photoz", "term", "method"]).sort_index()
with pd.option_context("display.float_format", "{:.2e}".format):
    print(summary.to_string())

# %% [markdown]
# Density×RSD as a fraction of density, against the paper.

# %%
for photoz in NZ:
    for method in ("ct limber", "ccl limber"):
        terms = results[photoz, method]
        ratio = terms["density×rsd"] / terms["density"]
        print(
            f"{photoz:9s} {method:11s}",
            " ".join(f"ℓ={ell}: {ratio[ELLS == ell][0]:.3f}" for ell in (10, 50, 300)),
        )
paper_ratio = {
    ell: PAPER["density×rsd"][ell] / PAPER["density"][ell] for ell in (10, 50, 300)
}
print(
    "paper (by eye)       ", " ".join(f"ℓ={k}: {v:.3f}" for k, v in paper_ratio.items())
)

# %% [markdown]
# ## CosmoPower-JAX vs CCL linear $P(k)$
#
# Compare native CosmoPower on these supported low-z windows (Limber, `"relative"`
# photo-z), only the power-spectrum backend changes.

# %%
emulated = corrtracers_terms(
    NZ["relative"], limber, emulator_cosmology, k_range=(1e-5, 9.8)
)
fig, ax = plt.subplots(figsize=(6, 3.5))
for label in ("density", "density×rsd", "rsd"):
    ref = results["relative", "ct limber"][label]
    ax.plot(ELLS, emulated[label] / ref - 1.0, label=label.replace("×", r" $\times$ "))
ax.set(xlabel=r"$\ell$", ylabel="CosmoPower-JAX / CCL $-$ 1")
ax.axhline(0.0, color="0.5", lw=0.8)
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "cosmopower_ratio.pdf", dpi=300)

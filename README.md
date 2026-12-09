# ellx

Differentiable angular cross-spectra of cosmological tracers — CMB lensing, galaxy clustering, weak lensing, peculiar velocities and binary black hole clustering — written in [JAX](https://docs.jax.dev). It implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381).

Because `model.cl(params)` is a pure JAX function, C_ℓ are differentiable with respect to cosmological and nuisance parameters, and the Fisher matrix is a single `jax.jacfwd` (no finite-difference step sizes, no Boltzmann-code calls).

> **v1 is a rewrite.** The numba kernels, CAMB/CLASS backends and the stateful `Kernel`/`Observable`/`Parameter` classes are gone. The last v0 release is the `v0-final` tag. See [CHANGELOG.md](CHANGELOG.md) and [docs/jax-api.md](docs/jax-api.md).

## Installation

Requires Python 3.12 or later. Cosmological backgrounds, growth and analytic or
emulated power spectra use [cosmograd](https://github.com/binado/cosmograd).

```shell
uv sync                          # runtime + dev tools
uv sync --extra emulator         # CosmoPower-JAX power-spectrum backend
uv sync --group notebooks        # pyccl, camb, jupytext, ... for validation notebooks
```

## Quick start

```python
import jax

jax.config.update(
    "jax_enable_x64", True
)  # required; checked, never set, by the package
import numpy as np
import fimx
from cosmograd import EisensteinHu, FlatLCDM

import ellx

z = np.linspace(0, 3, 300)
nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)

# Each tracer carries a unique label (letters, digits, underscores) that names
# its observable and keys its entry in params["tracers"].
tracers = [
    ellx.galaxy_clustering(
        "g_0",
        z,
        nz,
        ellx.bias.Linear(1.2),
        rsd=True,  # term switches: density (default), rsd, magnification, png
        png=float(ellx.bias.universal_bphi(1.2)),
        noise=ellx.noise.Shot(n_bar=1e7),
    ),
    ellx.cmb_lensing("kappa"),
]
model = ellx.Model(
    tracers,
    ells=np.arange(2, 501),
    cosmology=lambda p: EisensteinHu(FlatLCDM(**p)),
    # or ellx.Limber(zmax=...); zmin, zmax = redshift range of the chi grid, which must
    # cover every window; ell_batch_size = multipoles per lax.map step (bounds memory)
    integrator=ellx.FFTLog(zmax=1090.0, n_chi=2048, ell_batch_size=32),
    fiducial=dict(
        H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044
    ),
)

# Galaxy parameters include {"b": 1.2, "bphi": ...}.
params = model.default_params()
cl = jax.jit(model.cl)(params)  # ellx.Cl
cl["g_0", "kappa"]  # label lookup
```

The factory receives `params["cosmo"]` unchanged. Here `H0` is in km/s/Mpc,
`omega_m` and `omega_b` are fractional densities, and `ln10as = ln(1e10 A_s)`.
`default_params()` copies the explicit fiducial and adds top-level `fNL=0` and
tracer parameters. Build emulator backends with `extrapolate=True` so the
linear spectrum continues outside their trained k range; `Model` does not guard this.

Projection assumes flat geometry and scale-independent growth. For low-redshift
windows, a factory may return native `cosmograd.perturbations.cosmopower.CosmoPower`
instead; its growth is valid only through z=5, and CosmoPower with CMB lensing is
unsupported. `ellx.CMBLensing(z_source=1090.0)` has a configurable static source
plane. `ellx.Tabulated(perturbations, k, pk)` retains fixed P(k,0) tables.

### Fisher forecasts

Free parameters are the leaves of `theta`; everything else is closed over by `reparam`.

```python
def reparam(theta):
    p = model.default_params()
    p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
    p["fNL"] = theta["fNL"]
    p["tracers"]["g_0"]["b"] = theta["b_g"]  # retain PNG response defaults
    return p


theta = {"cosmo": {"omega_m": 0.3137721, "H0": 67.36}, "fNL": 0.0, "b_g": 1.2}
cov = ellx.GaussianCovariance(
    f_sky={"g_*": 0.4, "kappa": 0.4}, ell_ranges={"kappa": (8, 500)}
)
F = ellx.fisher(lambda th: model.cl(reparam(th)), theta, cov)
F = ellx.to_fimx(F, ellx.path_names(theta))  # optional: labelled fimx matrix
F = fimx.marginalize(F, ellx.matching(F.row.values.tolist(), "b_*"))
fimx.errors(F).sel(parameter="fNL")
```

Parameter names come from the tree path of `theta` (`fNL`, `b_g`, `tracers.g_3.b`), `ellx.fisher` returns a plain `jax.Array` in that order. [fimx](https://github.com/binado/fimx) (`pip install ellx[fimx]`, Python ≥ 3.12) does the labelled post-processing: `ellx.to_fimx` attaches the names, `ellx.matching(names, "b_*")` turns `fnmatch` globs into the names `fimx.marginalize`, `fimx.fix` and `fimx.combine` take, and `fimx.io.save_dataset` plus `fimx plot corner a.h5 b.h5` and `fimx plot matrix a.h5` (extras `fimx[cli,plotting]`) save and overlay runs and draw stored-covariance correlation heatmaps.

### Likelihood

`ellx.gaussian_loglike(cl_fn, data, cov)` returns a pure `theta -> ln L` (Gaussian in the unique-pair spectra, Knox covariance fixed at the fiducial), ready for `jax.value_and_grad` and gradient-based samplers; see `notebooks/nuts_example.py` for blackjax NUTS.

## Design in brief

- **One pure function.** `model.cl(params) -> Cl`; `Model` is closed over, not a pytree.
- **Static vs traced.** Terms, ℓ, grids and FFTLog plans are fixed at construction; only θ is traced.
- **Rank-1 transfers.** `T(k, z) = k_part(k) · z_part(z)` (`k_part` from `compute_transfer_functions`), so the FFTLog acts once per slot on `W(χ) z_part(z(χ))`.
- **Units.** χ in Mpc, k and H in 1/Mpc (c = 1).
- **Components.** Terms: `Density`, `RSD`, `PNG`, `Magnification`, `Lensing`, `Velocity`. Tracers: `NumberCounts`, `DistanceCounts` (binned in luminosity distance), `WeakLensing`, `CMBLensing`, `PeculiarVelocity`. Native spectra: cosmograd `EisensteinHu` and `CosmoPower`; fixed tables: `ellx.Tabulated`. Integrators: `Limber` (on the χ grid; extended-Limber stencil for `RSD`/`Velocity`), `FFTLog`.

## Development

```shell
uv run ruff format && uv run ruff check --fix && uv run ty check
```

The pytest suite is being rebuilt for v1.

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. JCAP, 2023(05), 002.

PNG responses are explicit: `PNG(bphi=...)` initializes
`params["tracers"][...]["terms"]["png"]["bphi"]`.
`ellx.bias.universal_bphi(b, p=1.0)` supplies a fiducial value; subsequent
density-bias changes leave the response independent.

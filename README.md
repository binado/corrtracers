# corrtracers

Differentiable angular cross-spectra of cosmological tracers — CMB lensing, galaxy clustering, weak lensing, peculiar velocities and binary black hole clustering — written in [JAX](https://docs.jax.dev). It implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381).

Because `model.cl(params)` is a pure JAX function, C_ℓ are differentiable with respect to cosmological and nuisance parameters, and the Fisher matrix is a single `jax.jacfwd` (no finite-difference step sizes, no Boltzmann-code calls).

> **v1 is a rewrite.** The numba kernels, CAMB/CLASS backends and the stateful `Kernel`/`Observable`/`Parameter` classes are gone. The last v0 release is the `v0-final` tag. See [CHANGELOG.md](CHANGELOG.md) and [docs/jax-api.md](docs/jax-api.md).

## Installation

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
import corrtracers as ct

z = np.linspace(0, 3, 300)
nz = np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2)

tracers = {
    "g": [
        ct.NumberCounts(
            z,
            nz,
            terms={
                "density": ct.Density(),
                "rsd": ct.RSD(),
                "png": ct.PNG(bphi=float(ct.bias.universal_bphi(1.2))),
            },
            bias=ct.bias.Linear(1.2),
            noise=ct.noise.Shot(n_bar=1e7),
        )
    ],
    "kappa": [ct.CMBLensing()],
}
model = ct.Model(
    tracers,
    ells=np.arange(2, 501),
    cosmology=ct.Cosmology(pk=ct.pk.EisensteinHu()),  # or ct.pk.CosmoPowerJAX()
    # or ct.Limber(); ell_batch_size = multipoles per lax.map step (bounds memory)
    integrator=ct.FFTLog(n_chi=2048, ell_batch_size=32),
)

# Galaxy parameters include {"b": 1.2, "terms": {"png": {"bphi": ...}}}.
params = model.default_params()
cl = jax.jit(model.cl)(params)  # ct.Cl
cl["g.0", "kappa.0"]  # label lookup
```

### Fisher forecasts

Free parameters are the leaves of `theta`; everything else is closed over by `reparam`.

```python
def reparam(theta):
    p = model.default_params()
    p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
    p["tracers"]["g"][0]["b"] = theta["b_g"]  # retain PNG response defaults
    return p


theta = {"cosmo": {"omega_cdm": 0.12, "h": 0.6736, "fNL": 0.0}, "b_g": 1.2}
cov = ct.GaussianCovariance(
    f_sky={"g": 0.4, "kappa": 0.4}, ell_ranges={"kappa": (8, 500)}
)
F = ct.fisher(lambda th: model.cl(reparam(th)), theta, cov)
F = ct.to_fimx(F, ct.path_names(theta))  # optional: labelled fimx matrix
F = fimx.marginalize(F, ct.matching(F.row.values.tolist(), "b_*"))
fimx.errors(F).sel(parameter="cosmo.fNL")
```

Parameter names come from the tree path of `theta` (`cosmo.fNL`, `b_g`, `tracers.g.3.b`), `ct.fisher` returns a plain `jax.Array` in that order. [fimx](https://github.com/binado/fimx) (`pip install corrtracers[fimx]`, Python ≥ 3.12) does the labelled post-processing: `ct.to_fimx` attaches the names, `ct.matching(names, "b_*")` turns `fnmatch` globs into the names `fimx.marginalize`, `fimx.fix` and `fimx.combine` take, and `fimx.io.save_dataset` plus `fimx plot corner a.h5 b.h5` and `fimx plot matrix a.h5` (extras `fimx[cli,plotting]`) save and overlay runs and draw stored-covariance correlation heatmaps.

### Likelihood

`ct.gaussian_loglike(cl_fn, data, cov)` returns a pure `theta -> ln L` (Gaussian in the unique-pair spectra, Knox covariance fixed at the fiducial), ready for `jax.value_and_grad` and gradient-based samplers; see `notebooks/nuts_example.py` for blackjax NUTS.

## Design in brief

- **One pure function.** `model.cl(params) -> Cl`; `Model` is closed over, not a pytree.
- **Static vs traced.** Terms, ℓ, grids and FFTLog plans are fixed at construction; only θ is traced.
- **Rank-1 transfers.** `T(k, z) = k_part(k) · z_part(z)`, so the FFTLog acts once per slot on `W(χ) z_part(z(χ))`.
- **Units.** χ in Mpc, k and H in 1/Mpc (c = 1).
- **Components.** Terms: `Density`, `RSD`, `PNG`, `Magnification`, `Lensing`, `Velocity`. Tracers: `NumberCounts`, `DistanceCounts` (binned in luminosity distance), `WeakLensing`, `CMBLensing`, `PeculiarVelocity`. Power spectra: `EisensteinHu`, `CosmoPowerJAX`, `Tabulated`. Integrators: `Limber` (on the χ grid; extended-Limber stencil for `RSD`/`Velocity`), `FFTLog`.

## Validation

[`experiments-corrtracers/notebooks/pyccl_comparison.py`](https://github.com/binado/experiments-corrtracers/blob/main/notebooks/pyccl_comparison.py) compares C_ℓ against CCL (Limber and exact non-Limber) for density, RSD, magnification, shear, PNG and CMB lensing.

## Forecast experiments

The Euclid × BBH and LSST 3×2pt + BBH notebooks, run configs and
Snakemake workflows now live in the sibling [experiments-corrtracers repository](https://github.com/binado/experiments-corrtracers).
Run forecasts from that directory.

## Development

```shell
uv run ruff format && uv run ruff check --fix && uv run ty check
```

The pytest suite is being rebuilt for v1.

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. JCAP, 2023(05), 002.

PNG responses are explicit: `PNG(bphi=...)` initializes
`params["tracers"][...]["terms"]["png"]["bphi"]`.
`ct.bias.universal_bphi(b, p=1.0)` supplies a fiducial value; subsequent
density-bias changes leave the response independent.

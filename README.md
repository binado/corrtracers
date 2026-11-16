# corrtracers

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
    cosmology=lambda p: EisensteinHu(FlatLCDM(**p)),
    # or ct.Limber(); ell_batch_size = multipoles per lax.map step (bounds memory)
    integrator=ct.FFTLog(n_chi=2048, ell_batch_size=32),
    fiducial=dict(
        H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044
    ),
    k_range=(1e-5, 1e3),
)

# Galaxy parameters include {"b": 1.2, "terms": {"png": {"bphi": ...}}}.
params = model.default_params()
cl = jax.jit(model.cl)(params)  # ct.Cl
cl["g.0", "kappa.0"]  # label lookup
```

The factory receives `params["cosmo"]` unchanged. Here `H0` is in km/s/Mpc,
`omega_m` and `omega_b` are fractional densities, and `ln10as = ln(1e10 A_s)`.
`default_params()` copies the explicit fiducial and adds top-level `fNL=0` and
tracer parameters. `k_range` is the caller's trusted range in 1/Mpc.

Projection assumes flat geometry and scale-independent growth. For low-redshift
windows, a factory may return native `cosmograd.perturbations.cosmopower.CosmoPower`
instead; its growth is valid only through z=5, and CosmoPower with CMB lensing is
unsupported. `ct.CMBLensing(z_source=1090.0)` has a configurable static source
plane. `ct.Tabulated(perturbations, k, pk)` retains fixed P(k,0) tables, including
host-side construction with `ct.Tabulated.from_ccl(perturbations, ccl_cosmo, k)`.

### Fisher forecasts

Free parameters are the leaves of `theta`; everything else is closed over by `reparam`.

```python
def reparam(theta):
    p = model.default_params()
    p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
    p["fNL"] = theta["fNL"]
    p["tracers"]["g"][0]["b"] = theta["b_g"]  # retain PNG response defaults
    return p


theta = {"cosmo": {"omega_m": 0.3137721, "H0": 67.36}, "fNL": 0.0, "b_g": 1.2}
cov = ct.GaussianCovariance(
    f_sky={"g": 0.4, "kappa": 0.4}, ell_ranges={"kappa": (8, 500)}
)
F = ct.fisher(lambda th: model.cl(reparam(th)), theta, cov)
F = ct.to_fimx(F, ct.path_names(theta))  # optional: labelled fimx matrix
F = fimx.marginalize(F, ct.matching(F.row.values.tolist(), "b_*"))
fimx.errors(F).sel(parameter="fNL")
```

Parameter names come from the tree path of `theta` (`fNL`, `b_g`, `tracers.g.3.b`), `ct.fisher` returns a plain `jax.Array` in that order. [fimx](https://github.com/binado/fimx) (`pip install corrtracers[fimx]`, Python ≥ 3.12) does the labelled post-processing: `ct.to_fimx` attaches the names, `ct.matching(names, "b_*")` turns `fnmatch` globs into the names `fimx.marginalize`, `fimx.fix` and `fimx.combine` take, and `fimx.io.save_dataset` plus `fimx plot corner a.h5 b.h5` and `fimx plot matrix a.h5` (extras `fimx[cli,plotting]`) save and overlay runs and draw stored-covariance correlation heatmaps.

### Likelihood

`ct.gaussian_loglike(cl_fn, data, cov)` returns a pure `theta -> ln L` (Gaussian in the unique-pair spectra, Knox covariance fixed at the fiducial), ready for `jax.value_and_grad` and gradient-based samplers; see `notebooks/nuts_example.py` for blackjax NUTS.

## Design in brief

- **One pure function.** `model.cl(params) -> Cl`; `Model` is closed over, not a pytree.
- **Static vs traced.** Terms, ℓ, grids and FFTLog plans are fixed at construction; only θ is traced.
- **Rank-1 transfers.** `T(k, z) = k_part(k) · z_part(z)`, so the FFTLog acts once per slot on `W(χ) z_part(z(χ))`.
- **Units.** χ in Mpc, k and H in 1/Mpc (c = 1).
- **Components.** Terms: `Density`, `RSD`, `PNG`, `Magnification`, `Lensing`, `Velocity`. Tracers: `NumberCounts`, `DistanceCounts` (binned in luminosity distance), `WeakLensing`, `CMBLensing`, `PeculiarVelocity`. Native spectra: cosmograd `EisensteinHu` and `CosmoPower`; fixed tables: `ct.Tabulated`. Integrators: `Limber` (on the χ grid; extended-Limber stencil for `RSD`/`Velocity`), `FFTLog`.

## Validation

`notebooks/pyccl_comparison.py` compares C_ℓ against CCL (Limber and exact non-Limber) for density, RSD, magnification, shear, PNG and CMB lensing. `scripts/compare_v0_v1_fisher.py` compares Fisher forecasts with v0.

## LSST 3×2pt + BBH forecasts

`notebooks/fisher_3x2pt_bbh_fnl.py` is a v1 percent-format notebook and script
using the survey tables of [2312.16289](https://arxiv.org/pdf/2312.16289).

```shell
uv run --group notebooks python notebooks/fisher_3x2pt_bbh_fnl.py --config config/lsst_bbh/fixed.toml
uv run --group notebooks pytest tests/test_lsst_bbh_notebook.py -q
```

The `fixed`, `marginalized`, and `prior` TOMLs in `config/lsst_bbh/` all use
BBH setup 3 and vary how the PNG responses `bphi` enter the constraints. The
`fixed` run uses fiducial `fNL = 0`. The flat-marginalized and Gaussian-prior
runs use `fNL = 10` because the `bphi` rows of the Fisher matrix vanish at
`fNL = 0`. Flat marginalization is exactly degenerate with fNL, so that run
reports failed inversions and has no covariance-based plots.

Choose `bbh_setup = 1`, `2`, or `3` for 3, 12, or 19 cumulative BBH bins.
Setup 3 is the default. The `setup-1` and `setup-2` runs use the same settings
as `fixed` apart from the BBH setup. The `rate-1e5` run uses setup 3 with
`bbh_rate_per_year = 1e5`, rescaling the Table 3 densities from the paper's
`1e6` detections per year (`None` keeps the paper rate). The workflow passes `outputs/lsst_bbh/<run>`
via `--output-dir`. For standalone runs, the output directory can also be set
in the TOML. Use `ell_min_lsst` to override the LSST lower cut.
Set `make_plots = false` or `fisher = false` for spectra-only runs.
`validation_ell_max` is an optional smoke-test cap, absent in production.
Run the notebook and both `gg`-only versus joint corner overlays through
Snakemake (the aggregate target also runs the forecast when needed):

```shell
uv run snakemake lsst_bbh --cores 2
uv run snakemake run_lsst_bbh --cores 2       # forecast only
uv run snakemake lsst_bbh_corners --cores 2   # both overlays
# Select the two BBH setup variants:
uv run snakemake lsst_bbh --cores 2 --config lsst_bbh_runs=setup-1,setup-2
# Submit the forecast to SLURM; corner plots run locally:
uv run snakemake lsst_bbh --profile profiles/slurm --cores 8
```

The PDFs are `corner_gg_vs_joint_bias_marginalized.pdf` and
`corner_gg_vs_joint_bias_fixed.pdf` in the configured output directory. They
show all six cosmological parameters, including `fNL`, with responses fixed.
The `gg` selection uses galaxy-count clustering alone, excluding source shear;
`joint` includes LSST counts, shear, BBH and their cross-correlations. The
separate `LSST` matrices still include the full LSST 3×2pt selection. The
Snakemake configuration must leave `fisher = true` to export plot inputs.

Each output directory contains spectra/windows/SNR in HDF5, labeled Fisher and
covariance matrices in NetCDF, uncertainty CSVs, and metadata with inversion
diagnostics, bin tables and git provenance. Use a separate directory per run.

This forecast uses linear ΛCDM power calibrated to the paper's sigma8;
Halofit, wCDM and CMB lensing are excluded. Window binning approximations and
optional physics extensions are documented in the notebook and metadata.
The legacy source and `config/fisher_3x2pt_bbh_fnl.toml` remain unchanged.
Legacy finite-difference steps are replaced by one autodiff Jacobian per setup.
PNG responses are independent parameters; constraints fix them and compare
fixed versus marginalized linear biases. Full response Fisher matrices are
also saved, without attempting their degenerate inversion.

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

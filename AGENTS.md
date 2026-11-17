# corrtracers

This file provides comprehensive guidance for AI coding agents working with the corrtracers repository. This is a cosmological analysis package that computes theoretical cross-correlations between different observables including CMB lensing, galaxy clustering, peculiar velocity fields, and binary black hole clustering.

## Project Overview

**corrtracers** (v1) is a JAX package for differentiable angular cross-spectra of CMB lensing, galaxy clustering, weak lensing, peculiar velocity and binary black hole clustering, following [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381). C_ℓ come from `Model.cl(params)`, a pure function; Fisher matrices from `jax.jacfwd` (`ct.fisher`). Integrators: Limber and FFTLog. Power spectra: Eisenstein–Hu, tabulated, CosmoPower-JAX.

See [README](README.md), [CHANGELOG](CHANGELOG.md) and [docs/jax-api.md](docs/jax-api.md). The v0 code (numba, CAMB/CLASS) is the `v0-final` tag.

### Conventions

- `jax_enable_x64` is checked by `Model`, never set by the package.
- Anything that decides shapes (term switches, ℓ, grids, `zmin`/`zmax`, FFTLog plans) is static and fixed at construction; only θ is traced. `Model` is closed over, not a pytree.
- Value objects (tracers, bias, noise, beam, `Cl`) are frozen dataclasses registered with `jax.tree_util.register_dataclass`. Tracers are built by factory functions (`ct.galaxy_clustering`, ...), which validate and normalise on the host; the dataclasses hold no setup logic.
- Units: χ in Mpc, k and H in 1/Mpc (c = 1 internally).
- Transfers are rank-1, `T(k, z) = k_part(k) · z_part(z)`; the z-part (growth) goes into the window before the FFTLog.
- Terms are named by string (`"density"`, `"rsd"`, ...) and enabled by switches on the tracer. A tracer exposes pure `windows()`, `transfers()` and `ell_factors()` returning dicts keyed by term name; the physics is in `corrtracers.physics`, and `corrtracers.terms.TERMS` holds each term's Bessel derivative order, FFTLog `chi_power` and k-part.
- Docstrings are NumPy-style (`Parameters`, `Returns`, …). Write mathematics with RST `:math:` / `.. math::` (not unicode symbols); use raw docstrings (`r"""..."""`) when LaTeX backslashes appear.

### Package Management

The project uses **uv**. Run Python and tooling through uv so the `.venv` and lockfile stay in sync.

```bash
uv sync                       # runtime + dev group
uv sync --extra emulator      # CosmoPower-JAX
uv sync --group notebooks     # pyccl, camb, jupytext, ...

# Lint, format, and type-check
uv run ruff format
uv run ruff check --fix
uv run ty check
```

### Testing

The pytest suite is being rebuilt for v1 (`uv run pytest`).

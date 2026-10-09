# Changelog

## 1.0.0.dev0 — JAX rewrite

Breaking: a ground-up rewrite; nothing from v0 is API-compatible. The last v0 code is tagged `v0-final`.

### Added
- `DistanceCounts`: number counts binned in luminosity distance (GW sources). The distribution is fixed in `d_L` and mapped to χ with the traced cosmology, `dN/dχ = n(d_L(χ)) [(1+z) + χ H]`, so the redshift footprint (and the cross-correlation with redshift-binned tracers) responds to H0 and Ω_m (Pedrotti et al. 2025, Eq. 8). Terms keep their redshift-space forms; LSD and distance-space lensing are not implemented. New `Tracer.chi_max(state)` hook sets the model's χ range; `euclid_bbh.py` uses `DistanceCounts` for the BBH bins.
- Snakemake rule `corner_cosmo`: corner plot of the cosmological parameters of each sweep config over the baseline's, with `fimx plot` (fimx >= 0.4, extra `cli`). `euclid_bbh.py` saves Fisher matrices with `fimx.io.save_dataset` (with covariance) and records the `fimx.inv` diagnostics in `metadata.json`.
- `Model.cl(params)`: a pure, jit/grad/vmap-safe function returning `Cl`.
- Flat-ΛCDM background and growth in JAX; `EisensteinHu`, `Tabulated` and `CosmoPowerJAX` (extra `emulator`) power spectra.
- Terms `Density`, `RSD`, `PNG`, `Magnification`, `Lensing`, `Velocity`; tracers `NumberCounts`, `WeakLensing`, `CMBLensing`, `PeculiarVelocity`; `noise` and `beam` modules.
- `Limber` and `FFTLog` (via `fftloggin>=0.6`, whose `Padding` extends the log-χ grid) integrators.
- `Limber` handles `RSD` and `Velocity` with the extended-Limber stencil (Tanidis & Camera 2019): `j'_ℓ` and `j''_ℓ` are expanded into `j_{ℓ±1}` / `j_{ℓ−2,ℓ,ℓ+2}`, each Limber-projected at its own `ν = ℓ' + 1/2` (`ct.integrate.limber.bessel_stencil`). FFTLog stays the reference; the stencil degrades at low ℓ, especially for velocities.
- `Limber` integrates on a log-spaced χ grid (`k = (ℓ + ½)/χ`), so windows are read at their own nodes instead of being aliased by a fixed k grid (ℓ-to-ℓ noise for windows narrower than `d ln k`); `k_min`/`k_max` and `Grids.k` are removed, and `n_k` sizes the ℓ-independent amplitude table. The stencil's shifted windows come from a C¹ cubic Hermite interpolant in ln χ.
- `pyccl` moves out of the `dev` group (it stays in `notebooks`); `tests/conftest.py` provides a `requires_pyccl` skip marker.
- `Model.cl_slots(params)`: slot-level (per-term) spectra `(n_ell, n_slots, n_slots)` labelled by `slot_labels`, for C_ℓ decompositions; summed per observable they give `Model.cl(params).signal`. Noise excluded.
- `ct.fisher`: Fisher matrices from `jax.jacfwd`, with `GaussianCovariance`; the result is a `jax.Array` (see Changed for fimx labelling).
- `ct.jacobian` and `ct.fisher_from_jacobian`: compute the C_ℓ Jacobian once and assemble Fisher matrices for several observable subsets selected by glob (`observables="g*"`); `ct.fisher` is built on them.
- `ct.gaussian_loglike`: Gaussian log-likelihood of the unique-pair spectra with a fixed Knox covariance (`ct.knox_covariance`, per-pair sky fractions with footprint overlap `f_abcd / (f_ab f_cd)`), honouring `GaussianCovariance.ell_ranges` and `observables` globs. Pure and reverse-mode friendly, for gradient-based samplers; `notebooks/nuts_example.py` runs blackjax NUTS on it.

### Changed (convention differences from v0)
- **`FisherResult` is removed.** `ct.fisher` and `ct.fisher_from_jacobian` return a plain `jax.Array` (rows in `path_names(theta)` / `jac[-1]` order), so they stay traceable. Labelled post-processing moves to [fimx](https://github.com/binado/fimx) (optional extra `fimx`, Python >= 3.12): `ct.to_fimx(F, names)` builds the `xarray.DataArray`, then `fimx.fix`, `fimx.marginalize`, `fimx.combine` + `fimx.gaussian_prior`, `fimx.inv`, `fimx.errors`; `ct.matching(names, *globs)` resolves `fnmatch` globs. Fisher files are NetCDF (`fimx.io.save_dataset`, with `fiducials`) rather than `.npz`, and `fimx plot` overlays runs. `euclid_bbh.py` writes `<matrix>.nc` per forecast instead of Fisher groups in `results.h5`.
- **PNG** uses the standard scale-dependent bias `Δb = 2δ_c(b−p) f_NL · 3Ω_m H0² / (2k² T(k) D_md(z))` instead of v0's Weyl-potential proxy.
- **Magnification** follows CCL/CAMB: `−(5s−2) ℓ(ℓ+1) ∫ (g/χ) Ψ_W`.
- **RSD** carries `f(z)` through the velocity transfer; the Kaiser term is `−f D T_δ j''`.
- Velocity transfer is `a H f D T_δ / k` from continuity (differs from CAMB's Newtonian-gauge velocity on horizon scales).
- θ-dependent noise is differentiated by default (`differentiate_noise=True`).
- Cosmology basis is emulator-native: `omega_b, omega_cdm, h, n_s, ln10As, fNL`.
- Spectra are computed by mapping over ℓ and reducing each multipole to its `(n_obs, n_obs)` spectra inside the `lax.map` (terms summed per tracer before the k integral), so sources are never held for all ℓ; memory under `jacfwd` no longer grows as `n_ell · n_slots · n_k`. `ell_batch_size` applies to both `FFTLog` and `Limber`.
- The ℓ map body (`ct.integrate.base.map_ells`) is wrapped in `jax.checkpoint`, so reverse mode (`jax.grad`) stores only each batch's inputs and keeps the `ell_batch_size` memory bound; plain evaluation and `jacfwd` are unchanged.
- Integrators implement `spectra(terms, windows, ells, chi_range, state) -> (n_ell, n_obs, n_obs)` (protocol `ct.integrate.Integrator`): windows in, spectra out. Each integrator owns its χ grid, its ℓ map and its reduction (shared helpers `flatten_terms`, `ell_prefactors`, `pair_spectra`, `trapezoid_weights`, `map_ells` in `ct.integrate.base`); `source_fn`, `SourceFn`, `prepare` and `is_limber` are removed. `FFTLog.sources(...)` keeps the per-term, per-ℓ sources available for diagnostics. `n_chi` and `ell_batch_size` move from `Model` to the integrators (`Limber(n_chi=..., ell_batch_size=...)`, `FFTLog(..., ell_batch_size=...)`), so Limber and FFTLog can use different resolutions; `Model` keeps `n_lna` and exposes `chi_range`, and `Grids` holds only the background `lna` grid.
- `Model.mixing` is replaced by `slot_obs` and `slot_labels`, derived by flattening the tracer pytree; `ct.params.format_path` formats key paths.
- `Model` takes any pytree whose leaves are `Tracer`s instead of `dict[str, list[Tracer]]`. Observable labels are the leaf paths (`g[0]`, `lsst.g[1]`, `cmb`) and the flatten order is the observable order (sorted dict keys, so a tree rebuilt by `jax.tree.map` gives the same layout). A bare `Tracer` or a non-`Tracer` leaf raises.
- Parameters are `{"cosmo": {...}, "tracers": <tree like tracers>}` (`params["tracers"]["g"][0]["b"]` instead of `params["g"][0]["b"]`); `"cosmo"` is no longer a reserved tracer name, and Fisher names of a full `params` gain a `tracers.` prefix.
- Tracer `terms` is a `{name: Term}` mapping (`{"density": ct.Density(), "rsd": ct.RSD()}`) instead of a tuple, stored with its names sorted; slot labels name the term (`g[3].terms.rsd` instead of `g[3].terms[1]`). A sequence raises `TypeError`. Defaults: `CMBLensing` `{"lensing": ...}`, `WeakLensing` `{"shear": ...}`, `PeculiarVelocity` `{"velocity": ...}`.
- `GaussianCovariance.f_sky` and `ell_ranges` keys are label path prefixes (`"lsst"`, `"lsst.g"`, `"g[3]"`); the longest matching key wins, and a key naming a missing leaf under a present prefix raises `ValueError` (`GaussianCovariance.resolve_ell_ranges`).
- NumPy array annotations use `numpy.typing.NDArray` (`npt.NDArray`) instead of `np.ndarray`, following the `utils.windows` convention; JAX-side inputs keep `jax.typing.ArrayLike`.

### Fixed
- `NumberCounts` and `DistanceCounts` read their tabulated `n(z)` / `n(d_L)` with a C¹ cubic Hermite interpolant (`ct.utils.interpolate.cubic_interp`, three-point slopes) instead of `jnp.interp`. The selection is evaluated at the traced `z(χ; θ)`, so `∂_θ dN/dχ = n' ∂_θ z`; with linear interpolation `n'` is piecewise constant, and on a χ grid as coarse as the table it aliased, making `∂C_ℓ/∂h` depend erratically on `n_chi` (10–30% for Euclid-like photo-z bins) while `C_ℓ` moved by 1e-4. The galaxy-only (AA) Fisher of `euclid_bbh.py` swung between σ(h)/h = 1.3% and 3.8% over `n_chi = 1024…8192`; it now gives 4.0–4.1% (FFTLog: 4.1–4.3%).

### Removed
- numba kernels, CAMB/CLASS backends, `Kernel`/`Observable`/`Parameter`, survey loaders, `camb`/`numba`/`pydantic-settings`/`tomli`/`h5py` runtime dependencies, and the v0 test suite (to be rebuilt).

# Changelog

## 0.1.0 — JAX rewrite

Breaking: a ground-up rewrite; nothing from v0 is API-compatible. The last v0 code is tagged `v0-final`.

### Lower Fisher memory
- `fisher_from_jacobian` contracts multipoles in batches (new `ell_batch_size=32`, as in `fisher_from_spectra`) instead of all at once, and `fisher_from_spectra` no longer copies the derivatives of each selection group.

### Package rename
- Renamed the package and repository from `corrtracers` to `ellx` (imported as `import ellx`).

### Breaking luminosity-distance-space terms
- `rsd` and `magnification` of `DistanceCounts` / `ct.gw_cbc_clustering` now evaluate the luminosity-distance-space distortions and lensing (Pedrotti et al. 2025, Appendix A; β from Fonseca et al. 2023 with its erratum), so their spectra change. `s` is the GW magnification bias `-(1/5) ∂ln n/∂ln σ_th` (signal-to-noise threshold).
- New `evolution_bias=0.0` argument and, when `magnification` is enabled, a runtime parameter `be`. Hand-built parameter dicts must include it, and it enters Fisher matrices unless fixed.

### Breaking transfer functions and k range
- Require `cosmograd>=0.3.1,<0.4`. `corrtracers.transfers.compute_transfer_functions(cosmology, k)` returns `{term: T(k)}` for every term in `TERMS`; `LinearFields`, `linear_fields`, `Tracer.transfers` and `TermRow.k_part` are removed, and `TransferFn` is now `k -> {term: T(k)}`.
- `k_range` is removed from `Model`, `Integrator.spectra`, `FFTLog.sources` and `density_transfer`. Extrapolation beyond an emulator's range is the backend's job: build `CosmoPower` / `BaccoEmu` with `extrapolate=True`. `Model` does not check this, so the caller takes the risk.

### Breaking tracer labels and strict glob rules
- Every tracer carries a unique `label` (`[A-Za-z0-9_]+`, so no dots) and `label` is the first positional argument of `galaxy_clustering`, `gw_cbc_clustering`, `weak_lensing`, `cmb_lensing` and `peculiar_velocity`. `ct.check_label` validates one.
- `Model` takes a flat `Sequence[Tracer]` instead of a pytree: observables are labelled by `tracer.label` and ordered as in the sequence, and empty, non-`Tracer` or duplicate labels raise. `params["tracers"]` is `{label: params}`, and a missing or extra label raises `KeyError`. Names such as `tracers.lsst_0.b` no longer depend on how the tracers are grouped. Slot labels are `lsst_0.rsd`.
- `GaussianCovariance` (`f_sky`, `ell_ranges`, `pair_ell_ranges`, `pair_f_sky`) and `observables=` resolve by `fnmatch` globs on the labels under one strict rule: each label (or unordered pair) may match at most one rule, and each rule must match at least one label (or pair); unmatched observables keep the existing fallbacks (all multipoles, field-level values), and `f_sky` must still cover every observable. Prefix matching and specificity precedence are removed. An exact label overlapping a glob, two overlapping globs, reversed duplicate pair keys and unmatched rules (including a dead glob among live ones in `observables`) raise `ValueError`.

### Breaking cosmology migration
- Require Python >=3.12 and `cosmograd>=0.2,<0.3`. `Model` now takes a factory
  `Mapping[str, ArrayLike] -> cosmograd.Perturbations`, an explicit `fiducial`,
  and keyword-only `k_range` in 1/Mpc. The factory receives `params["cosmo"]`
  unchanged, once per spectrum evaluation; defaults copy the supplied fiducial.
- Remove the cosmology state/configuration classes, background and growth
  wrappers, package Planck constant, `pk` namespace, `Grids`, `Model.grids` and
  `n_lna`, without compatibility aliases. Native cosmograd owns growth and
  its normalization; no radiation-free workaround or package neutrino handling.
- `Transfer` and plain rank-1 factors live in `transfers.py`. PNG uses unit
  primordial-curvature factors and window `(3/5) fNL bphi selection` with
  top-level shared `params["fNL"]`, preserved by term-slot splitting.
- `ct.Tabulated` wraps native perturbations and fixed k/P(k,0) arrays, delegates
  background/primordial/growth, and uses `P(k,z)=P_table(k,0) D(z)^2`.
- CMB lensing has static `z_source=1090.0`; distance support follows tracers
  without a universal last-scattering cap. FFTLog padding is zero outside
  each tracer's support, with backend evaluation restricted to that support.
- Active forecasts retain their coordinate bases and saved Fisher labels via
  explicit factories/reparameterizations. High-redshift examples use native
  EH98: CosmoPower growth is valid only through z=5, and CosmoPower with CMB
  lensing is unsupported. Historical notebooks are unchanged.

### Breaking functional tracer API
- `Term` classes (`Density`, `RSD`, `PNG`, `Magnification`, `Lensing`, `Velocity`), the `Transfer` enum and `k_factor` / `z_factor` / `transfer_factors` are removed. Tracers carry term switches (`rsd=True`, `magnification=s`, `png=bphi`) and expose pure `windows()`, `transfers()` and `ell_factors()` returning dicts keyed by term name. The physics lives in `corrtracers.physics`; `corrtracers.terms.TERMS` holds each term's Bessel derivative order, FFTLog `chi_power` and k-part; `LinearFields` shares one matter-transfer evaluation per k grid.
- Tracers are built by factories: `ct.galaxy_clustering`, `ct.gw_cbc_clustering`, `ct.weak_lensing`, `ct.cmb_lensing`, `ct.peculiar_velocity`. They normalise n(z) on the host; the tracer dataclasses no longer have `__post_init__`.
- Growth moves into the windows and windows are always physical (FFTLog factors out `chi**chi_power` itself), so the `limber` flag, `k_prefactor` and the static `ell_prefactor` are gone. ℓ factors are traced: the magnification slope `s` is a runtime parameter.
- Tracer parameters are flat (`{"b": ..., "s": ..., "bphi": ...}`; `terms.png.bphi` becomes `bphi`) and slot labels lose the `terms` segment (`g.0.rsd`). Magnification adds a runtime parameter `s`, which enters Fisher matrices unless fixed.
- `FFTLog` and `Limber` are keyword-only with a required `zmax` and `zmin=1e-3`. `Model.chi_range` is the comoving distance of `[zmin, zmax]` at the fiducial, and `Model` raises if a window has not vanished at `zmax`. `Tracer.chi_max`, `z_max`, `DistanceCounts.dl_max` and the 25% distance-counts margin are removed. The integrator protocol is `spectra(terms, windows, transfers, pref, ells, chi_range, state, k_range)`.
- Spectra and Jacobians agree with the previous implementation to about 1e-14.

### Added
- `DistanceCounts` (built by `ct.gw_cbc_clustering`): number counts binned in luminosity distance (GW sources), with optional sky-localisation damping `area_deg2` in `ell_factors()`. The distribution is fixed in `d_L` and mapped to χ with the traced cosmology, `dN/dχ = n(d_L(χ)) [(1+z) + χ H]`, so the redshift footprint (and the cross-correlation with redshift-binned tracers) responds to H0 and Ω_m (Pedrotti et al. 2025, Eq. 8).
- `Model.cl(params)`: a pure, jit/grad/vmap-safe function returning `Cl`.
- Flat-ΛCDM background and growth in JAX; `EisensteinHu`, `Tabulated` and `CosmoPowerJAX` (extra `emulator`) power spectra.
- Terms `density`, `rsd`, `png`, `magnification`, `lensing`, `shear`, `velocity`; tracers `NumberCounts`, `WeakLensing`, `CMBLensing`, `PeculiarVelocity`; `noise` module.
- `Limber` and `FFTLog` (via `fftloggin>=0.6`, whose `Padding` extends the log-χ grid) integrators.
- `Limber` handles `RSD` and `Velocity` with the extended-Limber stencil (Tanidis & Camera 2019): `j'_ℓ` and `j''_ℓ` are expanded into `j_{ℓ±1}` / `j_{ℓ−2,ℓ,ℓ+2}`, each Limber-projected at its own `ν = ℓ' + 1/2` (`ct.integrate.limber.bessel_stencil`). FFTLog stays the reference; the stencil degrades at low ℓ, especially for velocities.
- `Limber` integrates on a log-spaced χ grid (`k = (ℓ + ½)/χ`), so windows are read at their own nodes instead of being aliased by a fixed k grid (ℓ-to-ℓ noise for windows narrower than `d ln k`); `k_min`/`k_max` and `Grids.k` are removed, and `n_k` sizes the ℓ-independent amplitude table. The stencil's shifted windows come from a C¹ cubic Hermite interpolant in ln χ, read as a constant shift of `ln(ν_m/ν)/d ln χ` nodes (`ct.utils.interpolate.hermite_cubic_shift`); the m = 0 order reads the nodes directly.
- `pyccl` moves out of the `dev` group (it stays in `notebooks`); `tests/conftest.py` provides a `requires_pyccl` skip marker.
- `Model.cl_slots(params)`: slot-level (per-term) spectra `(n_ell, n_slots, n_slots)` labelled by `slot_labels`, for C_ℓ decompositions; summed per observable they give `Model.cl(params).signal`. Noise excluded.
- `ct.fisher`: Fisher matrices from `jax.jacfwd`, with `GaussianCovariance`; the result is a `jax.Array` (see Changed for fimx labelling).
- `ct.jacobian` and `ct.fisher_from_jacobian`: compute the C_ℓ Jacobian once and assemble Fisher matrices for several observable subsets selected by glob (`observables="g*"`); `ct.fisher` is built on them.
- `ct.gaussian_loglike`: Gaussian log-likelihood of the unique-pair spectra with a fixed Knox covariance (`ct.knox_covariance`, per-pair sky fractions with footprint overlap `f_abcd / (f_ab f_cd)`), honouring `GaussianCovariance.ell_ranges` and `observables` globs. Pure and reverse-mode friendly, for gradient-based samplers; `notebooks/nuts_example.py` runs blackjax NUTS on it.

### Changed (convention differences from v0)
- Background distances, linear growth, EH98 and CosmoPower spectra now use `cosmograd>=0.2,<0.3`; Python >= 3.12 is required. The parameter basis, fixed interpolation grids, radiation-free growth approximation and fixed-mass neutrino matter-density approximation are retained. `CosmoPowerJAX` accepts only the linear `mpk_lin` probe.
- The `png` term requires an explicit independent response, the runtime parameter `bphi`. `ct.bias.universal_bphi(b, p=1.0)` initializes fiducials. Active PNG notebooks include response arrays in the full Fisher matrices and fix them before default inversion.
- **`FisherResult` is removed.** `ct.fisher` and `ct.fisher_from_jacobian` return a plain `jax.Array` (rows in `path_names(theta)` / `jac[-1]` order), so they stay traceable. Labelled post-processing moves to [fimx](https://github.com/binado/fimx) (optional extra `fimx`, Python >= 3.12): `ct.to_fimx(F, names)` builds the `xarray.DataArray`, then `fimx.fix`, `fimx.marginalize`, `fimx.combine` + `fimx.gaussian_prior`, `fimx.inv`, `fimx.errors`; `ct.matching(names, *globs)` resolves `fnmatch` globs. Fisher files are HDF5 with the `.h5` extension (`fimx.io.save_dataset`, with `fiducials`) rather than `.npz`, and `fimx plot corner` overlays runs.
- **PNG** uses the standard scale-dependent bias `Δb = b_φ f_NL · 3Ω_m H0² / (2k² T(k) D_md(z))` instead of v0's Weyl-potential proxy.
- **Magnification** follows CCL/CAMB: `−(5s−2) ℓ(ℓ+1) ∫ (g/χ) Ψ_W`.
- **RSD** carries `f(z)` through the velocity transfer; the Kaiser term is `−f D T_δ j''`.
- Velocity transfer is `a H f D T_δ / k` from continuity (differs from CAMB's Newtonian-gauge velocity on horizon scales).
- θ-dependent noise is differentiated by default (`differentiate_noise=True`).
- Cosmology basis is emulator-native: `omega_b, omega_cdm, h, n_s, ln10As, fNL`.
- Spectra are computed by mapping over ℓ and reducing each multipole to its `(n_obs, n_obs)` spectra inside the `lax.map` (terms summed per tracer before the k integral), so sources are never held for all ℓ; memory under `jacfwd` no longer grows as `n_ell · n_slots · n_k`. `ell_batch_size` applies to both `FFTLog` and `Limber`.
- The ℓ map body (`ct.integrate.base.map_ells`) is wrapped in `jax.checkpoint`, so reverse mode (`jax.grad`) stores only each batch's inputs and keeps the `ell_batch_size` memory bound; plain evaluation and `jacfwd` are unchanged.
- Integrators implement `spectra(terms, windows, transfers, pref, ells, chi_range, state, k_range) -> (n_ell, n_obs, n_obs)` (protocol `ct.integrate.Integrator`): windows in, spectra out. Each integrator owns its χ grid, its ℓ map and its reduction (shared helpers `flatten_terms`, `pair_spectra`, `trapezoid_weights`, `map_ells` in `ct.integrate.base`); `source_fn`, `SourceFn`, `prepare` and `is_limber` are removed. `FFTLog.sources(...)` keeps the per-term, per-ℓ sources available for diagnostics. `n_chi` and `ell_batch_size` move from `Model` to the integrators (`Limber(n_chi=..., ell_batch_size=...)`, `FFTLog(..., ell_batch_size=...)`), so Limber and FFTLog can use different resolutions; `Model` keeps `n_lna` and exposes `chi_range`, and `Grids` holds only the background `lna` grid.
- `Model.mixing` is replaced by `slot_obs` and `slot_labels`, derived by flattening the tracer pytree; `ct.params.format_path` formats key paths.
- `Model` takes any pytree whose leaves are `Tracer`s instead of `dict[str, list[Tracer]]`. Observable labels are the leaf paths (`g[0]`, `lsst.g[1]`, `cmb`) and the flatten order is the observable order (sorted dict keys, so a tree rebuilt by `jax.tree.map` gives the same layout). A bare `Tracer` or a non-`Tracer` leaf raises.
- Parameters are `{"cosmo": {...}, "tracers": <tree like tracers>}` (`params["tracers"]["g"][0]["b"]` instead of `params["g"][0]["b"]`); `"cosmo"` is no longer a reserved tracer name, and Fisher names of a full `params` gain a `tracers.` prefix.
- `GaussianCovariance.f_sky` and `ell_ranges` keys are label path prefixes (`"lsst"`, `"lsst.g"`, `"g[3]"`); the longest matching key wins, and a key naming a missing leaf under a present prefix raises `ValueError` (`GaussianCovariance.resolve_ell_ranges`).
- NumPy array annotations use `numpy.typing.NDArray` (`npt.NDArray`) instead of `np.ndarray`, following the `utils.windows` convention; JAX-side inputs keep `jax.typing.ArrayLike`.
- `Limber` no longer gathers the windows per node. The m = 0 order reads `win[:, ::-1]`, and the m ≠ 0 stencil orders combine two shifted contiguous slices of the zero-padded windows and slopes with scalar Hermite weights, because on the log-spaced grid every node moves by the same fraction of a node. Under `jax.jacfwd` the per-element gathers acted on tangent-carrying windows and took about 90% of the time, so the Euclid × BBH Limber Jacobian takes 20 s instead of 168 s (`n_chi = 2048`) and 79 s instead of 315 s (`n_chi = 4096`); at lmax = 105 it is 1.75 s, below FFTLog's 2.0 s. C_ℓ and ∂C_ℓ/∂θ agree with the previous path to ≲3e-11 of √(C_aa C_bb); the old path occasionally zeroed a window's edge node through rounding of its fractional index, which the m = 0 read keeps.

### Fixed
- `NumberCounts` and `DistanceCounts` read their tabulated `n(z)` / `n(d_L)` with a C¹ cubic Hermite interpolant (`ct.utils.interpolate.cubic_interp`, three-point slopes) instead of `jnp.interp`. The selection is evaluated at the traced `z(χ; θ)`, so `∂_θ dN/dχ = n' ∂_θ z`; with linear interpolation `n'` is piecewise constant, and on a χ grid as coarse as the table it aliased, making `∂C_ℓ/∂h` depend erratically on `n_chi` (10–30% for Euclid-like photo-z bins) while `C_ℓ` moved by 1e-4. The galaxy-only (AA) Fisher of the Euclid × BBH forecast swung between σ(h)/h = 1.3% and 3.8% over `n_chi = 1024…8192`; it now gives 4.0–4.1% (FFTLog: 4.1–4.3%).

### Removed
- numba kernels, CAMB/CLASS backends, `Kernel`/`Observable`/`Parameter`, survey loaders, `camb`/`numba`/`pydantic-settings`/`tomli`/`h5py` runtime dependencies, and the v0 test suite (to be rebuilt).

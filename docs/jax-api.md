# corrtracers v1: JAX redesign

Status: **draft / exploration** · Target: new major version

## 1. Motivation

corrtracers v0 computes angular cross-spectra with CAMB/CLASS backends, numba
kernels, and finite-difference Fisher derivatives (`derivatives.py`). v1 rewrites
the package in JAX so that:

- C_ℓ are **differentiable** with respect to cosmological and nuisance parameters;
- the Fisher matrix is `jax.jacfwd` of a pure function, with no step-size tuning;
- every component composes with `jit`, `grad` and `vmap`;
- the same function can later feed samplers (numpyro, blackjax) unchanged.

It builds on the JAX rewrite of [fftloggin](../../fftloggin), and follows its
conventions: frozen dataclasses registered with `jax.tree_util.register_dataclass`,
static metadata in `meta_fields`, and free functions over plan-like objects.

### Non-goals (v1)

- Relativistic / gauge corrections to the peculiar-velocity and fNL kernels on
  horizon scales (tracked separately; DISCO-EB is a candidate for later).
- Non-flat cosmologies (the FFTLog integrator relies on spherical Bessel
  functions) and massive neutrinos as free parameters (see §2).
- A data/survey-loading module. Loading, binning and photo-z modelling live in
  caller scripts and notebooks; the package accepts `(z, nz)` arrays.
- Backwards compatibility with the v0 API. The numba code, the CAMB/CLASS
  backends, and the stateful `Kernel`/`Observable`/`Parameter` classes are retired.

## 2. Decisions

| Topic | Decision |
|---|---|
| Cosmological model | **Flat ΛCDM** with a fixed neutrino mass (not a free parameter). Non-flat breaks FFTLog; varying m_ν breaks separability |
| Transfer functions | **Rank-1**: T(k, z) = T(k) · D(z), with D(z) the massless-ν growth factor. The fixed-m_ν suppression of P(k) is carried by the emulator's z = 0 spectrum |
| Velocity transfer | Factorised from continuity, T_v = a H f T_δ / k. Differs from CAMB's Newtonian-gauge velocity on horizon scales; quantified in a follow-up CAMB comparison |
| Fisher derivatives | `jax.jacfwd` (few inputs, large output). `hessian` only as a cross-check |
| Linear P(k) | CosmoPower-JAX by default; Eisenstein–Hu to bootstrap; tabulated CAMB/CCL as reference |
| Non-Limber | JAX fftloggin on a **fixed** log-χ grid set by a fiducial cosmology. `Hybrid` (Limber above an ℓ switch) is deferred until profiling asks for it |
| Memory control | Each integrator maps over ℓ with `jax.lax.map(..., batch_size=ell_batch_size)` and reduces each ℓ to `(n_obs, n_obs)` inside the map; sources never exist for all ℓ at once |
| ℓ range | 1–500 |
| Tracer granularity | **one tracer instance per tomographic bin**; tracers given as any pytree whose leaves are `Tracer`s (e.g. `{"lsst": [g0, g1], "cmb": kappa}`) |
| Compute granularity | same as user granularity: a plain Python loop over tracers inside `jit` (unrolled at trace time). No grouping or stacking |
| Parameters | pytree mirroring the tracer tree, plus a `"cosmo"` entry |
| Parameter names | derived mechanically from the flattened tree path of `θ`: dict keys joined with `.`, sequence/array indices as `[i]` (`cosmo.fNL`, `tracers.g[3].b`, `b_g[3]`) |
| Shared / derived parameters | user-supplied `reparam(θ) -> params`, composed before `model.cl` |
| `Model` as pytree | **No.** `Model` is closed over (`jax.jit(model.cl)`); n(z) nuisances go through the `selection` hook |
| Beam | multiplies the **signal only**; noise is added unconvolved (as in v0) |
| Fisher sky fraction | per observable pair, **min** of the two tracers' f_sky (as in v0) |
| Fisher ℓ ranges | identity padding of C and zero padding of ∂C outside each observable's range, then a plain `jnp.linalg.inv` per ℓ |
| Compilation | `ct.jacobian` is one `jax.jit` and the trace assembly another; compile is paid once per set of shapes and reused through the persistent compilation cache |
| numba, CAMB/CLASS, v0 classes | retired |
| Precision | `jax_enable_x64` is **checked** at `Model` construction (raises if disabled), never set on import |

## 3. Design principles

1. **One pure function.** Everything reduces to `model.cl(params) -> Cl`.
   `params` holds all differentiable inputs; `model` holds only structure and data.
2. **Static vs dynamic split.** Anything that decides array *shapes* or control
   flow is static: number of tracers, terms, Bessel derivative order, FFTLog shift,
   ℓ grid, χ/k grids. Everything else is a traced leaf.
3. **Fixed grids.** Quadrature grids (χ, k, background z) are computed once at
   `Model` construction from a fiducial cosmology and never move with θ. Only
   integrands depend on θ. This keeps FFTLog shapes static and gradients clean.
4. **Reparametrise by composition.** Parameter tying, b(z) laws, log-parameters
   and priors on derived quantities are plain Python functions composed in front of
   `model.cl`. The model has one canonical parameter layout.
5. **No hidden batching.** Users write per-bin tracers and the model loops over
   them in Python inside `jit`. Windows are `(n_slots, n_chi)` arrays, negligible
   next to the FFTLog, so the unrolled loop costs only compile time (linear in the
   number of slots). Stacking/`vmap` is an optimisation to add only if profiling
   asks for it.

## 4. Usage sketch

```python
import jax
import jax.numpy as jnp
import corrtracers as ct

# ---- data prep: caller's responsibility (numpy) -----------------------------
z_lsst, nz_lsst = ...  # nz_lsst: (n_bins, n_z), e.g. erf bin-probability selection
z_gw, nz_gw = ...
ell_n, nl_kk = ...  # CMB lensing noise table


def bins(z, nz_bins, **kw):
    return [ct.NumberCounts(z, nz_i, **kw) for nz_i in nz_bins]


tracers = {
    "g": bins(
        z_lsst,
        nz_lsst,
        terms={
            "density": ct.Density(),
            "rsd": ct.RSD(),
            "png": ct.PNG(bphi=float(ct.bias.universal_bphi(1.2))),
        },
        bias=ct.bias.Linear(1.2),
        noise=ct.noise.Shot(n_bar=...),
    ),
    "bbh": bins(
        z_gw,
        nz_gw,
        terms={
            "density": ct.Density(),
            "png": ct.PNG(bphi=float(ct.bias.universal_bphi(2.0))),
        },
        bias=ct.bias.Linear(2.0),
        beam=ct.beam.SkyLocalization(area_deg2=...),
    ),
    "kappa": [ct.CMBLensing(noise=ct.noise.Table(ell_n, nl_kk))],
    "v": [ct.PeculiarVelocity(z_pv, nz_pv, noise=ct.noise.VelocityShot(n_pv))],
}

model = ct.Model(
    tracers,
    ells=jnp.arange(1, 501),
    cosmology=ct.Cosmology(pk=ct.pk.CosmoPowerJAX()),  # or ct.pk.EisensteinHu()
    # or ct.Limber(); ell_batch_size = multipoles per lax.map step (bounds memory)
    integrator=ct.FFTLog(n_chi=2048, ell_batch_size=32),
    fiducial=ct.PLANCK18,  # fixes the background grid and chi range only
)

params = model.default_params()
# {'cosmo': {'omega_b': .., 'omega_cdm': .., 'h': .., 'n_s': .., 'ln10As': .., 'fNL': 0.0},
#  'tracers': {'g':     [{'b': 1.2, 'terms': {'png': {'bphi': ...}}}, ...],
#              'bbh':   [{'b': 2.0, 'terms': {'png': {'bphi': ...}}}, ...],
#              'kappa': [{}],
#              'v':     [{}]}}

cl = jax.jit(model.cl)(params)  # ct.Cl
cl.total.shape  # (n_ell, n_obs, n_obs)
cl["g[2]", "kappa[0]"]  # label lookup (host-side)
```

### Fisher with shared parameters

```python
def reparam(theta):
    p = model.default_params()
    p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
    for entry, b in zip(p["tracers"]["g"], theta["b_g"]):
        entry["b"] = b  # retain the independent PNG response defaults
    for entry in p["tracers"]["bbh"]:
        entry["b"] = theta["b_bbh"]  # shared density bias across bins
    return p


theta = {
    "cosmo": {"omega_cdm": 0.12, "h": 0.67, "fNL": 0.0},
    "b_g": jnp.full(5, 1.2),
    "b_bbh": 2.0,
}
cov = ct.GaussianCovariance(
    f_sky={"g": 0.4, "bbh": 1.0, "kappa": 0.4, "v": 0.4},
    ell_ranges={"kappa": (8, 500), "bbh": (2, 100), "bbh[0]": (2, 50)},
)

F = ct.fisher(lambda th: model.cl(reparam(th)), theta, cov)
names = ct.path_names(theta)
F = ct.to_fimx(F, names)  # optional: labelled fimx matrix
F = fimx.marginalize(F, ct.matching(names, "b_*"))
fimx.errors(F).sel(parameter="cosmo.fNL")
```

`ct.fisher` knows nothing about `Model`: it takes any `θ -> Cl` function. The
free parameters are exactly the leaves of `theta`; everything else is a constant
closed over by `reparam`. Parameter names are the flattened paths of `theta`
(`cosmo.fNL`, `b_g[3]`, `b_bbh`), so the same rule produces `tracers.g[3].b` when
`theta` is `model.default_params()` itself.

## 5. Components

### 5.1 Tracer

One tracer = one field on the sky = one row/column of the C_ℓ matrix.

```python
@register_dataclass
@dataclass(frozen=True)
class NumberCounts(Tracer):
    z: Array  # leaf
    nz: Array  # leaf, normalised to ∫ nz dz = 1 at construction
    terms: dict[
        str, Term
    ]  # {name: Term}, stored with names sorted; leaves inside terms
    bias: Bias
    noise: Noise | None = None
    beam: Beam | None = None

    def default_params(self) -> dict: ...  # e.g. {"b": 1.2}
    def windows(self, chi, state: CosmoState, p) -> Array: ...  # (n_terms, n_chi)
    def noise_spectrum(self, ells, state, p) -> Array: ...  # (n_ell,)
```

- `nz` is interpolated **at evaluation time** onto `z(χ; θ)`:
  `W(χ) = interp(z(χ), z, nz) · H(z(χ))`. Pre-interpolating onto χ at build time
  would freeze χ(z) at the fiducial cosmology.
- `DistanceCounts(dl, ndl, terms, bias, ...)` is the luminosity-distance
  counterpart for sources binned in `d_L` (gravitational waves): `ndl` is fixed
  in `d_L` and `W(χ) = interp((1+z)χ, dl, ndl) · [(1+z) + χ H(z)]`, so the
  redshift footprint moves with θ. Its `chi_max(state)` (the `Tracer` hook that
  sets the model's static χ range) inverts `d_L(z)` at the fiducial with a 25%
  margin. Terms keep their redshift-space forms (no LSD or distance-space
  lensing yet).
- Tracer kinds: `NumberCounts`, `DistanceCounts`, `WeakLensing`, `CMBLensing`,
  `PeculiarVelocity`.
- `terms` maps a name to each term (`{"density": ct.Density(), "rsd": ct.RSD()}`)
  and is stored with its names sorted, the order `jax.tree_util` visits dict keys.
  The names give the slot labels (`g[3].terms.rsd`) and must be unique within a
  tracer. Defaults: `CMBLensing` `{"lensing": ...}`, `WeakLensing` `{"shear": ...}`,
  `PeculiarVelocity` `{"velocity": ...}`.
- Optional future hook: `selection: Callable[(z, nz, p), nz]` for traced photo-z
  nuisances (Δz shift, σ_z in the erf bin-probability selection).

### 5.2 Term

A term is one physical contribution to a tracer's kernel (what `Kernel` is in v0).

```python
class Term:
    transfer: ClassVar[Transfer]  # DENSITY | WEYL | VELOCITY
    derivative_order: ClassVar[int] = 0  # j_ℓ^{(n)}
    fftlog_shift: ClassVar[int] = 0

    def window(self, chi, state, sel, bias, *, params, limber) -> Array: ...
    def ell_prefactor(self, ells) -> Array: ...
    def k_prefactor(self, k, state, p) -> Array: ...
```

Terms: `Density`, `RSD`, `PNG`, `Magnification`, `Lensing` (galaxy and CMB),
`Velocity`. Amplitudes (bias, b_φ, …) are part of `window`/`k_prefactor`; the v0
`amplitude()` / `amplitude_gradients()` split disappears because autodiff
replaces the analytic gradients.

### 5.3 Parameters

- `params = {"cosmo": {...}, "tracers": <tree mirroring tracers, a dict per tracer>}`.
  Tracer names are free, `"cosmo"` included, since they live under `"tracers"`.
  A `params["tracers"]` whose structure differs from `tracers` raises in `cl`.
- Built with `jax.tree.map(lambda t: t.default_params(), tracers, is_leaf=is_tracer)`.
- Names for Fisher output come from `jax.tree_util.tree_flatten_with_path`
  applied to `θ`, formatted by one small function: dict keys joined with `.`,
  sequence and array indices as `[i]`. Examples: `cosmo.fNL`, `tracers.g[3].b`
  (default layout), `b_g[3]` (reparametrised layout of §4). Dots and brackets are kept so
  that `fnmatch` globs (`b_*`, `*.b`, `cosmo.*`) select parameters for
  marginalisation.
- `default_params()` must round-trip through `ravel_pytree`; tracers without
  parameters contribute `{}` and therefore no leaves.
- `fNL` lives in `cosmo`, since it is shared by every PNG term.

#### Independent PNG responses

`PNG(bphi=...)` requires an explicit scalar response, constant within its
tracer/bin. `ct.bias.universal_bphi(b, p=1.0)` computes `2 * DELTA_C * (b - p)`
for fiducial initialization. The model never recomputes it from runtime `b`.
For a term named `"png"`, defaults include
`params["tracers"]["g"][0]["terms"]["png"]["bphi"]`; its parameter name is
`tracers.g[0].terms.png.bphi`. Other term names use their own namespaces.

Terms expose `default_params()` and receive their own parameter dictionary
through the keyword-only `params` argument to `window`; custom terms must
accept that argument. Parameter-free terms return `{}` and ignore it.
To enforce universality instead, explicitly compute `bphi` from the current
`b` in a user-supplied `reparam` function.

Fixing responses, freeing them and applying Gaussian priors use existing
Fisher post-processing. At fiducial `fNL = 0`, all response derivatives vanish:
free responses have zero Fisher rows, and finite response priors do not degrade
the local Fisher error on `fNL`. An unconstrained inversion is singular.

### 5.4 Cosmology and CosmoState

```python
cosmology = ct.Cosmology(pk=ct.pk.CosmoPowerJAX())  # static configuration
state = cosmology(params["cosmo"], grids)  # CosmoState pytree, once per call

state.chi(z)
state.z_of_chi(chi)
state.H(z)
state.D(z)
state.f(z)
state.chi_star
state.primordial(k)  # Δ²_ℛ(k)
state.transfer(Transfer.WEYL, k, z)
```

- **Model**: flat ΛCDM. Massive neutrinos enter only through the fixed-mass
  suppression already present in the emulated P(k); they are not free parameters.
- **Background**: cumulative Simpson in ln a on a fixed dense grid;
  `z_of_chi` is `jnp.interp` on the tabulated χ(z); `z_star` from a fitting
  formula (differentiable). The growth factor D(z) and rate f(z) use the
  closed-form ΛCDM integral, D ∝ H ∫ da / (aH)³, so no ODE solver is needed.
- **Power spectrum backends** implement `__call__(cosmo_params, k, z) -> P_lin`:
  `EisensteinHu`, `CosmoPowerJAX`, `Tabulated` (constant CAMB/CCL tables, for
  validation; gradients with respect to cosmology are zero).
- **Transfers.** The integral convention is kept from v0:
  C_ℓ = 4π ∫ d ln k Δ²_ℛ(k) S_a(k) S_b(k). The density transfer is recovered at
  z = 0 as T_δ(k) = [k³ P_lin(k, 0) / (2π² Δ²_ℛ(k))]^{1/2} and assumed
  **separable**, T_δ(k, z) = T_δ(k) D(z). Weyl and velocity transfers follow from
  linear theory: Poisson for the Weyl potential, continuity for the velocity,
  T_v(k, z) = a H(z) f(z) T_δ(k) D(z) / k. Signs must match the CAMB conventions
  used in v0. Separability is what lets the FFTLog act once per slot on
  W(χ) D(z(χ)) with all k dependence outside the transform.
- **Velocity on horizon scales.** The continuity relation agrees with CAMB's
  Newtonian-gauge CDM velocity only sub-horizon; peculiar velocities live at low
  z and low ℓ, where the two drift apart. v1 is not expected to reproduce v0 there.
  A follow-up CAMB comparison (both transfers are available in v0) sets the ℓ
  below which the factorised transfer is unreliable.
- **Emulator coverage.** Outside the emulator's (k, z) range: below k_min, use
  the primordial slope (T → const); above z_max, scale with D(z). This matters for
  PV/fNL (low k) and CMB lensing (high z).

### 5.5 Integrators

Integrators take windows and return spectra:

```python
WindowFn = Callable[[Array, bool], Sequence[Array]]  # (chi, limber) -> per observable


class Integrator(Protocol):
    def spectra(
        self,
        terms: Sequence[Sequence[Term]],  # the terms of each observable
        windows: WindowFn,  # θ closed over by Model
        ells: NDArray,  # static
        chi_range: tuple[float, float],  # window support at the fiducial
        state: CosmoState,
    ) -> Array: ...  # (n_ell, n_obs, n_obs), beams and noise excluded
```

Each integrator owns its χ grid (built from `chi_range`), its ℓ batching and its
reduction, and calls `windows(chi, limber)` on its own grid. The terms'
ℓ-prefactors are applied inside. Shared helpers in `corrtracers.integrate.base`:
`flatten_terms`, `ell_prefactors`, `pair_spectra` (the reduction below),
`trapezoid_weights` and `map_ells` (the checkpointed, batched `lax.map`).

- `Limber(n_k, n_chi, ell_batch_size)`: k = (ℓ + ½)/χ on its own log-spaced χ
  grid, so windows are read at their own nodes; Bessel-derivative terms use the
  extended-Limber stencil, with the shifted windows read from a cubic Hermite
  interpolant in ln χ. `n_k` sizes the ℓ-independent amplitude table.
- `FFTLog(n_chi, bias=..., log_kr_offset=..., pad=..., ell_batch_size=...)`: one
  fftloggin plan per distinct `(derivative_order, fftlog_shift)` on its padded
  log-χ grid, applied to all terms sharing it (`vmap`); paired k grid per ℓ.
  `FFTLog.sources(terms, win, chi, ell_min, state)` exposes the per-term sources
  behind `spectra` for diagnostics (`notebooks/fftlog_terms.py`).
- `Hybrid(fftlog, limber, ell_switch)`: static split of the ℓ grid. **Deferred**:
  under `spectra` it is a split of `ells` and a concatenation, added when
  profiling shows a need.

Both integrators map over ℓ with `jax.lax.map(..., batch_size=ell_batch_size)`.
For each ℓ, inside the map body, the term sources are summed per observable and
then squared and integrated over k:

```
s[i, k] = Σ_{a: obs(a) = i} π_a(ℓ) S[a, k]                     # segment_sum over obs_index
C[i, j] = 4π Σ_k w_k Δ²_ℛ(k) s[i, k] s[j, k]                   # (n_obs, n_obs)
```

Only `C` leaves the map. Summing before squaring is exact, because the k
integral is bilinear:

```
Σ_ab M_ia M_jb Σ_k w Δ² S_a S_b = Σ_k w Δ² (Σ_a M_ia S_a)(Σ_b M_jb S_b)
```

Here `M` is the term → observable indicator (`obs_index` as an index array). This
replaces the numba `assemble_*` loops and their symmetry-factor bookkeeping, and
the size kept for all ℓ is `n_obs²` rather than `n_slots × n_k` (§8).

### 5.6 Model

```python
@register_dataclass
@dataclass(frozen=True)
class Model:
    tracers: PyTree[Tracer]  # any pytree with Tracer leaves
    ells: Array  # static
    cosmology: Cosmology
    integrator: Integrator  # owns its chi grid and ell_batch_size
    grids: Grids  # background ln a grid
    chi_range: tuple[float, float]  # from `fiducial` and the tracers' z support

    def default_params(self) -> Params: ...
    def cl(self, params) -> Cl: ...
    def cl_slots(self, params) -> Cl: ...  # per-term spectra, labels = slot_labels
```

At construction the model:

1. builds the background ln a grid and, from `fiducial` and the tracers'
   redshift support, the χ range every integrator grid must cover;
2. flattens `tracers` once with `Tracer`s as leaves. Each leaf's pytree path is
   its observable label (`g[0]`, `lsst.g[1]`, `cmb`) and the flatten order is the
   observable order. For dicts that is sorted key order, so the layout does not
   depend on insertion order, and a tree rebuilt by `jax.tree.map` gives the same
   model. A bare `Tracer` has an empty path and is rejected; non-`Tracer` leaves
   and an empty tree raise. The slots follow: `slot_terms`, `slot_obs` (the
   observable of each slot) and `slot_labels` (`g[3].terms.rsd`);
3. checks that `jax_enable_x64` is on and raises otherwise.

`Model.cl` loops over tracers in Python. Under `jit` the loop is traced once and
unrolled, since the tracer list is fixed at construction; there is no
data-dependent control flow. `Model` is **not** a pytree: `jax.jit(model.cl)`
closes over it, which keeps `ells`, grids, labels and FFTLog plans static without
declaring them as meta fields.

`Model.cl_slots(params)` returns the slot × slot spectra (density, RSD,
density-RSD, …) for C_ℓ decompositions: `cl` of a model with one single-term,
noiseless tracer per slot, built on first use and cached. Thanks to the flatten
and (sorted) term orders, slot k of that model is `slot_labels[k]`, and summing
over each observable's slots gives `cl(params).signal` exactly. Beams and
integrators carry over because it *is* `cl`; it is meant for plots, not `jacfwd`.

### 5.7 Cl

```python
@register_dataclass
@dataclass(frozen=True)
class Cl:
    signal: Array  # (n_ell, n_obs, n_obs)
    noise: Array  # (n_ell, n_obs), diagonal
    ells: Array
    labels: tuple[str, ...]  # static

    @property
    def total(self) -> Array: ...
    def __getitem__(self, pair: tuple[str, str]) -> Array: ...
```

Noise is part of `Cl` because some noise terms depend on θ (e.g. peculiar
velocity shot noise depends on cosmology). From `Model.cl_slots`, the labels are
slot labels (`cl["g[0].terms.density", "g[0].terms.rsd"]`) and the noise is zero.

### 5.8 Fisher

```python
def jacobian(cl_fn, theta, *, differentiate_noise=True) -> Jacobian:
    flat, unravel = ravel_pytree(theta)
    J, C = jax.jacfwd(lambda x: total(cl_fn(unravel(x))), has_aux=True)(flat)
    return Jacobian(C, J, ells, labels, names)                    # J: (ℓ, i, j, P)

def fisher_from_jacobian(jac: Jacobian, cov: GaussianCovariance, *, observables=None) -> Array:
    C, J, ells, labels, names = jac
    keep = select(labels, *observables)                           # (i,) bool, globs
    m = cov.pair_mask(ells, labels) & keep[:, None] & keep[None]  # (ℓ, i, j) bool
    C = jnp.where(m, C, jnp.eye(n_obs))                           # identity padding
    dC = jnp.where(m[..., None], J, 0.0)                          # zero padding
    Cinv = jnp.linalg.inv(C)                                      # plain inverse
    F = ½ Σ_ℓ (2ℓ+1) f_sky[i, j] Tr[C⁻¹ ∂_a C C⁻¹ ∂_b C]          # one einsum

def fisher(cl_fn, theta, cov, *, differentiate_noise=True) -> Array:
    return fisher_from_jacobian(jacobian(cl_fn, theta, ...), cov)
```

The Jacobian is the expensive part; the assembly is a few small inverses and
einsums per ℓ. Computing it once serves every subset of observables, e.g. the
auto- and joint forecasts of two surveys:

```python
J = ct.jacobian(lambda th: model.cl(reparam(th)), theta)
joint = ct.fisher_from_jacobian(J, cov)
names = J.names
gg = ct.to_fimx(ct.fisher_from_jacobian(J, cov, observables="g*"), names)
gg = fimx.fix(gg, ct.matching(names, "b_bbh*"))
bb = ct.to_fimx(ct.fisher_from_jacobian(J, cov, observables="bbh*"), names)
bb = fimx.fix(bb, ct.matching(names, "b_g*"))
```

Slicing `Cl` inside `cl_fn` instead would rerun `jacfwd` through the whole model
for each subset. A subset leaves the rows of parameters that only affect excluded
observables at zero, hence the `fimx.fix`. `observables` are `fnmatch` globs, in which
brackets form a character class: one bin is `"g[[]0]"`, and `"g[*]"` matches
nothing (which raises).

- f_sky per observable pair is the **min** of the two tracers' f_sky (as in v0,
  `_fisher_matrix_trace`).
- Keys of `ell_ranges` and `f_sky` are label path prefixes: a key applies to a
  label equal to it or starting with it followed by `.` or `[` (`"lsst"` and
  `"lsst.g"` both cover `"lsst.g[0]"`), and the longest matching key wins.
  An observable without a matching `ell_ranges` key uses every ℓ; `f_sky`
  needs a key for every label. A key naming a missing leaf under a present
  prefix (`"g[5]"` with five bins) raises; keys under a prefix absent from the
  labels are ignored (one `cov` serves spectra sliced to a subset).
- Per-observable ℓ ranges become a boolean pair mask per ℓ. Outside an
  observable's range its row and column of C are replaced by the identity and its
  derivatives by zero; the trace then reduces to the active block with fixed
  shapes. The matrices are ~10×10, so a plain inverse is used; the stabilised
  Cholesky/equilibration path of v0 is dropped.
- `jacobian` is a single `jax.jit`. Compile time scales with the number of
  slots, not with the number of multipoles (the `lax.map` body is compiled once),
  and the persistent compilation cache makes reruns with the same shapes free.
  The assembly is a second, cheap `jax.jit`; observable subsets are masks, so
  shapes stay fixed and it compiles once for all of them.
- `differentiate_noise=False` wraps the noise in `stop_gradient` to reproduce v0.
- `fisher` and `fisher_from_jacobian` return a plain `(n_params, n_params)`
  `jax.Array` in the order of `path_names(theta)` (`jac.names`). Labelling and
  post-processing live outside, in [fimx](https://github.com/binado/fimx)
  (optional, Python >= 3.12): `ct.to_fimx(F, names)` gives a labelled
  `xarray.DataArray`; then `fimx.fix`, `fimx.marginalize`, `fimx.combine` with
  `fimx.gaussian_prior`, `fimx.inv` and `fimx.errors`. These take explicit names;
  `ct.matching(names, *globs)` resolves `fnmatch` globs. I/O is HDF5 (`.h5`; the extension is free):
  `fimx.io.save_dataset(path, F, fiducials=...)`, and
  `fimx plot corner a.h5 b.h5` (extras `fimx[cli,plotting]`) overlays forecasts (it needs `fiducials`), and `fimx plot matrix a.h5` draws the correlation heatmap of a stored covariance.

### 5.9 Likelihood

```python
def knox_covariance(total, ells, f_sky) -> npt.NDArray:           # (ℓ, n_pair, n_pair)
    a, b = np.triu_indices(n_obs)                                 # unique pairs a ≤ b
    Cov[ab, cd] = (C[ac] C[bd] + C[ad] C[bc]) / (2ℓ+1) · f_abcd / (f_ab f_cd)

def gaussian_loglike(cl_fn, data, cov, *, fiducial=None, observables=None):
    active = cov.pair_mask(ells, labels)[:, a, b] & keep[a] & keep[b]
    P = masked_cholesky_inverse(knox_covariance(fiducial.total, ...), active)  # host, once
    d = data.total[:, a, b]
    def loglike(theta):
        r = where(active, d - cl_fn(theta).total[:, a, b], 0)
        return -½ Σ_ℓ rᵀ P r                                     # no normalisation constant
    return loglike
```

- The data vector is the unique pairs of the total (signal plus noise) spectra;
  noise is part of the model, so θ-dependent noise is differentiated.
- Footprints are assumed nested: `f_ab = min(f_a, f_b)` and
  `f_abcd = min(f_a, f_b, f_c, f_d)`, so two pairs are correlated over their
  overlap. With one `f_sky` this is the usual `1 / ((2ℓ+1) f_sky)`.
- The covariance is evaluated once at `fiducial` (default `data`; pass the model
  at the fiducial when `data` is noisy) and does not depend on θ. Its precision
  is factorised on the host (batched Cholesky, inactive pairs padded by the
  identity and then zeroed, as in §5.8), and closed over as a constant of
  `n_ell · n_pair²` floats, `n_pair = n_obs (n_obs + 1) / 2`.
- On Asimov data `-∂² ln L` at the fiducial is `Jᵀ P J`, which equals
  `ct.fisher` for a uniform `f_sky` (the Knox ⇔ trace identity). With unequal
  sky fractions the Knox form is the more faithful one: the trace only applies
  `f_ab` pair by pair.
- **Reverse mode.** NUTS/HMC need `value_and_grad` of a scalar, which reverse
  mode gives for a few forward passes whatever P. A `lax.map` is a scan, and
  under `grad` a scan stores every iteration's residuals, here the sources of
  each ℓ batch: the `L · A · N` term of §8 that the map exists to avoid. The
  map body is therefore wrapped in `jax.checkpoint(..., prevent_cse=False)`:
  only each batch's inputs are stored and the body is recomputed on the
  backward sweep (about one extra forward pass). Evaluation and `jacfwd` are
  unaffected.
- Samplers are not dependencies; `notebooks/nuts_example.py` runs blackjax
  NUTS in coordinates whitened by the Fisher covariance.

## 6. API diagram

In the class diagram, `call(...)` stands for `__call__` (Mermaid renders
double underscores as bold). `$` marks class-level (static) attributes.

```mmd
classDiagram
    direction TB

    class Model {
        +tracers PyTree~Tracer~
        +ells Array
        +cosmology Cosmology
        +integrator Integrator
        +grids Grids
        +chi_range tuple
        +default_params() Params
        +cl(params) Cl
    }

    class Tracer {
        <<abstract>>
        +terms dict[str, Term]
        +noise Noise
        +default_params() dict
        +windows(chi, state, p) Array
        +noise_spectrum(ells, state, p) Array
    }
    class NumberCounts {
        +z Array
        +nz Array
        +bias Bias
        +beam Beam
    }
    class DistanceCounts {
        +dl Array
        +ndl Array
        +bias Bias
        +beam Beam
    }
    class WeakLensing {
        +z Array
        +nz Array
    }
    class CMBLensing
    class PeculiarVelocity {
        +z Array
        +nz Array
    }

    class Term {
        <<abstract>>
        +transfer Transfer$
        +derivative_order int$
        +fftlog_shift int$
        +window(chi, state, sel, p) Array
        +ell_prefactor(ells) Array
        +k_prefactor(k, state, p) Array
    }
    class Density
    class RSD
    class PNG {
        +bphi float
    }
    class Magnification
    class Lensing
    class Velocity

    class Bias {
        <<protocol>>
        +call(z, state, p) Array
    }
    class Noise {
        <<protocol>>
        +call(ells, state, p) Array
    }
    class Beam {
        <<protocol>>
        +call(ells) Array
    }

    class Cosmology {
        +pk PowerSpectrum
        +call(cosmo_params, grids) CosmoState
    }
    class CosmoState {
        +chi(z) Array
        +z_of_chi(chi) Array
        +H(z) Array
        +D(z) Array
        +f(z) Array
        +chi_star Array
        +primordial(k) Array
        +transfer(kind, k, z) Array
    }
    class PowerSpectrum {
        <<protocol>>
        +call(cosmo_params, k, z) Array
    }
    class EisensteinHu
    class CosmoPowerJAX
    class Tabulated

    class Integrator {
        <<protocol>>
        +spectra(terms, windows, ells, chi_range, state) Array
    }
    class Limber {
        +n_k int
        +n_chi int
        +ell_batch_size int
    }
    class FFTLog {
        +n_chi int
        +bias float
        +ell_batch_size int
    }

    class Cl {
        +signal Array
        +noise Array
        +ells Array
        +labels tuple[str]
        +total Array
    }
    class GaussianCovariance {
        +f_sky float | dict
        +ell_ranges dict
    }
    class fisher {
        <<function>>
        +jacobian(cl_fn, theta) Jacobian
        +fisher_from_jacobian(jac, cov, observables) DataArray
        +fisher(cl_fn, theta, cov) DataArray
    }

    Model "1" *-- "1..*" Tracer
    Model *-- Cosmology
    Model *-- Integrator
    Model ..> Cl : cl(params)

    Tracer <|-- NumberCounts
    Tracer <|-- DistanceCounts
    Tracer <|-- WeakLensing
    Tracer <|-- CMBLensing
    Tracer <|-- PeculiarVelocity
    Tracer "1" *-- "1..*" Term
    Tracer o-- Noise
    NumberCounts o-- Bias
    DistanceCounts o-- Bias
    NumberCounts o-- Beam

    Term <|-- Density
    Term <|-- RSD
    Term <|-- PNG
    Term <|-- Magnification
    Term <|-- Lensing
    Term <|-- Velocity

    Cosmology *-- PowerSpectrum
    Cosmology ..> CosmoState : creates
    PowerSpectrum <|.. EisensteinHu
    PowerSpectrum <|.. CosmoPowerJAX
    PowerSpectrum <|.. Tabulated

    Integrator <|.. Limber
    Integrator <|.. FFTLog

    fisher ..> Cl : jacfwd of cl_fn
    fisher ..> GaussianCovariance
    fisher ..> Array : returns
```

### Evaluation flow

```mmd
flowchart LR
    theta["θ (free params)"] -->|reparam| params["params pytree"]
    params -->|"params['cosmo']"| cosmo["Cosmology"]
    cosmo --> state["CosmoState<br/>chi(z), H, D, f, T(k,z)"]
    params -->|"params[tracers] leaves"| win["Term windows W(chi)<br/>loop over tracers"]
    state --> win
    win --> integ["Integrator.spectra<br/>Limber / FFTLog"]
    state --> integ
    subgraph map["lax.map over ℓ (batches of ell_batch_size)"]
        src["sources S<br/>(term, k)"] --> mix["segment_sum<br/>term → observable"]
        mix --> pair["k integral<br/>with Δ²_ℛ → (obs, obs)"]
    end
    integ --> src
    pair --> cl["Cl (signal, noise)"]
    cl --> jac["ct.jacobian<br/>jacfwd (once)"]
    jac --> fisher["ct.fisher_from_jacobian<br/>Gaussian trace per subset"]
    fisher --> F["Array (n_params, n_params)"]
```

## 7. JAX pitfalls to design around

| v0 pattern | Problem under JAX | v1 approach |
|---|---|---|
| `_infer_chi_bounds` calls `float(cosmology...)` | concrete values from traced θ | grids fixed from `fiducial` at construction |
| boolean `k_mask` indexing | data-dependent shapes | masks computed from fixed grids (NumPy constants) |
| SVD low-rank decomposition of T(k,z) | unstable gradients near degenerate singular values | rank-1 T(k)·D(z) by construction (flat ΛCDM, fixed m_ν) |
| `np.nan_to_num` for lensing χ→0 | NaN gradients through `where` | double-`where`, grid starts at z_min > 0 |
| numba `batch_interp` | not traceable | vmapped `jnp.interp` (or `interpax`) |
| numba assembly loops | not traceable | per-ℓ `segment_sum` over terms + einsum (`pair_spectra`) |
| masked Fisher inversion | variable sizes | identity padding of C, zero padding of ∂C, plain inverse |
| mutable `Parameter` values | side effects | params pytree + `reparam` |
| `jax_enable_x64` set on import | global side effect in the host process | checked at `Model` construction, set by the caller |

## 8. Memory budget

With L multipoles, A slots, O observables, N k nodes per ℓ, P free parameters
and a batch of b multipoles, memory under `jacfwd` has two parts:

| | size | scales with |
|---|---|---|
| kept for all ℓ (map output and its tangents) | `L · O² · (1 + P)` | L |
| per batch (sources, FFTLog work arrays, tangents) | `b · A · N · (1 + P)` | the integrator's `ell_batch_size` |

The per-ℓ reduction (§5.5) keeps the first term at `O²` per ℓ. Stacking the
sources instead (`L · A · N · (1 + P)`) costs ≈ 95 GB for the Euclid × BBH
forecast (L = 1096, A = 116, N ≈ 2660, P ≈ 36), against ≈ 265 MB for the
spectra. The per-batch peak is then the only one that grows with the problem,
and `ell_batch_size` controls it: ≈ 2.8 GB at b = 32 for that forecast, ≈ 0.7 GB
at b = 8. If P grows large, tangents can also be chunked (`jax.linearize` +
`lax.map` over basis vectors) instead of one `jacfwd`.

## 9. Validation

- **C_ℓ**: extend `notebooks/pyccl_comparison.py` to include v1 against CCL and
  CAMB (the reference implementations), with the `Tabulated` backend first
  (isolates pipeline errors from emulator errors), then EH and CosmoPower-JAX.
- **Fisher**: standalone experiment comparing v1 against v0 for the
  3x2pt + BBH + fNL configuration.
- **Derivatives**: `jax.test_util.check_grads` on each component; `jacfwd`
  against finite differences of the same JAX pipeline; for each emulator, against
  CAMB finite differences (emulators are not trained on derivatives).
- **Low-k extrapolation**: a unit test (not only a notebook) comparing T_δ(k)
  below the emulator's k_min against CAMB tables. The PNG bias scales as
  fNL / (k² T(k)), so this is the extrapolation that silently moves fNL.
- **Velocity transfer**: follow-up notebook comparing T_v from continuity against
  CAMB's Newtonian-gauge CDM velocity transfer over k at a few redshifts, to set
  the ℓ range where v1 and v0 are expected to agree.
- **Fisher, fNL and bias**: v0 differentiates amplitudes analytically, so its
  fNL and bias rows are an independent check of the autodiff path.
- **Transformability**: tests that `jit`, `grad` and `vmap` run on each public
  function.
- **Compile time**: measured in the first vertical slice for the full
  3x2pt + BBH + fNL slot count under `jacfwd`.

## 10. Migration plan

1. **First vertical slice**: background cosmology, `EisensteinHu`, `Tabulated`,
   `NumberCounts` + `Density`, `CMBLensing`, `Limber`, `Model`, `Cl`, `ct.fisher`.
   Validate in the CCL/CAMB notebook.
2. **Remaining terms**: `RSD`, `PNG`, `Magnification`, `WeakLensing`,
   `PeculiarVelocity`, noise and beams.
3. **Non-Limber**: `FFTLog` on fixed grids with `lax.map` over ℓ.
4. **CosmoPower-JAX** backend, emulator-range extrapolation, derivative validation.
5. **Fisher parity** with v0; retire numba, CAMB/CLASS backends and v0 classes.

## 11. Module layout

```
src/corrtracers/
  cosmology/
    background.py     growth.py     state.py
    pk/               eisenstein_hu.py  cosmopower.py  tabulated.py
  tracers/            base.py  number_counts.py  lensing.py  velocity.py
  terms.py
  bias.py  noise.py  beam.py
  integrate/          limber.py  fftlog.py
  model.py            # Model, Cl, slot/observable indexing
  fisher.py           # GaussianCovariance, jacobian, fisher_from_jacobian, fisher
  likelihood.py       # knox_covariance, gaussian_loglike
  params.py           # tree paths, globs, ravel with names
  utils/windows.py    # host-side helpers, e.g. get_distribution_bins
```

## 12. Open questions

1. **Noise derivatives.** Differentiate θ-dependent noise by default (exact
   Gaussian Fisher) or match v0 (`differentiate_noise=False`)?
2. **Cosmology parameter basis.** Emulator-native
   (`omega_b, omega_cdm, h, n_s, ln10As`) as canonical, with other bases
   (Ω_m, σ_8, …) via `reparam`? σ_8 requires an extra integral over P_lin.

### Resolved

- **Model as a pytree**: no. Gradients with respect to n(z) go through the
  `selection` hook when needed.
- **`Hybrid` integrator**: deferred; FFTLog on fixed grids covers ℓ ≤ 500.
- **Massive neutrinos**: fixed mass, not a free parameter; rank-1 transfer.
- **Tracer grouping/stacking**: dropped in favour of a plain loop under `jit`.
- **Sky fraction per pair**: min, as in v0 (the earlier draft said geometric mean).
- **Beam**: signal only.
- **Masked inversion**: identity/zero padding with a plain inverse.
- **x64**: checked, not set, by the package.

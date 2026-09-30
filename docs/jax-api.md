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
| Memory control | `jax.lax.map(..., batch_size=)` over ℓ inside the FFTLog integrator |
| ℓ range | 1–500 |
| Tracer granularity | **one tracer instance per tomographic bin**; tracers given as `dict[str, list[Tracer]]` |
| Compute granularity | same as user granularity: a plain Python loop over tracers inside `jit` (unrolled at trace time). No grouping or stacking |
| Parameters | pytree mirroring the tracer tree, plus a `"cosmo"` entry |
| Parameter names | derived mechanically from the flattened tree path of `θ`: dict keys joined with `.`, sequence/array indices as `[i]` (`cosmo.fNL`, `g[3].b`, `b_g[3]`) |
| Shared / derived parameters | user-supplied `reparam(θ) -> params`, composed before `model.cl` |
| `Model` as pytree | **No.** `Model` is closed over (`jax.jit(model.cl)`); n(z) nuisances go through the `selection` hook |
| Beam | multiplies the **signal only**; noise is added unconvolved (as in v0) |
| Fisher sky fraction | per observable pair, **min** of the two tracers' f_sky (as in v0) |
| Fisher ℓ ranges | identity padding of C and zero padding of ∂C outside each observable's range, then a plain `jnp.linalg.inv` per ℓ |
| Compilation | `ct.fisher` is one `jax.jit`; compile is paid once per set of shapes and reused through the persistent compilation cache |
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
z_lsst, nz_lsst = ...      # nz_lsst: (n_bins, n_z), e.g. erf bin-probability selection
z_gw, nz_gw     = ...
ell_n, nl_kk    = ...      # CMB lensing noise table

def bins(z, nz_bins, **kw):
    return [ct.NumberCounts(z, nz_i, **kw) for nz_i in nz_bins]

tracers = {
    "g":     bins(z_lsst, nz_lsst,
                  terms=(ct.Density(), ct.RSD(), ct.PNG()),
                  bias=ct.bias.Linear(1.2),
                  noise=ct.noise.Shot(n_bar=...)),
    "bbh":   bins(z_gw, nz_gw,
                  terms=(ct.Density(), ct.PNG(p=1.0)),
                  bias=ct.bias.Linear(2.0),
                  beam=ct.beam.SkyLocalization(area_deg2=...)),
    "kappa": [ct.CMBLensing(noise=ct.noise.Table(ell_n, nl_kk))],
    "v":     [ct.PeculiarVelocity(z_pv, nz_pv, noise=ct.noise.VelocityShot(n_pv))],
}

model = ct.Model(
    tracers,
    ells=jnp.arange(1, 501),
    cosmology=ct.Cosmology(pk=ct.pk.CosmoPowerJAX()),     # or ct.pk.EisensteinHu()
    integrator=ct.FFTLog(n_chi=2048, ell_batch_size=32),  # or ct.Limber()
    fiducial=ct.PLANCK18,                                  # fixes grids only
)

params = model.default_params()
# {'cosmo': {'omega_b': .., 'omega_cdm': .., 'h': .., 'n_s': .., 'ln10As': .., 'fNL': 0.0},
#  'g':     [{'b': 1.2}, {'b': 1.2}, ...],
#  'bbh':   [{'b': 2.0}, ...],
#  'kappa': [{}],
#  'v':     [{}]}

cl = jax.jit(model.cl)(params)      # ct.Cl
cl.total.shape                      # (n_ell, n_obs, n_obs)
cl["g[2]", "kappa[0]"]              # label lookup (host-side)
```

### Fisher with shared parameters

```python
def reparam(theta):
    p = model.default_params()
    p["cosmo"] = {**p["cosmo"], **theta["cosmo"]}
    p["g"]   = [{"b": b} for b in theta["b_g"]]            # per-bin
    p["bbh"] = [{"b": theta["b_bbh"]}] * len(p["bbh"])     # shared across bins
    return p

theta = {
    "cosmo": {"omega_cdm": 0.12, "h": 0.67, "fNL": 0.0},
    "b_g":   jnp.full(5, 1.2),
    "b_bbh": 2.0,
}
cov = ct.GaussianCovariance(f_sky={"g": 0.4, "bbh": 1.0, "kappa": 0.4, "v": 0.4},
                            ell_ranges={"kappa": (8, 500), "bbh": (2, 100)})

F = ct.fisher(lambda th: model.cl(reparam(th)), theta, cov)
F.marginalize("b_*").errors()["cosmo.fNL"]
```

`ct.fisher` knows nothing about `Model`: it takes any `θ -> Cl` function. The
free parameters are exactly the leaves of `theta`; everything else is a constant
closed over by `reparam`. Parameter names are the flattened paths of `theta`
(`cosmo.fNL`, `b_g[3]`, `b_bbh`), so the same rule produces `g[3].b` when
`theta` is `model.default_params()` itself.

## 5. Components

### 5.1 Tracer

One tracer = one field on the sky = one row/column of the C_ℓ matrix.

```python
@register_dataclass
@dataclass(frozen=True)
class NumberCounts(Tracer):
    z: Array                       # leaf
    nz: Array                      # leaf, normalised to ∫ nz dz = 1 at construction
    terms: tuple[Term, ...]        # static structure, leaves inside terms
    bias: Bias
    noise: Noise | None = None
    beam: Beam | None = None

    def default_params(self) -> dict: ...                       # e.g. {"b": 1.2}
    def windows(self, chi, state: CosmoState, p) -> Array: ...  # (n_terms, n_chi)
    def noise_spectrum(self, ells, state, p) -> Array: ...      # (n_ell,)
```

- `nz` is interpolated **at evaluation time** onto `z(χ; θ)`:
  `W(χ) = interp(z(χ), z, nz) · H(z(χ))`. Pre-interpolating onto χ at build time
  would freeze χ(z) at the fiducial cosmology.
- Tracer kinds: `NumberCounts`, `WeakLensing`, `CMBLensing`, `PeculiarVelocity`.
- Optional future hook: `selection: Callable[(z, nz, p), nz]` for traced photo-z
  nuisances (Δz shift, σ_z in the erf bin-probability selection).

### 5.2 Term

A term is one physical contribution to a tracer's kernel (what `Kernel` is in v0).

```python
class Term:
    transfer: ClassVar[Transfer]          # DENSITY | WEYL | VELOCITY
    derivative_order: ClassVar[int] = 0   # j_ℓ^{(n)}
    fftlog_shift: ClassVar[int] = 0

    def window(self, chi, state, sel, p) -> Array: ...
    def ell_prefactor(self, ells) -> Array: ...
    def k_prefactor(self, k, state, p) -> Array: ...
```

Terms: `Density`, `RSD`, `PNG`, `Magnification`, `Lensing` (galaxy and CMB),
`Velocity`. Amplitudes (bias, b_φ, …) are part of `window`/`k_prefactor`; the v0
`amplitude()` / `amplitude_gradients()` split disappears because autodiff
replaces the analytic gradients.

### 5.3 Parameters

- `params = {"cosmo": {...}, **{group: [dict per tracer]}}`, mirroring `tracers`.
  The group name `"cosmo"` is reserved.
- Built with `jax.tree.map(lambda t: t.default_params(), tracers, is_leaf=is_tracer)`.
- Names for Fisher output come from `jax.tree_util.tree_flatten_with_path`
  applied to `θ`, formatted by one small function: dict keys joined with `.`,
  sequence and array indices as `[i]`. Examples: `cosmo.fNL`, `g[3].b` (default
  layout), `b_g[3]` (reparametrised layout of §4). Dots and brackets are kept so
  that `fnmatch` globs (`b_*`, `*.b`, `cosmo.*`) select parameters for
  marginalisation.
- `default_params()` must round-trip through `ravel_pytree`; tracers without
  parameters contribute `{}` and therefore no leaves.
- `fNL` lives in `cosmo`, since it is shared by every PNG term.

### 5.4 Cosmology and CosmoState

```python
cosmology = ct.Cosmology(pk=ct.pk.CosmoPowerJAX())     # static configuration
state = cosmology(params["cosmo"], grids)             # CosmoState pytree, once per call

state.chi(z); state.z_of_chi(chi); state.H(z)
state.D(z); state.f(z); state.chi_star
state.primordial(k)                                   # Δ²_ℛ(k)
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

All integrators return source terms of one shape, `(n_ell, n_slots, n_k)`, where
a *slot* is one (tracer, term) pair.

- `Limber()`: χ = (ℓ + ½)/k, evaluated directly.
- `FFTLog(n_chi, ell_batch_size, bias=..., lowring=...)`: fftloggin plans built at
  model construction on the fixed χ grid; ℓ processed with
  `jax.lax.map(..., batch_size=ell_batch_size)` to bound memory.
- `Hybrid(fftlog, limber, ell_switch)`: static split of the ℓ grid. **Deferred**:
  FFTLog over all 500 multipoles is cheap on fixed grids, so it is added only if
  profiling shows a need.

After the sources, two einsums finish the calculation, shared by all integrators:

```
pair[l, a, b] = 4π ∫ dlnk Δ²_ℛ(k) S[l, a, k] S[l, b, k]        # slot × slot
C[l, i, j]    = Σ_ab M[i, a] pair[l, a, b] M[j, b]               # M: slot → observable
```

This replaces the numba `assemble_*` loops and their symmetry-factor
bookkeeping.

### 5.6 Model

```python
@register_dataclass
@dataclass(frozen=True)
class Model:
    tracers: dict[str, list[Tracer]]
    ells: Array                    # static
    cosmology: Cosmology
    integrator: Integrator
    grids: Grids                   # built from `fiducial` in the constructor

    def default_params(self) -> Params: ...
    def cl(self, params) -> Cl: ...
```

At construction the model:

1. computes fixed grids (background z, log-χ, k) from `fiducial` and the tracers'
   redshift support;
2. assigns observable indices and labels (`g[0]`, …) and slot indices, and builds
   the static slot-to-observable mixing matrix `M`;
3. checks that `jax_enable_x64` is on and raises otherwise.

`Model.cl` loops over tracers in Python. Under `jit` the loop is traced once and
unrolled, since the tracer list is fixed at construction; there is no
data-dependent control flow. `Model` is **not** a pytree: `jax.jit(model.cl)`
closes over it, which keeps `ells`, grids, labels and FFTLog plans static without
declaring them as meta fields.

### 5.7 Cl

```python
@register_dataclass
@dataclass(frozen=True)
class Cl:
    signal: Array                  # (n_ell, n_obs, n_obs)
    noise: Array                   # (n_ell, n_obs), diagonal
    ells: Array
    labels: tuple[str, ...]        # static

    @property
    def total(self) -> Array: ...
    def __getitem__(self, pair: tuple[str, str]) -> Array: ...
```

Noise is part of `Cl` because some noise terms depend on θ (e.g. peculiar
velocity shot noise depends on cosmology).

### 5.8 Fisher

```python
def fisher(cl_fn, theta, cov: GaussianCovariance, *, differentiate_noise=True) -> FisherResult:
    flat, unravel = ravel_pytree(theta)
    cl = cl_fn(theta)
    J = jax.jacfwd(lambda x: total(cl_fn(unravel(x))))(flat)     # (ℓ, i, j, P)
    m = cov.pair_mask(cl.ells)                                    # (ℓ, i, j) bool
    C = jnp.where(m, cl.total, jnp.eye(n_obs))                    # identity padding
    dC = jnp.where(m[..., None], J, 0.0)                          # zero padding
    Cinv = jnp.linalg.inv(C)                                      # plain inverse
    F = ½ Σ_ℓ (2ℓ+1) f_sky[i, j] Tr[C⁻¹ ∂_a C C⁻¹ ∂_b C]          # one einsum
```

- f_sky per observable pair is the **min** of the two tracers' f_sky (as in v0,
  `_fisher_matrix_trace`).
- Per-observable ℓ ranges become a boolean pair mask per ℓ. Outside an
  observable's range its row and column of C are replaced by the identity and its
  derivatives by zero; the trace then reduces to the active block with fixed
  shapes. The matrices are ~10×10, so a plain inverse is used; the stabilised
  Cholesky/equilibration path of v0 is dropped.
- `fisher` wraps the Jacobian and the trace in a single `jax.jit`. Compile time
  scales with the number of slots, not with the number of multipoles (the
  `lax.map` body is compiled once), and the persistent compilation cache makes
  reruns with the same shapes free.
- `differentiate_noise=False` wraps the noise in `stop_gradient` to reproduce v0.
- `FisherResult`: `matrix`, `names`, `covariance()`, `errors()`,
  `marginalize(*globs)`, `fix(*globs)`, `add_prior(...)`, `to_file`/`from_file`.

## 6. API diagram

In the class diagram, `call(...)` stands for `__call__` (Mermaid renders
double underscores as bold). `$` marks class-level (static) attributes.

```mmd
classDiagram
    direction TB

    class Model {
        +tracers dict[str, list[Tracer]]
        +ells Array
        +cosmology Cosmology
        +integrator Integrator
        +grids Grids
        +default_params() Params
        +cl(params) Cl
    }

    class Tracer {
        <<abstract>>
        +terms tuple[Term]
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
        +p float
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
        +sources(model, state, params) Array
    }
    class Limber
    class FFTLog {
        +n_chi int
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
    class FisherResult {
        +matrix Array
        +names tuple[str]
        +covariance() Array
        +errors() dict
        +marginalize(globs) FisherResult
        +fix(globs) FisherResult
        +add_prior(prior) FisherResult
    }
    class fisher {
        <<function>>
        +fisher(cl_fn, theta, cov) FisherResult
    }

    Model "1" *-- "1..*" Tracer
    Model *-- Cosmology
    Model *-- Integrator
    Model ..> Cl : cl(params)

    Tracer <|-- NumberCounts
    Tracer <|-- WeakLensing
    Tracer <|-- CMBLensing
    Tracer <|-- PeculiarVelocity
    Tracer "1" *-- "1..*" Term
    Tracer o-- Noise
    NumberCounts o-- Bias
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
    fisher ..> FisherResult : returns
```

### Evaluation flow

```mmd
flowchart LR
    theta["θ (free params)"] -->|reparam| params["params pytree"]
    params -->|"params['cosmo']"| cosmo["Cosmology"]
    cosmo --> state["CosmoState<br/>chi(z), H, D, f, T(k,z)"]
    params -->|"params[group][i]"| win["Term windows W(chi)<br/>loop over tracers"]
    state --> win
    win --> integ["Integrator<br/>Limber / FFTLog<br/>lax.map over ℓ"]
    state --> integ
    integ --> src["sources S<br/>(ℓ, slot, k)"]
    src --> pair["pair spectra<br/>einsum with Δ²_ℛ"]
    pair --> mix["mixing einsum<br/>slot → observable"]
    mix --> cl["Cl (signal, noise)"]
    cl --> fisher["ct.fisher<br/>jacfwd + Gaussian trace"]
    fisher --> F["FisherResult"]
```

## 7. JAX pitfalls to design around

| v0 pattern | Problem under JAX | v1 approach |
|---|---|---|
| `_infer_chi_bounds` calls `float(cosmology...)` | concrete values from traced θ | grids fixed from `fiducial` at construction |
| boolean `k_mask` indexing | data-dependent shapes | masks computed from fixed grids (NumPy constants) |
| SVD low-rank decomposition of T(k,z) | unstable gradients near degenerate singular values | rank-1 T(k)·D(z) by construction (flat ΛCDM, fixed m_ν) |
| `np.nan_to_num` for lensing χ→0 | NaN gradients through `where` | double-`where`, grid starts at z_min > 0 |
| numba `batch_interp` | not traceable | vmapped `jnp.interp` (or `interpax`) |
| numba assembly loops | not traceable | einsum with mixing matrix |
| masked Fisher inversion | variable sizes | identity padding of C, zero padding of ∂C, plain inverse |
| mutable `Parameter` values | side effects | params pytree + `reparam` |
| `jax_enable_x64` set on import | global side effect in the host process | checked at `Model` construction, set by the caller |

## 8. Memory budget

Rough estimate for ~30 slots (5 g bins × 3 terms + 3 bbh × 2 + κ + v, with
headroom) and `n_chi = 2048`: complex FFTLog work arrays take ≈ 30 × 2048 × 16 B
≈ **1 MB per ℓ**. Under `jacfwd` with P ≈ 20 free parameters that becomes
≈ 20 MB per ℓ, i.e. ≈ 10 GB if all 500 multipoles are processed at once.
`ell_batch_size = 32` caps the peak at ≈ 0.6 GB. If needed, tangents can also be
chunked (`jax.linearize` + `lax.map` over basis vectors) instead of one `jacfwd`.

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
  fisher.py           # GaussianCovariance, fisher, FisherResult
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

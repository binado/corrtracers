# JAX API

`corrtracers` computes differentiable angular cross-spectra from native
[cosmograd](https://github.com/binado/cosmograd) perturbations. Python >=3.12
and `cosmograd>=0.2,<0.3` are required. Enable JAX x64 before constructing a
model; the package checks this setting and never changes it.

## Cosmology factory and parameters

```python
import jax
import numpy as np
from cosmograd import EisensteinHu, FlatLCDM
import corrtracers as ct

jax.config.update("jax_enable_x64", True)


def cosmology(p):
    return EisensteinHu(FlatLCDM(**p))


fiducial = dict(
    H0=67.36, omega_m=0.3137721, omega_b=0.0493017, n_s=0.9649, ln10as=3.044
)
z = np.linspace(0.001, 3.0, 400)
tracers = [
    ct.galaxy_clustering(
        "g_0",
        z,
        np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2),
        ct.bias.Linear(1.5),
        rsd=True,
        png=2.0,
        noise=ct.noise.Shot(1e7),
    ),
    ct.cmb_lensing("cmb", z_source=1090.0),
]
model = ct.Model(
    tracers,
    np.arange(2, 501),
    cosmology,
    ct.Limber(zmax=1090.0),
    fiducial,
)
params = model.default_params()
cl = jax.jit(model.cl)(params)
```

The factory contract is `Mapping[str, ArrayLike] -> cosmograd.Perturbations`.
`Model.cl` calls it once, passing `params["cosmo"]` unchanged. The returned
native object goes directly to tracers, bias, noise and integrators.
There is no corrtracers cosmology object or configuration wrapper.

In this example `H0` is in km/s/Mpc, `omega_m` and `omega_b` are fractional
matter and baryon densities, and `ln10as = ln(1e10 A_s)`. Native background
methods use Mpc for distances and 1/Mpc for Hubble rates. Factories may accept
other parameter bases; the forecast notebooks explicitly retain physical
baryon/CDM densities, h and `ln10As` or their saved forecast coordinates.

`fiducial` is required. It sets the cosmological defaults and converts the
integrator's redshift range to the fixed distance range.

The integrators evaluate the linear power spectrum on k grids set by the
multipole and distance ranges, which can extend beyond an emulator's trained
range. corrtracers does not guard against this: build emulator backends with
`extrapolate=True` (cosmograd >= 0.3, which continues the spectrum as
`k P_R(k)` below `k_min` and with the measured log-log slope above `k_max`),
otherwise their own out-of-range behaviour applies and the caller takes the risk.

Defaults have the structure:

```python
{
    "cosmo": dict(fiducial),
    "fNL": 0.0,
    "tracers": {"g_0": {"b": 1.5, "bphi": 2.0}, "cmb": {}},
}
```

`Model` takes a flat sequence of tracers. Each tracer carries a unique `label`
(letters, digits and underscores, so no dots), the first argument of every
factory. Labels name the observables and key `params["tracers"]`, so
restructuring the tracer list never renames a parameter. Observables are
ordered as in the sequence (`g_0`, `cmb`). `Model` is static, closed over by JAX transforms,
and is not a pytree. There are no `Grids`, `Model.grids` or `n_lna` settings.

## Terms, transfers and windows

The integrators assume **flat geometry and scale-independent growth**. Each
term of a tracer is a rank-1 product of a wavenumber part and a redshift part,
and the redshift part (growth) is absorbed into the radial window, so an
integrator only ever projects a 1D window against a 1D transfer:

```
C_ell term = L(ell) * T(k) * integral dchi W(chi) j_ell^(n)(k chi)
```

A tracer provides two pure functions, each returning a dict keyed by term
name with the keys of `tracer.terms`:

- `windows(chi, cosmology, p, fnl)`: `W(chi)`, growth included, physical (a lensing
  window is `g(chi)/chi`);
- `ell_factors(ell, p)`: `L(ell)` for a scalar multipole, traced, so parameters
  such as the magnification slope are differentiable.

The radial windows are pure functions in `corrtracers.physics` (`density`,
`rsd`, `png`, `velocity`, `convergence`, ...); nothing there knows about
tracers. Redshift-binned and luminosity-distance-binned counts share `density`,
`png` and `convergence`; distortions and lensing efficiency differ (see below).
The wavenumber parts depend on the term name alone. `compute_transfer_functions(
cosmology, k)` in `corrtracers.transfers` returns `{term: T(k)}` for every term
of the table, with one power-spectrum evaluation per k grid:

| Term | window `W(chi)` (growth included) | `T(k)` | Bessel derivative | `chi_power` |
| --- | --- | --- | --- | --- |
| `density` | `b D dN/dchi` | `T_delta` | 0 | 0 |
| `rsd` | `-f D dN/dchi` | `T_delta` | 2 | 0 |
| `png` | `(3/5) fNL bphi dN/dchi` | `1` | 0 | 0 |
| `velocity` | `H f D/(1+z) dN/dchi` | `T_delta/k` | 1 | 0 |
| `magnification`, `lensing`, `shear` | `(1+z) D g(chi)/chi` | `-3/2 Omega_m(0) H0^2 T_delta/k^2` | 0 | -1 |

For `DistanceCounts`, the `rsd` window is `-2 gamma f D dN/dchi`, with
`gamma = chi aH/(1 + chi aH)` and `a = 1/(1+z)`, and `magnification` replaces `g`
by the distance-space efficiency `physics.distance_lensing_efficiency`.

`corrtracers.terms.TERMS` is this table (`TermRow(bessel_derivative,
chi_power)`). `chi_power` is the power of `chi` that FFTLog factors out
of the window: the kernel gets a power-law shift and the transform acts on
`W / chi**chi_power`, which converges for lensing windows that do not decay at
small `chi`. Limber reads the physical window directly.

`density_transfer(cosmology, k, k_range)` is
`sqrt(k^3 P_lin(k,0)/(2 pi^2 P_R(k)))`, where the backend supplies both linear
matter power and dimensionless primordial curvature power. Below `k_min`,
`T_delta/k^2` is held constant. Above `k_max`, the transfer continues as a power
law using the slope measured between `0.9 k_max` and `k_max`.

`D(z)` and `f(z)` come from the selected backend's public `growth_function`
and `growth_rate`; native growth has `D(0)=1`. The background protocol provides
`comoving_distance`, `redshift_at_comoving_distance`, `hubble_parameter`,
`hubble_constant` and `matter_density_parameter`. There is no package-specific
matter-era normalization or transfer-shape wrapper.

The `png` term has window `(3/5) * fNL * bphi * selection`. `fNL` is passed
explicitly through tracer window evaluation. The response `bphi` is the runtime
parameter `p["bphi"]` (default: the `png=` value), independent of runtime
density bias; `ct.bias.universal_bphi(b, p=1)` initializes it as `2 delta_c (b-p)`.
Forecasts may retain a saved label such as `cosmo.fNL` in their input theta, but
their reparameterization must assign its value to runtime `params["fNL"]`.

CosmoPower is available natively via
`cosmograd.perturbations.cosmopower.CosmoPower(FlatLCDM(...))`; install the
`emulator` extra. **Its growth is valid only through z=5. CosmoPower with CMB
lensing is unsupported.** There is no fallback growth or redshift extrapolation.
High-redshift forecast notebooks use EH98 for their full source distributions.

## Tracers, selections and source planes

Tracers are built by factory functions that validate and normalise their input
on the host and return plain frozen dataclasses:

| Factory | Tracer | Terms |
| --- | --- | --- |
| `galaxy_clustering(label, z, nz, bias, ...)` | `NumberCounts` | `density`, `rsd`, `magnification`, `png` |
| `gw_cbc_clustering(label, dl, ndl, bias, ...)` | `DistanceCounts` | same switches |
| `weak_lensing(label, z, nz, ...)` | `WeakLensing` | `shear` |
| `cmb_lensing(label, z_source=1090.0)` | `CMBLensing` | `lensing` |
| `peculiar_velocity(label, z, nz, ...)` | `PeculiarVelocity` | `velocity` |

The count factories take the switches `density=True`, `rsd=False`,
`magnification=None` (the slope `s`) and `png=None` (the default `bphi`); `None`
drops the term. Switches are static. The slope and the response are also runtime
parameters, `p["s"]` and `p["bphi"]`. `tracer.terms` lists the enabled terms,
sorted, and `tracer.only(term)` returns a single-term, noiseless copy.

n(z) is normalised in the factory. The selection is `n(z(chi)) H(z(chi))`;
interpolation is C1 cubic Hermite so moving-window derivatives do not alias
against coarse distance grids.

`gw_cbc_clustering` fixes its distribution in luminosity distance. Its selection
is `n(dl(chi)) * [(1+z) + chi H(z)]`, with `dl=(1+z)chi`, so its footprint moves
with cosmology; leave headroom in the integrator's `zmax` for that shift. Optional
`area_deg2` damps every term's `ell_factors` by the sky-localisation Gaussian beam
`exp(-ell(ell+1)/ell_d^2)`. `rsd` and `magnification` evaluate the
luminosity-distance-space (LDS) expressions: luminosity-distance-space
distortions (LSD) and LDS lensing. For the latter, `magnification=` is the
default of the gravitational-wave magnification bias `p["s"]`,
`-(1/5) dln n / dln(SNR threshold)`, and `evolution_bias=` that of `p["be"]`;
the lensing `ell_factors` is `-ell(ell+1)`, since `s` enters the window.

`peculiar_velocity` supplies its distribution to `noise.VelocityShot`
so the velocity noise responds to the cosmology. Other noise models are `Shot`,
`Shape` and `Table`. Noise is added on the diagonal in `Cl.total`.

`cmb_lensing(z_source=1090.0)` uses this static source redshift for its single
source-plane window; galaxy shear uses the population's lensing efficiency.
There is no recombination fit or universal last-scattering cap. The model's
fixed `chi_range` is the comoving distance of the integrator's `zmin` and
`zmax` at the fiducial, and `Model` raises at construction if any window has
not vanished at `zmax` (above `1e-6` of its maximum). Windows are evaluated
only up to the traced comoving distance of `zmax` and are zero beyond it, so
inverse distances and growth are never requested beyond the horizon.

## Fixed spectrum tables

```python
native = cosmology(fiducial)
table = ct.Tabulated(native, k, pk_at_z0)


def tabulated_cosmology(p):
    return ct.Tabulated(cosmology(p), table.k, table.pk)
```

`k` is increasing in 1/Mpc and power is in Mpc cubed. The adapter interpolates
log-log, holds endpoint values outside the table and defines
`P(k,z)=P_table(k,0) D(z)^2`. The fixed table has zero cosmological derivatives;
delegated background, primordial power and growth remain differentiable.
Outside the table the spectrum is held at its endpoint values, so the table
should cover the k grids of the integrators. `Tabulated`
is the sole retained spectrum adapter; the old `pk` namespace is removed.

## Integration, spectra and derivatives

`Limber(zmax, zmin=1e-3, n_chi=2048, n_k=1024, ell_batch_size=32)` (all
keyword-only; `zmax` is required) evaluates windows on its own
fixed log-distance grid over `[chi(zmin), chi(zmax)]`. `n_k` controls its ell-independent amplitude table.
RSD and velocity use the extended-Limber Bessel stencil; FFTLog is the reference
at low multipoles, particularly for velocity.

`FFTLog(zmax, zmin=1e-3, n_chi=2048, bias=None, log_kr_offset=0, pad=0.15,
ell_batch_size=32)` projects the windows with fftloggin. Shapes, multipoles,
term structure, grids and transform plans are static. Both integrators map over
multipoles in batches and checkpoint the body for bounded reverse-mode memory.
Their protocol is
`spectra(terms, windows, transfers, pref, ells, chi_range, cosmology) -> signal`
with `zmin` and `zmax` attributes.
`FFTLog.sources(..., ell_min, transfers)` exposes projected per-term sources.

`Cl.signal` has shape `(n_ell, n_obs, n_obs)`, `Cl.noise` has shape
`(n_ell, n_obs)` and `Cl.total` adds noise on the diagonal. Select a total
spectrum with `cl["g_0", "cmb"]`.

`model.cl_slots(params)` returns one noiseless observable per term with labels
such as `g_0.rsd`. Summing slots belonging to each observable reproduces
`model.cl(params).signal`; splitting preserves `cosmo` and shared `fNL`.

`jax.jit`, `jax.jacfwd`, `jax.grad` and `jax.vmap` operate on `Model.cl`.
`ct.path_names(theta)` returns flattened parameter paths. `ct.select` and
`ct.matching` select names by globs. `ct.fisher(cl_fn, theta, covariance)` uses
forward-mode derivatives; `ct.jacobian` and `ct.fisher_from_jacobian` reuse them
across observable subsets. `GaussianCovariance` takes `{glob: value}` mappings
for `f_sky` and optional `ell_ranges`, and `(glob, glob)` pair keys for the pair
settings. Globs are `fnmatch` patterns on the labels (`"g_*"`) under one strict
rule: every observable (or unordered pair) matches **at most one** rule, and
every rule matches at least one. An exact label overlapping a glob raises rather
than overriding it, and so does a rule that matches nothing. Unmatched
observables are fine for the optional settings: `ell_ranges` defaults to every
multipole and the pair settings fall back to the field-level values. `f_sky`
alone must cover every observable (or every pair, through `pair_f_sky`).
`observables=` globs of the Fisher functions must be non-empty and each must
match a label. `ct.to_fimx` attaches parameter labels for
optional fimx postprocessing and I/O. `gaussian_loglike` supplies a fixed
fiducial Gaussian likelihood; `knox_covariance` exposes its covariance.

See [cosmology-migration.md](cosmology-migration.md) for numerical migration
comparisons and normalization changes.

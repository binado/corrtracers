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
tracers = {
    "g": [
        ct.NumberCounts(
            z,
            np.exp(-0.5 * ((z - 0.8) / 0.2) ** 2),
            terms={"density": ct.Density(), "rsd": ct.RSD(), "png": ct.PNG(2.0)},
            bias=ct.bias.Linear(1.5),
            noise=ct.noise.Shot(1e7),
        )
    ],
    "cmb": ct.CMBLensing(z_source=1090.0),
}
model = ct.Model(
    tracers, np.arange(2, 501), cosmology, ct.Limber(), fiducial, k_range=(1e-5, 1e3)
)
params = model.default_params()
cl = jax.jit(model.cl)(params)
```

The factory contract is `Mapping[str, ArrayLike] -> cosmograd.Perturbations`.
`Model.cl` calls it once, passing `params["cosmo"]` unchanged. The returned
native object goes directly to tracers, terms, bias, noise and integrators.
There is no corrtracers cosmology state or configuration wrapper.

In this example `H0` is in km/s/Mpc, `omega_m` and `omega_b` are fractional
matter and baryon densities, and `ln10as = ln(1e10 A_s)`. Native background
methods use Mpc for distances and 1/Mpc for Hubble rates. Factories may accept
other parameter bases; the forecast notebooks explicitly retain physical
baryon/CDM densities, h and `ln10As` or their saved forecast coordinates.

Both `fiducial` and keyword-only `k_range=(k_min, k_max)` are required. The
fiducial sets the fixed distance range and the cosmological defaults.
`k_range` is a trusted spectrum range in 1/Mpc supplied by the caller; corrtracers
does not inspect emulator internals or infer which backend is in use.

Defaults have the structure:

```python
{
    "cosmo": dict(fiducial),
    "fNL": 0.0,
    "tracers": {"cmb": {}, "g": [{"b": 1.5, "terms": {"png": {"bphi": 2.0}}}]},
}
```

The tracer subtree mirrors the input pytree. Observable labels follow leaf
paths, with dict keys sorted: `cmb`, `g.0`. A root tracer must be wrapped in a
container to give it a label. `Model` is static, closed over by JAX transforms,
and is not a pytree. There are no `Grids`, `Model.grids` or `n_lna` settings.

## Transfer conventions

The integrators assume **flat geometry and scale-independent growth**. Each
transfer is a product of a k factor and a redshift factor. Plain functions in
`corrtracers.transfers` implement these factors:

| Field | k factor | z factor |
| --- | --- | --- |
| Density | `T_delta(k)` | `D(z)` |
| Weyl | `-3/2 Omega_m(0) H0^2 T_delta(k)/k^2` | `(1+z) D(z)` |
| Velocity | `T_delta(k)/k` | `H(z) f(z) D(z)/(1+z)` |
| Curvature | `1` | `1` |

`density_transfer(state, k, k_range)` is
`sqrt(k^3 P_lin(k,0)/(2 pi^2 P_R(k)))`, where the backend supplies both linear
matter power and dimensionless primordial curvature power. Below `k_min`,
`T_delta/k^2` is held constant. Above `k_max`, the transfer continues as a power
law using the slope measured between `0.9 k_max` and `k_max`.
`k_factor`, `z_factor` and `transfer_factors` accept native perturbations.

`D(z)` and `f(z)` come from the selected backend's public `growth_function`
and `growth_rate`; native growth has `D(0)=1`. The background protocol provides
`comoving_distance`, `redshift_at_comoving_distance`, `hubble_parameter`,
`hubble_constant` and `matter_density_parameter`. There is no package-specific
matter-era normalization or transfer-shape wrapper.

`PNG(bphi=...)` has `Transfer.CURVATURE` and window
`(3/5) * fNL * bphi * selection`. `fNL` is passed explicitly as a keyword through
tracer and term window evaluation. The response `bphi` is independent of runtime
density bias; `ct.bias.universal_bphi(b, p=1)` initializes it as `2 delta_c (b-p)`.
Forecasts may retain a saved label such as `cosmo.fNL` in their input theta, but
their reparameterization must assign its value to runtime `params["fNL"]`.

CosmoPower is available natively via
`cosmograd.perturbations.cosmopower.CosmoPower(FlatLCDM(...))`; install the
`emulator` extra. **Its growth is valid only through z=5. CosmoPower with CMB
lensing is unsupported.** There is no fallback growth or redshift extrapolation.
High-redshift forecast notebooks use EH98 for their full source distributions.

## Tracers, selections and source planes

`NumberCounts(z, nz, terms, bias, noise=None, beam=None)` and
`WeakLensing(z, nz, ...)` normalize n(z) at construction. The selection is
`n(z(chi)) H(z(chi))`; interpolation is C1 cubic Hermite so moving-window
derivatives do not alias against coarse distance grids.

`DistanceCounts(dl, ndl, terms, bias, ...)` fixes its distribution in luminosity
distance. Its selection is `n(dl(chi)) * [(1+z) + chi H(z)]`, with
`dl=(1+z)chi`, so its footprint moves with cosmology. RSD and magnification
retain their redshift-space expressions; luminosity-distance-space distortion
terms are not implemented. Distance support includes 25% luminosity-distance
headroom at the fiducial.

`PeculiarVelocity(z, nz, ...)` supplies its distribution to `noise.VelocityShot`
so the velocity noise responds to the cosmology. Other noise models are `Shot`,
`Shape` and `Table`. Beams multiply the signal; noise is added unconvolved.

`CMBLensing(z_source=1090.0)` uses this static source redshift for its distance
support and default `Lensing` term. Custom terms can specify
`Lensing(source="cmb", z_source=...)` directly. Galaxy shear uses
`Lensing(source="galaxies")` and the population's lensing efficiency.
There is no recombination fit or universal last-scattering cap: the model's
fixed `chi_range` covers the fiducial support of all tracers. FFTLog padding
outside each tracer's support is zero; inverse distances and growth are
only evaluated on supported distances, avoiding requests beyond the horizon.

Terms are named mappings, sorted canonically. Available terms are `Density`,
`RSD`, `PNG`, `Magnification`, `Lensing` and `Velocity`. Terms specify a transfer,
Bessel derivative order, FFTLog shift, radial window and k/ell prefactors.

## Fixed spectrum tables

```python
native = cosmology(fiducial)
table = ct.Tabulated(native, k, pk_at_z0)
# Or build once, on the host:
table = ct.Tabulated.from_ccl(native, ccl_cosmology, k)


def tabulated_cosmology(p):
    return ct.Tabulated(cosmology(p), table.k, table.pk)
```

`k` is increasing in 1/Mpc and power is in Mpc cubed. The adapter interpolates
log-log, holds endpoint values outside the table and defines
`P(k,z)=P_table(k,0) D(z)^2`. The fixed table has zero cosmological derivatives;
delegated background, primordial power and growth remain differentiable.
Transfer extrapolation still uses the model's explicit trusted range. `Tabulated`
is the sole retained spectrum adapter; the old `pk` namespace is removed.

## Integration, spectra and derivatives

`Limber(n_chi=2048, n_k=1024, ell_batch_size=32)` evaluates windows on its own
fixed log-distance grid. `n_k` controls its ell-independent amplitude table.
RSD and velocity use the extended-Limber Bessel stencil; FFTLog is the reference
at low multipoles, particularly for velocity.

`FFTLog(n_chi=2048, bias=None, log_kr_offset=0, pad=0.15,
ell_batch_size=32)` projects the windows with fftloggin. Shapes, multipoles,
term structure, grids and transform plans are static. Both integrators map over
multipoles in batches and checkpoint the body for bounded reverse-mode memory.
Their protocol is
`spectra(terms, windows, ells, chi_range, state, k_range) -> signal`.
`FFTLog.sources(..., state, k_range)` exposes projected per-term sources.

`Cl.signal` has shape `(n_ell, n_obs, n_obs)`, `Cl.noise` has shape
`(n_ell, n_obs)` and `Cl.total` adds noise on the diagonal. Select a total
spectrum with `cl["g.0", "cmb"]`.

`model.cl_slots(params)` returns one noiseless observable per term with labels
such as `g.0.terms.rsd`. Summing slots belonging to each observable reproduces
`model.cl(params).signal`; splitting preserves `cosmo` and shared `fNL`.

`jax.jit`, `jax.jacfwd`, `jax.grad` and `jax.vmap` operate on `Model.cl`.
`ct.path_names(theta)` returns flattened parameter paths. `ct.select` and
`ct.matching` select names by globs. `ct.fisher(cl_fn, theta, covariance)` uses
forward-mode derivatives; `ct.jacobian` and `ct.fisher_from_jacobian` reuse them
across observable subsets. `GaussianCovariance` takes label-prefix mappings for
`f_sky` and optional `ell_ranges`. `ct.to_fimx` attaches parameter labels for
optional fimx postprocessing and I/O. `gaussian_loglike` supplies a fixed
fiducial Gaussian likelihood; `knox_covariance` exposes its covariance.

See [cosmology-migration.md](cosmology-migration.md) for numerical migration
comparisons and normalization changes.

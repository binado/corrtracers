# Native cosmograd migration validation

This breaking change replaces the corrtracers background, growth, state and
power wrappers with native cosmograd perturbations. See [jax-api.md](jax-api.md)
for the factory contract and new parameter structure.

## Matched physical fiducial

Before removing the uncommitted first-pass wrappers, spectra were recorded
using their EH98 backend with massless neutrinos, T_CMB=2.7255 K and Neff=3.044.
The new factory is explicitly:

```python
from cosmograd import EisensteinHu, FlatLCDM


def cosmology(p):
    return EisensteinHu(
        FlatLCDM(
            H0=100 * p["h"],
            omega_m=(p["omega_b"] + p["omega_cdm"]) / p["h"] ** 2,
            omega_b=p["omega_b"] / p["h"] ** 2,
            n_s=p["n_s"],
            ln10as=p["ln10As"],
        )
    )
```

Both evaluations use physical densities omega_b=0.02237, omega_cdm=0.12,
h=0.6736, n_s=0.9649 and ln(1e10 As)=3.044. The tracer has density bias 1.5,
bphi=2, and n(z) proportional to exp[-(z-0.8)^2/(2*0.2^2)] on 400 evenly
spaced nodes from z=0.001 to 2.5, normalized by `NumberCounts`. Its terms are
`Density` and `PNG`. There are no beams or noise. Both trusted k ranges are
(1e-5, 1e3) /Mpc. Limber uses n_chi=n_k=512; FFTLog uses n_chi=512 with its
default bias and padding. Calculations use JAX x64.

| Integrator | fNL | ell | Before C_ell | Native C_ell | Native/before - 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Limber | 0 | 10 | 3.6387584382e-6 | 3.6350509083e-6 | -0.101890% |
| Limber | 0 | 30 | 5.2851111289e-6 | 5.2797432799e-6 | -0.101565% |
| Limber | 0 | 100 | 2.5781919843e-6 | 2.5755826798e-6 | -0.101207% |
| FFTLog | 0 | 10 | 3.7461976795e-6 | 3.7423816960e-6 | -0.101863% |
| FFTLog | 0 | 30 | 5.2876383329e-6 | 5.2822681038e-6 | -0.101562% |
| FFTLog | 0 | 100 | 2.5768235604e-6 | 2.5742157393e-6 | -0.101203% |
| Limber | 10 | 10 | 3.9733056471e-6 | 3.9694345180e-6 | -0.097428% |
| Limber | 10 | 30 | 5.3648353535e-6 | 5.3594277430e-6 | -0.100797% |
| Limber | 10 | 100 | 2.5874259211e-6 | 2.5848120048e-6 | -0.101024% |
| FFTLog | 10 | 10 | 4.0606222651e-6 | 4.0566521050e-6 | -0.097772% |
| FFTLog | 10 | 30 | 5.3664930720e-6 | 5.3610835085e-6 | -0.100803% |
| FFTLog | 10 | 100 | 2.5860443064e-6 | 2.5834318806e-6 | -0.101020% |

The old first pass deliberately used radiation-free matter-era growth while
retaining radiation in distances and the EH98 transfer shape. Native cosmograd
instead evolves growth with its actual background, starting where matter is
most dominant. No radiation-free workaround is retained. An independent dense
LCDM growth integral gives native/old matter-era amplitude ratios of
0.99944513 at z=0, 0.99949618 at z=0.8 and 0.99951874 at z=1. The square of the
ratio near the window's peak explains the approximately 0.10% spectrum shift;
the weak redshift dependence explains its small multipole dependence.
Existing Limber/FFTLog comparison tolerances were retained.

## PNG normalization

The density-sourced expression was proportional to

`[bphi fNL selection / D_md(z)] * [3 Omega_m H0^2 / (2 k^2 T(k))] * T_delta(k) D(z)`.

For consistent matter-transfer normalization,
`T_delta(k) = (2/5) k^2 T(k) D_md(0)/(Omega_m H0^2)` and
`D(z) = D_md(z)/D_md(0)`. Everything cancels to
`(3/5) bphi fNL selection`. The new curvature transfer has unit k and redshift
factors, implementing this normalization directly without depending on the
backend's large-scale matter-transfer normalization. The first-pass EH98
normalization was already consistent with this cancellation, so no extra
order-unity PNG shift appears in the table above. Earlier inconsistent matter
normalizations or Weyl-proxy implementations need not agree.

The test suite checks this identity analytically, unit curvature factors and
nonzero fNL spectrum derivatives at zero fiducial fNL. Forecast theta may keep
`cosmo.fNL` as a saved Fisher label; reparameterizations now place its value in
runtime `params["fNL"]`.

## Backend and support changes

Active high-redshift forecasts use native EH98 because CosmoPower growth is
valid only through z=5; CosmoPower with CMB lensing is unsupported. Their
coordinate bases and saved Fisher labels are retained, but their spectra and
forecasts should be regenerated with the newly selected backend. The low-z
CosmoPower comparison remains in `euclid_g9_pyccl.py`, with the documented
trusted range (1e-5, 9.8) /Mpc supplied by the caller.

`CMBLensing(z_source=1090.0)` now sets its own source-plane distance, replacing
the recombination fit. Models cover tracer support without a universal
last-scattering cap. Tests include source redshifts 2, 1090 and 1500.
FFTLog padding can extend past the cosmological horizon. Windows now evaluate
inverse distances and growth within each tracer's support and explicitly zero
outside it; no growth extrapolation is used.

Tests cover transfer signs, units, normalization and extrapolation, fixed-table
interpolation and derivative behavior, moving selections, distance counts,
slot sums, Fisher matrices, JIT, forward and reverse differentiation, and a
small vmap evaluation. Historical v0 notebooks and scripts remain unchanged
and are excluded from active Ruff checks.

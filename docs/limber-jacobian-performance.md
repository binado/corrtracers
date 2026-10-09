# Limber Jacobian is slower than FFTLog

Context for `notebooks/euclid_bbh.py`, where `ct.jacobian` (one `jax.jit` of
`jax.jacfwd`) takes about 4x longer with `integrator = "limber"` than with
`"fftlog"`, although the Limber forward pass is faster.

## Setup

Notebook defaults, CPU, `jax_enable_x64`:

- 29 observables (galaxy and BBH bins), 34 free parameters, 1096 multipoles
  (5 to 1100), `n_chi = 2048`, `ell_batch_size = 8`.
- RSD, magnification and density terms on; PNG off.

Reproduce with:

```bash
uv run --group notebooks python scripts/profile_euclid_bbh_jacobian.py {limber|fftlog} [--trace DIR]
```

`EUCLID_BBH_LMAX` and `EUCLID_BBH_INCLUDE_RSD` shorten the run or switch RSD off.

## Measurements

Full run:

| | Limber | FFTLog |
|---|---|---|
| `Model.cl` forward pass | 2.2 s | 9.1 s |
| `jacfwd` | 205 to 300 s | 40 to 79 s |
| `jacfwd` / forward | about 90x | about 4 to 8x |

Limber's forward pass is about 4x faster than FFTLog's, but its Jacobian is
about 90x its forward pass, far more than the 34 tangents explain.

Shorter runs (lmax = 105, 101 multipoles):

| Run | Limber `jacfwd` | FFTLog `jacfwd` |
|---|---|---|
| Baseline | 15.2 s | 2.9 s |
| RSD off | 4.9 s | 2.1 s |
| RSD off, m = 0 shortcut (experiment) | 0.99 s | 2.1 s |
| RSD on, m = 0 shortcut (experiment) | 12.7 s | 2.9 s |

## Diagnosis

A `jax.profiler` trace at lmax = 45 shows one fusion, `copy_bitcast_fusion.3`,
taking 7.85 s of 8.8 s. Its output has shape `f64[87, 34, 8, 1, 2048]`
(terms x tangents x ell batch x chi nodes). It contains the gathers `w[:, i]`
and `dw[:, i]` of `hermite_cubic_interpolator`, applied to the 34-tangent
window arrays.

In `Limber.spectra`, every offset `m` goes through that interpolator, including
`m = 0`. In forward mode a gather whose operand depends on theta gets a leading
tangent axis, so XLA fuses 4 gathers per offset into one slow loop over
`(34, 87, 2048)` arrays. FFTLog sends the windows through an FFT and has no such
gather.

Evidence that the gathers are the cause: replacing the `m = 0` gather by the
reversed slice `win[:, ::-1]` cut the RSD-off Jacobian from 4.9 s to 0.99 s.
With RSD on, the `m != 0` offsets still use the gather and stay slow.

## Why `m = 0` needs no interpolation

With `k = (ell + 1/2) / chi_desc` and `nu_0 = ell + 1/2`, the lookup
`chi' = nu_0 / k` equals the node itself, so the fractional index is the
reversed node index.

## Proposed fix

1. **m = 0:** use `win[:, ::-1]` directly.
2. **m != 0, constant-shift stencil.** The grid is log-spaced, so
   `chi' = chi * nu_m / nu` is a translation in `ln chi` by
   `delta = ln(nu_m / nu) / dlnchi` nodes, the same for every node. Split
   `delta = a + s` with `a = floor(delta)`. The four Hermite weights become
   scalars per `(ell, m)`, and

   ```
   w_m[p] = h00(s) W[p+a] + h10(s) h W'[p+a] + h01(s) W[p+a+1] + h11(s) h W'[p+a+1]
   ```

   is a combination of shifted contiguous slices of zero-padded `win` and
   `dwin`.

Points to handle:

- `a` depends on ell, and `lax.map(batch_size=8)` vmaps over ell, so a
  `dynamic_slice` becomes a gather. It is one start index per (ell, row)
  fetching a contiguous block, not one index per element. If it is still slow,
  precompute the few distinct integer shifts and `select`.
- Match the current edge convention: zero outside `0 <= t <= n - 1`, cell index
  clipped to `[0, n - 2]`. Plain zero padding gives a partial value in the
  boundary cell, so mask with the same condition.
- Pad width is static and set by the largest shift, at `ell_min` and `|m| = 2`
  (roughly 70 nodes for ell = 5, `n_chi = 2048`).
- Validate against the current C_ell to near machine precision, then re-time.

## Alternatives considered

- **Evaluate windows exactly at the shifted chi per ell.** Only RSD and
  Velocity have `m != 0`, and their windows are pointwise
  (`sel (1 + z) / H(z)` for RSD). But about 4 shifted evaluations per ell over
  1096 ells is about 9M points per row. Each needs `z_of_chi` and
  `jnp.interp(z, z_grid, nz)`, which are `searchsorted` gathers whose indices
  depend on theta. Expect it to be at least as slow as the interpolation, and
  `WindowFn` evaluates every term, so it would need a per-term callback.
- **Linear interpolation.** Two gathers per offset and no `dwin`: roughly a 2x
  saving on the fusion, but the per-element gather and the blow-up remain. The
  stencil's second difference needs a table step below `delta` (about 0.0018 at
  ell = 1100), which for linear means about 40k nodes and about 1 GB of tangent
  table.
- **Refining `n_chi`.** Gather cost scales with the number of queries, so it
  makes the slow path slower.

## Reference: Euclid cloelib

`cloelib` PR [#402](https://github.com/cloe-org/cloelib/pull/402) (photometric
RSD) uses the same scheme: a tabulated `S(z) = H f n(z) / c`, shifts `m = +-2`
only, linear `searchsorted` plus `take_along_axis` interpolation on a z grid,
and the result added through `einsum` helpers. Its benchmark is a forward pass
only (about 1.1x slowdown for RSD, 100 ells, 6 bins), with no gradient timings.
Their grid is uniform in z, so they cannot use a constant shift. Only that PR
was read, not the current `main`.

## Result (constant-shift stencil, implemented)

Both steps of the proposed fix are in `Limber.spectra`
(`ct.utils.interpolate.hermite_cubic_shift`). Under the `lax.map` vmap the
`dynamic_slice` lowers to one block gather per ell
(`slice_sizes={tangents, rows, n_chi + 1}`), not one per element.
Re-timed on the same machine (`jacfwd` run time, min of 3, 1 for full runs):

| Run | Limber before | Limber after | FFTLog |
|---|---|---|---|
| lmax = 105, RSD on | 12.95 s | 1.75 s | 1.96 s |
| lmax = 105, RSD off | 3.76 s | 0.98 s | 1.46 s |
| full (lmax = 1100), `n_chi = 2048` | 167.6 s | 19.7 s | |
| full (lmax = 1100), `n_chi = 4096` | 314.9 s | 78.6 s | |

C_ell and the Jacobian agree with the previous path to <= 3e-11 of
`sqrt(C_aa C_bb)`. The largest raw differences came from the old m = 0 lookup:
its fractional index carried rounding of about 1e-13 nodes, so the mask
`0 <= t <= n - 1` sometimes zeroed a window's edge node (e.g. magnification at
chi_min).

The remaining cost grows faster than `n_chi` (lmax = 105: 0.86 s to 2.55 s with
RSD off, 1.87 s to 5.71 s with RSD on, from 2048 to 4096 nodes) even without
shifted windows, so it is not the stencil. Per ell batch the tangent sources are
about `34 x 87 x 8 x n_chi` doubles (0.8 GB at 4096), which points to memory
traffic; `ell_batch_size` is the knob to try next.

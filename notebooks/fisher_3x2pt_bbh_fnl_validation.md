# LSST 3×2pt + BBH v1 validation

Validated on 2026-11-04. The reference survey is
[arXiv:2312.16289](https://arxiv.org/pdf/2312.16289), Tables 1 and 3.
The legacy notebook and configuration were left intact. No package API changed.

## Reproduce

```sh
uv run --group notebooks pytest tests/test_lsst_bbh_notebook.py -q
uv run pytest tests/test_fisher.py tests/test_model.py tests/test_limber.py tests/test_selection.py -q
uv run ruff check notebooks/fisher_3x2pt_bbh_fnl.py tests/test_lsst_bbh_notebook.py
uv run ty check notebooks/fisher_3x2pt_bbh_fnl.py
uv run ty check
uv run --group notebooks python notebooks/fisher_3x2pt_bbh_fnl.py --config config/fisher_3x2pt_bbh_fnl_v1.toml
```

The notebook regression suite has eight cases. They cover all three setups with
and without Fisher computation, plots enabled/disabled, one Jacobian per
forecast, nonzero fiducial fNL, table densities/counts and angular conversion,
noise amplitudes, normalized windows, every pair's exact multipole mask,
independent PNG responses, central-difference cosmology/bias/PNG checks,
response degeneracy, Cholesky failure handling, output round trips, projection
convergence, and optional Limber/FFTLog count terms and damping. The existing
Fisher/model/Limber/selection subset has 107 passing cases. Ruff and ty pass.

## Numerical comparisons

A pyccl comparison uses the same emulator-derived **linear** P(k,z), the same
redshift windows and linear biases, massless neutrinos, no PNG, and Limber in
both codes. Sampled multipoles are 10, 50, 100, 300, 700; spectra are gg, BBH-BBH,
g-shear, shear-shear and BBH-shear (lens bin 3, GW bin 7, source bin 5).

| Check | Largest sampled relative difference |
|---|---:|
| corrtracers versus pyccl | 0.0137% |
| Projection nodes 1024 → 2048 | 0.00129% |
| True-redshift nodes 2048 → 4096 | 0.000108% |

Source photo-z edges end at 4, while the true-redshift grid extends to 6 with
zero-padded endpoints. A nonzero endpoint on a truncated grid caused a finite
jump when the cosmology moved interpolation queries across that endpoint;
extending/padding the grid resolved the derivative mismatch. Windows stay
fixed under differentiation.

The amplitude calibration gives A_s = 2.1617521133e-9 and sigma8 = 0.8 from the
top-hat integral over the emulator range [1e-5, 9.809947] Mpc^-1. This calibration
is applied only to the fiducial amplitude, not to cosmology perturbations.

## Production setup 3

The default TOML completed over ell = 2..783 with 34 observables and 64
parameters. Twelve NetCDF files, HDF5 spectra/windows/masks/SNR, uncertainty CSVs,
four plots and metadata are in `outputs/lsst_bbh_v1`. Matrix labels, dimensions,
symmetry and finite values were checked after reopening the exports. Plots were
visually inspected. All eight constraint matrices passed Cholesky; the full
response-containing matrices were exported without inversion.

| Survey | sigma(fNL), linear biases marginalized | sigma(fNL), linear biases fixed |
|---|---:|---:|
| gg only | 45.4096 | 26.5495 |
| LSST | 26.9953 | 18.9419 |
| GW | 4.6359 | 4.1445 |
| Joint | 3.2524 | 2.8911 |

PNG responses are fixed in every constraint above. GW-only with marginalized
biases is poorly conditioned: condition number 4.34e12, maximum absolute
F·Cov−I residual 3.71e-5. The gg-only marginalized matrix is similarly
conditioned (4.48e12, residual 2.55e-5), with a weak amplitude/bias direction
visible in its corner plot. Other residuals are below 2.1e-8. These diagnostics are
also exported in metadata; no pseudoinverse or response prior was substituted.

## Differences from the paper

This is linear flat LCDM rather than Halofit; there is no wCDM or CMB lensing.
Lens edges are inferred from tabulated centers, despite equipopulation wording
and unequal tabulated densities. Source bins use Smail quantiles. GW bins use
SFR-volume quantiles within [0,.5], [.4,1.3], [1.3,3]; the prose also describes a
high-z block beginning at 1. Table 3 overrides its conflicting prose, retaining
19 rather than 20 Setup-3 bins and all tabulated biases/densities/cuts. Gaussian
selection windows approximate convolution and the unpublished fitted Smail
windows. Table densities independently determine noise, avoiding the legacy
selection-fraction suppression. Strict GW cuts are translated to inclusive
integer ranges; LSST endpoints are used directly. Optional RSD, magnification,
localization damping and FFTLog are extensions, disabled by default. Agreement
with published Halofit forecast numbers remains a comparison target, not a
validation criterion for this linear port.

## Snakemake corner workflow

`uv run snakemake lsst_bbh --cores 2` runs the forecast followed by two
`fimx plot` overlays: gg-only versus joint, with linear biases marginalized or
fixed. All six cosmology parameters are plotted, including fNL; responses remain
fixed and unplotted linear biases are marginalized in the first overlay.
The gg selection excludes shear and reuses the same single model Jacobian.
The complete production DAG executed successfully, both PDF overlays were
rendered and visually inspected, and a subsequent dry run required no work.
An explicit runtime-source-cache path under /tmp was used for local validation
because the sandbox cannot write the default macOS Snakemake cache.

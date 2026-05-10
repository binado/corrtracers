# corrtracers

This repository hosts a code to calculate the theoretical cross-correlation of different cosmological observables, including CMB lensing, peculiar velocity fields, galaxy clustering, and binary black hole clustering. The package implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) using a modern tracer-based API with support for CAMB and CLASS cosmology backends.

## Installation

### With uv (recommended)

Install [uv](https://docs.astral.sh/uv/), then from the repository root:

```shell
uv sync
```

This creates a local `.venv`, installs the package in editable mode, and installs the default **dev** dependency group (pytest, ruff, ty, pre-commit). Optional groups:

- `uv sync --group notebooks` — notebook tooling (ipython, jupytext, pyccl, …)

### With conda

Alternative installation using conda:

```shell
conda env create -f environment.yml
```

Next, go to the root directory and install the package with `pip` in editable mode:

```shell
pip install -e .
```

## Core Functionality

### Modern Tracer API

The package provides an object-oriented tracer system with the following components:

**Tracer Classes** (in [`src/corrtracers/tracers.py`](./src/corrtracers/tracers.py)):
- `PeculiarVelocityTracer`: Radial velocity field with window function W^u(χ) = H(z) × (1+z)^{-1} × dn/dχ and CAMB's Newtonian CDM velocity transfer
- `GalaxyClusteringTracer`: Galaxy number counts with bias and optional RSD
- `BBHTracer`: Binary black hole clustering with luminosity distance conversion
- `CMBLensingTracer`: CMB lensing convergence at last scattering surface

**Cosmology Backends**:
- `CAMBCosmology`: Uses CAMB for background quantities and power spectra
- CLASS backend: Support for CLASS cosmology computations (via `src/corrtracers/classy.py`, optional dependency)

**Integration Methods**:
- **Limber approximation**: Fast, accurate for high-ℓ (in [`src/corrtracers/correlations.py`](./src/corrtracers/correlations.py))
- **FFTLog**: Exact non-Limber integration via fast Hankel transforms (in [`src/corrtracers/fftlog.py`](./src/corrtracers/fftlog.py))

### Main Analysis Script

The primary script for computing angular power spectra is:

**[`src/corrtracers/scripts/angular_power_spectra.py`](./src/corrtracers/scripts/angular_power_spectra.py)**

This script:
- Uses the modern tracer API with CAMB backend
- Computes auto and cross angular power spectra (C_ℓ) for all tracer combinations
- Supports both Limber and non-Limber (FFTLog) integration methods
- Saves results as individual `.npy` files with comprehensive metadata
- Includes BBH Gaussian damping from sky localization uncertainty

Run as:
```shell
uv run python src/corrtracers/scripts/angular_power_spectra.py config.toml
```

## Configuration

The `config.toml` file controls all aspects of the computation:

### Cosmology Section

```toml
[cosmology]
h = 0.674                    # Hubble parameter H₀ = 100h km/s/Mpc
omega_b = 0.049              # Baryon density Ω_b
omega_cdm = 0.265            # Cold dark matter density Ω_c
A_s = 2.1e-9                 # Primordial scalar amplitude
n_s = 0.96                   # Scalar spectral index
N_eff = 3.046                # Effective number of neutrinos
m_nu = 0.0                   # Sum of neutrino masses (eV)
w0 = -1.0                    # Dark energy equation of state (z=0)
wa = 0.0                     # Dark energy equation of state evolution
Omega_k = 0.0                # Spatial curvature
```

### Backend Selection

Choose one of CAMB or CLASS (or both for comparison):

```toml
[cosmology.camb]
matter_power_spectrum = "nonlinear"  # or "linear"
accuracy_boost = 1.0                  # Increase for higher precision

[cosmology.class]
matter_power_spectrum = "nonlinear"   # or "linear"
# CLASS integration via classy wrapper
```

### Surveys Section

```toml
[surveys]
enabled = ["DESI", "4HS", "LSST"]    # Surveys to process
# Each loads corresponding data from inputs/ directory
# DESI: z ≤ 0.15, sky_area = 14,000 deg²
# 4HS: z ≤ 0.15, sky_area = 17,000 deg²
# LSST: z ≤ 0.5, sky_area = 18,000 deg²
```

### Angular Power Spectra Section

```toml
[angular_power_spectra]
lmin = 2                     # Minimum multipole
lmax = 3000                  # Maximum multipole
delta_l = 1                  # Multipole step
output_dir = "./outputs"     # Results directory

# Integration method selection
backend = "ccl"              # or "camb", "fftlog"
save_cls = true              # Save power spectra
save_kernels = false         # Save tracer kernels K_ℓ(k)
save_covariance = false      # Save covariance matrices
```

### Kernel Computation Section

```toml
[kernels]
method = "fftlog"            # Integration method: "fftlog" (exact) or "quad" (quadrature)
kmin = 1e-4                  # Minimum wavenumber (1/Mpc)
kmax = 100.0                 # Maximum wavenumber (1/Mpc)
npoints = 256                # Number of k points
padding_nfolds = 2.0         # FFTLog padding (larger = more accurate, slower)
```

### Tracer Configuration

Each tracer has its own section with common parameters:

<details>
<summary>Click to expand</summary>

```toml
[tracers.galaxy_clustering]
include = true               # Enable/disable this tracer
zmin = 0.0                   # Minimum redshift
zmax = 1.0                   # Maximum redshift
npoints = 100                # Redshift grid points

# Tracer-specific parameters
bias_type = "constant"       # "constant" or "power_law"
bias_value = 1.0             # Bias value for constant model
has_rsd = false              # Include redshift space distortions

[tracers.peculiar_velocity]
include = true
zmin = 0.0
zmax = 0.3
npoints = 50
alpha = 0.5                  # Velocity measurement uncertainty

[tracers.cmb_lensing]
include = true
z_source = 1090              # Source redshift for CMB

[tracers.bbh_clustering]
include = true
bias_type = "constant"
bias_value = 1.0
sky_area_uncertainty = 1.0   # Sky localization uncertainty factor
```
</details>

### Complete Example

A full minimal config would look like:

<details>
<summary>Click to expand</summary>

```toml
[cosmology]
h = 0.674
omega_b = 0.049
omega_cdm = 0.265
A_s = 2.1e-9
n_s = 0.96

[cosmology.camb]
matter_power_spectrum = "nonlinear"

[surveys]
enabled = ["DESI"]

[angular_power_spectra]
lmin = 2
lmax = 500
backend = "limber"
output_dir = "./outputs"

[kernels]
method = "fftlog"

[tracers.galaxy_clustering]
include = true
bias_type = "constant"
bias_value = 1.0
```
</details>

Run with: `uv run python src/corrtracers/scripts/angular_power_spectra.py config.toml`

## Notebooks

The repository includes multiple Jupyter notebooks for analysis and exploration:

### Main notebook

[`notebooks/angular_power_spectra_camb.ipynb`](./notebooks/angular_power_spectra_camb.ipynb)


## Testing

The package includes a pytest test suite. Run tests using:

```shell
uv run pytest
```

Or run specific test files:

```shell
uv run pytest tests/test_surveys.py
```

## Future Work

- Add GWTC-4.0 gravitational wave event data
- Add XG detector forecasts
- Add Fisher Matrix forecasting

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. Journal of Cosmology and Astroparticle Physics, 2023(05), 002.

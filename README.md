# corrtracers

This repository hosts a code to calculate the theoretical cross-correlation of different cosmological observables, including CMB lensing, peculiar velocity fields, galaxy clustering, and binary black hole clustering. The package implements the calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) using a modern tracer-based API with support for both PyCC and CAMB cosmology backends.

## Installation

### With conda

Clone the repository locally and install a new conda environment with

```shell
conda env create -f environment.yml
```

Next, go to the root directory and install the package with `pip`:

```
python -m pip install .
```

### With pixi

If you have the `pixi` package manager installed, you may install the package with

```shell
pixi install
```

## Core Functionality

### Modern Tracer API

The package provides an object-oriented tracer system with the following components:

**Tracer Classes** (in [`src/corrtracers/tracers.py`](./src/corrtracers/tracers.py)):
- `PeculiarVelocityTracer`: Radial velocity field with window function W^u(χ) = H(z) × f(z) × (1+z)^{-1} × dn/dχ
- `GalaxyClusteringTracer`: Galaxy number counts with bias and optional RSD
- `BBHTracer`: Binary black hole clustering with luminosity distance conversion
- `CMBLensingTracer`: CMB lensing convergence at last scattering surface

**Cosmology Backends**:
- `CAMBCosmology`: Uses CAMB for background quantities and power spectra
- `CCLCosmology`: Uses PyCC for cosmological computations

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
python src/corrtracers/scripts/angular_power_spectra.py config.toml
```

Configuration options in `config.toml`:
- Cosmology parameters (h, Ω_b, Ω_c, A_s, n_s, etc.)
- Integration methods: `["fftlog", "limber"]` or either one
- Tracer-specific parameters (bias, redshift ranges, sky areas)
- Output options (save kernels, save window functions)

### Legacy CCL Script

**`compute_angular_power_spectra`** (installed command)

The original CCL-based script is still available for backward compatibility:
- Uses `pyccl.angular_cl()` with FKEM non-Limber integration
- Configured via `config.toml` with `backend = "ccl"`
- Outputs to HDF5 format

Run as:
```shell
compute_angular_power_spectra config.toml
```

## Notebooks

### Primary Analysis Notebook

**[`notebooks/angular_power_spectra_camb.ipynb`](./notebooks/angular_power_spectra_camb.ipynb)**

This comprehensive notebook demonstrates the complete analysis pipeline using the modern tracer API:

- **Setup**: CAMB cosmology initialization with configurable parameters
- **Tracer Creation**: Object-oriented tracer instances for all observables (u, g, b, k)
- **Survey Integration**: Multi-survey analysis (DESI, 4HS, LSST) with proper sky areas
- **Kernel Computation**: FFTLog-based kernel calculation and visualization
- **Power Spectra**: Both Limber and non-Limber C_ℓ computations with comparisons
- **BBH Damping**: Gaussian beam effects from gravitational wave localization uncertainty
- **Visualization**: Publication-quality plots of kernels, window functions, and power spectra

This notebook mirrors the functionality of [`src/corrtracers/scripts/angular_power_spectra.py`](./src/corrtracers/scripts/angular_power_spectra.py) and serves as both a tutorial and validation tool.

### Legacy Notebooks

- **[`notebooks/CMBxPV.ipynb`](./notebooks/CMBxPV.ipynb)**: Original PyCC implementation reproducing [Giani et al. 2023](https://arxiv.org/abs/2301.08381)
- **[`notebooks/CAMB.ipynb`](./notebooks/CAMB.ipynb)**: Early CAMB integration experiments and FFTLog validation


## Future Work

- Implement variable bias models (b(z) = 0.9-2.1 range)
- Integrate GWTC-4.0 gravitational wave event data
- Add noise power spectra for realistic signal-to-noise calculations
- Compute cumulative SNR for different tracer combinations
- Test high number density BBH scenarios
- Validate CMB lensing power spectra against Planck/SPT data

## Acknowledgements

Giani, L., Howlett, C., Ruggeri, R., Bianchini, F., Said, K., & Davis, T. M. (2023). Cross-correlating radial peculiar velocities and CMB lensing convergence. Journal of Cosmology and Astroparticle Physics, 2023(05), 002.

# corrtracers

This file provides comprehensive guidance for AI coding agents working with the corrtracers repository. This is a cosmological analysis package that computes theoretical cross-correlations between different observables including CMB lensing, galaxy clustering, peculiar velocity fields, and binary black hole clustering.

## Project Overview

**corrtracers** implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) using modern tracer-based APIs. The package supports multiple cosmology backends (CAMB, CLASS) and integration methods (Limber approximation, FFTLog for exact non-Limber integration).

### Key Features
- **Multi-tracer support**: Peculiar velocity (u), galaxy clustering (g), binary black holes (b), CMB lensing (k)
- **Dual cosmology backends**: CAMB and CLASS (Cosmic Linear Anisotropy Solving System)
- **Advanced integration**: Both Limber approximation and exact FFTLog-based non-Limber integration
- **Survey integration**: DESI, 4HS, LSST, and custom surveys with proper sky area and redshift cuts
- **Observable architecture**: Modern Observable-based system for modular computations
- **Primordial non-Gaussianity (PNG)**: Scale-dependent bias support via Dalal et al. 2008 formulation
- **Publication-ready outputs**: Power spectra, kernels, covariance, and visualization plots

## Technology Stack

### Core Dependencies
- **numpy**: Numerical computations and array operations
- **pandas**: Data handling and I/O operations
- **matplotlib**: Plotting and visualization
- **tomli**: TOML configuration file parsing
- **fftloggin**: FFTLog implementation for spherical Bessel transforms
- **h5py**: HDF5 file format support
- **numba**: JIT compilation for performance

### Development Dependencies
- **ruff**: Fast Python linter and formatter
- **pre-commit**: Git hooks for code quality
- **jupytext**: Notebook source/pair synchronization
- **pyrefly**: Type checking and analysis
- **pytest**: Test framework (test suite now implemented)

### Optional Dependencies
- **classy**: CLASS Python wrapper for third cosmology backend (enabled via `[tool.pixi.environments]` configuration)

### Package Management
The project uses **pixi** as the primary package manager with conda-forge channels. Alternative conda installation is supported via `environment.yml`.

**Important**: All Python scripts should be run in the pixi runtime using `pixi run <command>` to ensure proper dependency isolation and environment configuration.

## Project Structure

```
src/corrtracers/
├── __init__.py              # Package initialization
├── tracers.py               # Core tracer classes (PeculiarVelocity, GalaxyClustering, BBH, CMBLensing)
├── observables.py           # Observable classes for modular computations (GalaxyClustering, CMBLensing, etc.)
├── cosmology/               # Cosmology backend abstraction (CAMB/CLASS)
│   ├── __init__.py          # Re-exports all cosmology classes
│   ├── base.py              # BaseCosmology ABC and TransferFunction enum
│   ├── camb.py              # CAMB backend (CAMBQuantities, CAMBCosmology)
│   └── classy.py            # CLASS backend (CLASSQuantities, CLASSCosmology)
├── constants.py             # Physical constants
├── correlations.py          # Angular power spectrum computation utilities
├── covariance.py            # Covariance computation functions (auto and cross)
├── fftlog.py                # FFTLog integration for exact non-Limber calculations
├── config.py                # Configuration file handling
├── kernel.py                # Kernel computation utilities
├── bias.py                  # Bias model implementations
├── io.py                    # Input/output utilities
├── params.py                # Cosmological parameter dataclass (single source of truth)
├── utils.py                 # General utility functions
├── surveys/
│   ├── __init__.py          # Survey package initialization
│   ├── base.py              # Abstract Survey base class
│   ├── cmb.py               # CMB lensing survey with noise spectrum
│   ├── gw.py                # Gravitational wave survey implementation
│   └── number_counts.py    # Number counts survey (galaxies, peculiar velocities)
└── scripts/
    ├── __init__.py
    ├── angular_power_spectra.py      # Modern tracer API script
    └── plotting/
        ├── __init__.py
        ├── plot_angular_power_spectra.py # Angular power spectra plotting
        ├── plot_cls.py               # Power spectra plotting
        ├── plot_dndz.py              # Redshift distribution plotting
        └── plot_results.py           # Results plotting

inputs/                      # Survey data files
├── DESI_PV_fa_nbar_fine.dat
├── 4HS_nbar_pv_all.dat
├── Lightcone_SN-Optical_Lagos12Mill1_simulator_field1_1_nbar_vel_Jlt19p0_new.dat
├── SDSS_nbar_coarse.dat
├── gwtc-distance-pdf.dat    # Gravitational wave event data
└── nlkk_*.dat               # CMB lensing noise files (S4, MV, etc.)

tests/                       # Pytest test suite
├── conftest.py              # Shared pytest fixtures
├── test_angular_power_spectra.py
├── test_cosmology.py
├── test_number_counts.py
├── test_observable.py
└── test_surveys.py

.github/workflows/
└── test-angular-spectra.yml  # CI/CD pipeline (pixi and conda tests)

notebooks/                   # Jupyter analysis notebooks
├── angular_power_spectra_camb.ipynb  # Main analysis notebook
├── CAMB.ipynb               # CAMB integration experiments
└── analysis_cls.ipynb       # Additional analysis

outputs_refactor/            # Computation results (refactored)
outputs_test/                # Test outputs
```

## Architecture

### Core Computation Pipeline
1. **Configuration** (`config.toml`) → Define cosmology, surveys, integration parameters
2. **Survey Loading** (`surveys/`) → Load n(z) data with sky area normalization (modular survey classes)
3. **Cosmology Setup** (`cosmology.py`) → Initialize CAMB/CLASS cosmology objects
4. **Observable Creation** (`observables.py`) → Create observable instances with kernels
5. **Kernel Computation** (`kernel.py`, `fftlog.py`) → Compute radial kernels
6. **Power Spectra** (`correlations.py`) → Compute C_ℓ via Limber or FFTLog
7. **Covariance** (`covariance.py`) → Compute auto/cross covariance matrices
8. **Output** → NPY files with metadata, plots, analysis results

### Tracer Architecture
The package uses an object-oriented tracer system with base `Tracer` class and specific implementations:

- **PeculiarVelocityTracer**: Radial velocity field with W^u(χ) = H(z) × f(z) × (1+z)^{-1} × dn/dχ
- **GalaxyClusteringTracer**: Galaxy number counts with bias and optional RSD
- **BBHTracer**: Binary black hole clustering with luminosity distance conversion
- **CMBLensingTracer**: CMB lensing convergence at last scattering surface

### Integration Methods
- **Limber Approximation**: Fast, accurate for high-ℓ, implemented in `correlations.py`
- **FFTLog Integration**: Exact non-Limber using fast Hankel transforms, implemented in `fftlog.py`

### Cosmological Parameters
- **`CosmologyParams`** (`params.py`): Single-source-of-truth dataclass for cosmological parameters
- Supports both fractional densities (Omega_X) and physical densities (Omega_X_h2)
- Factory methods: `from_dict()`, `from_config()` for easy creation from various sources
- Serialization: `to_dict()` for saving/serializing
- Backend conversion: `to_camb_params()`, `to_class_params()` for backend-specific formats
- Fisher matrix support: `perturb()` method for parameter variations
- Usage: `CAMBCosmology.from_params(cosmology_params, ...)` or `CLASSCosmology.from_params(cosmology_params, ...)`

## Development Commands

**All Python scripts should be run in the pixi runtime using `pixi run <command>` to ensure proper dependency isolation and environment configuration.**

### Installation
```bash
# Using pixi (recommended)
pixi install

# Using conda
conda env create -f environment.yml
python -m pip install .
```

### Main Analysis Scripts
```bash
# Compute angular power spectra (pixi runtime)
pixi run python src/corrtracers/scripts/angular_power_spectra.py config.toml
```

### Code Quality
```bash
# Run all pre-commit hooks (ruff, notebook sync, commitizen)
pixi run pre-commit run --all-files

# Manual ruff usage
pixi run ruff check --fix
pixi run ruff format
```

### Testing
```bash
# Run all tests (pixi)
pixi run test

# Run specific test file
pixi run pytest tests/test_surveys.py
```

## Configuration System

The `config.toml` file controls all computation aspects:

### Cosmology Parameters
- **Basic**: h, Ω_c h², Ω_b h², A_s, n_s, N_eff, m_nu
- **Dark Energy**: w0, wa, Ω_k
- **Backend**: transfer_function, matter_power_spectrum

### Survey Settings
- **Enabled Surveys**: DESI, 4HS, LSST
- **Redshift Cuts**: DESI/4HS (z≤0.15), LSST (z≤0.5)
- **Sky Areas**: DESI (14,000 deg²), 4HS (17,000 deg²), LSST (18,000 deg²)

### Integration Parameters
- **ℓ Range**: lmin, lmax, delta_l
- **Limber Settings**: l_limber (auto or specific value)
- **FFTLog**: kmin, kmax, npoints, padding_nfolds
- **Grid Resolution**: npoints for various integrations

### Tracer-specific Settings
- **Bias Models**: constant or power_law with parameters
- **BBH Settings**: n_events, sky_area_uncertainty, confidence_area_min
- **Redshift Grids**: zmin, zmax, z_spacing, npoints

## Data Processing

### Survey Data Loading
- **File Mapping**: Surveys map to specific `.dat` files in `inputs/` directory
- **Unit Conversions**: n̄(z) converted from (h/Mpc)³ to proper units (factor 0.7³/1e6)
- **Redshift Cuts**: Applied during loading based on survey specifications
- **Volume Normalization**: Uses sky areas and comoving volume elements

### Output Formats
- **Modern API**: Individual `.npy` files with comprehensive metadata
- **Plots**: PDF format with publication-quality settings
- **Configuration**: Copy of config file saved with results

## Key Computed Quantities

### Angular Power Spectra
- **Auto-correlations**: C_ℓ^uu, C_ℓ^gg, C_ℓ^bb, C_ℓ^κκ
- **Cross-correlations**: C_ℓ^ug, C_ℓ^uκ, C_ℓ^gκ, C_ℓ^bg, C_ℓ^bu, C_ℓ^bκ
- **Methods**: Both Limber and exact FFTLog results

### Kernels and Window Functions
- **Radial Kernels**: W(χ) for each tracer type
- **Transfer Functions**: T(k) for different observables
- **Window Functions**: Survey-specific selection functions

## Development Practices

### Code Style
- **Formatter**: ruff with default settings
- **Line Length**: Standard Python conventions
- **Type Hints**: Used throughout for clarity
- **Documentation**: Comprehensive docstrings

### Git Workflow
- **Commit Messages**: Enforced via commitizen hooks
- **Pre-commit**: Automated code quality checks
- **CI/CD**: GitHub Actions pipeline testing with pixi and conda environments
- **Branch Protection**: Standard GitHub practices

### Notebook Management
- **Cleaning**: Jupytext sync keeps `py:percent` notebooks and paired `.ipynb` files aligned
- **Version Control**: Notebooks tracked with cleaned outputs
- **Documentation**: Primary analysis in `angular_power_spectra_camb.ipynb`

## Current Limitations & Future Work

### Missing Components
- **Documentation**: No Sphinx/mkdocs documentation site
- **Package Distribution**: Not published to PyPI/conda-forge

### Performance Considerations
- **Multiprocessing**: Supported in some scripts but not optimized
- **Memory Usage**: Large arrays for high-resolution grids
- **Integration Speed**: FFTLog slower than Limber for high-ℓ

### Planned Improvements
- Variable bias models (b(z) = 0.9-2.1 range)
- GWTC-4.0 gravitational wave event integration
- Noise power spectra for realistic SNR calculations
- Cumulative SNR computations for tracer combinations

## Common Issues & Solutions

### Installation Problems
- **pixi not found**: Install via cargo or conda-forge
- **CAMB issues**: May need separate CAMB installation

### Runtime Errors
- **Memory limits**: Reduce grid resolution or use Limber approximation
- **Integration failures**: Check chi/k grid ranges and resolution
- **Survey data missing**: Verify files in `inputs/` directory

### Configuration Issues
- **Invalid parameters**: Check cosmology parameter ranges
- **Survey conflicts**: Ensure compatible redshift ranges
- **Output paths**: Verify write permissions for output directories

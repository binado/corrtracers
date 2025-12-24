# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**corrtracers** implements theoretical cross-correlation calculations between different cosmological observables—including CMB lensing, peculiar velocity fields, galaxy clustering, and binary black hole clustering—using modern tracer-based APIs. The package reproduces results from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) with support for multiple cosmology backends (CAMB, CLASS) and advanced integration methods (Limber approximation, FFTLog for exact non-Limber integration).

## Development Setup

### Installation

**Using pixi (recommended):**
```bash
pixi install
```

**Using conda:**
```bash
conda env create -f environment.yml
python -m pip install .
```

**Important**: All Python scripts must be run in the pixi runtime using `pixi run <command>` to ensure proper dependency isolation and environment configuration.

### Code Quality Tools

```bash
# Run all pre-commit hooks (ruff, nb-clean, commitizen)
pixi run pre-commit run --all-files

# Manual ruff usage
pixi run ruff check --fix
pixi run ruff format
```

## Core Commands

### Main Analysis Scripts

```bash
# Compute angular power spectra (Cl) for all tracer combinations
pixi run python src/corrtracers/scripts/angular_power_spectra.py config.toml

# Plot redshift distributions
pixi run python src/corrtracers/scripts/plotting/plot_dndz.py config.toml

# Plot angular power spectra results
pixi run python src/corrtracers/scripts/plotting/plot_angular_power_spectra.py results.npz
```

### Testing

```bash
# Run all tests (pytest)
pixi run test

# Run specific test file
pixi run pytest tests/test_surveys.py -v
```

## Architecture Overview

### Core Computation Pipeline

The analysis is driven by a TOML configuration file (`config.toml`). The main computation flow is:

1. **Configuration Loading** → `Config.from_cli()` reads TOML and provides nested dict-like access with dot notation (e.g., `config["cosmology.h"]`)
2. **Cosmology Setup** → Initialize CAMB or CLASS backend via unified `BaseCosmology` interface (CCLCosmology, CAMBCosmology, CLASSCosmology)
3. **Survey Data Loading** → Modular survey classes (`NumberCountsSurvey`, `CMBSurvey`, `GWSurvey`) load n(z) from `inputs/` directory
4. **Observable Creation** → Tracer classes (PeculiarVelocityTracer, GalaxyClusteringTracer, etc.) with window functions W(χ)
5. **Kernel Computation** → FFTLog-based (`fftlog.py`) or direct integration for K_ℓ(k) calculations
6. **Power Spectra** → Limber approximation or exact FFTLog integration via `correlations.py`
7. **Covariance** → Auto/cross-covariance matrices via `covariance.py`
8. **Output** → NPY files with comprehensive metadata and configuration

### Key Modules

**`tracers.py`** - Object-oriented tracer classes with base `Tracer` ABC:
- **`PeculiarVelocityTracer`**: Radial velocity kernel W^u(χ) = H(z) × f(z) × (1+z)^{-1} × dn/dχ with derivative spherical Bessel functions (see Eq. 3.8-3.9 of Giani et al. 2023)
- **`GalaxyClusteringTracer`**: Standard galaxy clustering with bias b(z) × dn/dχ and optional RSD
- **`BBHClusteringTracer`**: Binary black hole clustering with dn/dL → dn/dz conversion and sky localization damping
- **`CMBLensingTracer`**: CMB lensing convergence at z_source (~1100)
- Each tracer implements `window_function(chi)` → W(χ) and `shot_noise()` methods

**`observables.py`** - Modular observable-based computation system:
- Modern API for flexible observable definitions and combinations
- Enables modular computations independent of survey/backend choice

**`cosmology/`** - Unified cosmology backend abstraction (package):
- **`base.py`**: **`BaseCosmology`** ABC with common interface (`comoving_radial_distance()`, `luminosity_distance()`, `hubble_parameter()`), **`TransferFunction`** enum
- **`camb.py`**: **`CAMBCosmology`** wraps CAMB results, **`CAMBQuantities`** for CAMB-specific computations
- **`classy.py`**: **`CLASSCosmology`** wraps CLASS results, **`CLASSQuantities`** for CLASS-specific computations
- All backends have `params` property returning `CosmologyParams` dataclass (single source of truth)
- Factory methods: `from_params()` accepts `CosmologyParams` for backend-independent setup

**`params.py`** - Cosmological parameter dataclass:
- Single-source-of-truth `CosmologyParams` class for type-safe parameter handling
- Supports both fractional densities (Omega_X) and physical densities (Omega_X_h2)
- Factory methods: `from_dict()`, `from_config()`
- Serialization: `to_dict()`
- Backend conversion: `to_camb_params()`, `to_class_params()`
- Fisher matrix support: `perturb()` method for parameter variations

**`surveys/`** - Modular survey package:
- **`base.py`**: Abstract `Survey` base class
- **`number_counts.py`**: `NumberCountsSurvey` for galaxies and peculiar velocities (DESI, 4HS, LSST, SDSS)
- **`gw.py`**: `GWSurvey` for binary black holes (GWTC)
- **`cmb.py`**: `CMBSurvey` for CMB lensing with noise spectra
- Handles redshift cuts, unit conversions, sky areas, volume normalization

**`kernel.py`** - Kernel computation utilities:
- Computes tracer kernels K_ℓ(k) by integrating W(χ) × T(k,a) × j_ℓ(kχ)
- Supports both FFTLog and direct integration backends

**`fftlog.py`** - FFTLog-based fast Hankel transforms:
- **`create_fftlog_and_grid()`**: Sets up FFTLog instance with geometric spacing, handles derivatives
- **`radial_integral()`**: Computes ∫ W(χ) j_ℓ(kχ) dχ using FFTLog with cubic spline interpolation
- 10-100x speedup vs direct integration for large grids

**`correlations.py`** - Angular power spectrum computation:
- **`compute_cls_limber()`**: Limber approximation C^{ij}_ℓ = ∫ dχ W^i(χ) W^j(χ) P_m(z(χ), k=(ℓ+0.5)/χ)
- **`compute_cls()`**: Exact FFTLog integration C^{ij}_ℓ = (2/π) ∫ K^i_ℓ(k) K^j_ℓ(k) P_m(k) k² dk

**`covariance.py`** - Covariance matrix computations:
- Auto-covariance and cross-covariance calculations
- Supports multiple observable combinations

**`bias.py`** - Galaxy/BBH bias models:
- `get_bias()`: Returns bias as function of redshift
- Supports "constant" (b(z) = const) and "power_law" (b(z) = const × (1+z)^exponent)
- Primordial non-Gaussianity (PNG) support via scale-dependent bias (Dalal et al. 2008)

**`constants.py`** - Physical constants:
- Unified access to cosmological and physical constants

**`config.py`** - Configuration management:
- `Config` class provides dot-notation access to nested TOML structure
- `Config.from_cli()` parses command-line arguments and loads TOML file
- `Config.to_json()` serializes config for output metadata

**`params.py`** - Cosmological parameter dataclass:
- Single-source-of-truth `CosmologyParams` class for type-safe parameter handling
- Supports both fractional densities (Omega_X) and physical densities (Omega_X_h2)
- Factory methods: `from_dict()`, `from_config()`
- Serialization: `to_dict()`
- Backend conversion: `to_camb_params()`, `to_class_params()`
- Fisher matrix support: `perturb()` method for parameter variations

**`io.py`** - I/O utilities:
- NPY format output with metadata
- Configuration embedding for reproducibility

**`camb.py`** - CAMB backend:
- `CAMBQuantities` class wrapping CAMB computations
- Background quantities, matter power spectra (linear/nonlinear)
- CMB source redshift extraction

**`classy.py`** - CLASS backend:
- CLASS Boltzmann solver integration via classy wrapper
- Provides alternative to CAMB for power spectrum calculations

**`utils.py`** - General utilities:
- Common helper functions and convenience methods

### Script Structure

**`scripts/angular_power_spectra.py`** - Modern API for angular power spectra:
- Creates tracer instances and observable combinations
- Supports multiple backends: CCL (default), CAMB, or custom FFTLog integration
- Computes both Limber and exact non-Limber C_ℓ
- Saves NPY output with comprehensive metadata
- Optional kernel storage for validation/debugging

**`scripts/plotting/`** - Visualization modules:
- **`plot_angular_power_spectra.py`**: Plot C_ℓ vs ℓ with multiple tracer combinations
- **`plot_cls.py`**: Power spectra visualization
- **`plot_dndz.py`**: Redshift distribution plots (reproduces Fig. 3 of Giani et al. 2023)
- **`plot_results.py`**: Results analysis and comparison plots

### Configuration System

The `config.toml` file has these main sections:

**`[cosmology]`**: ΛCDM parameters
- Basic: `h`, `omega_b`, `omega_cdm` (or `Omega_b_h2`, `Omega_cdm_h2` for physical densities)
- Primordial: `A_s`, `n_s`, `N_eff`, `m_nu`
- Dark energy: `w0`, `wa`, `Omega_k`

**`[cosmology.camb]`** / **`[cosmology.class]`**: Backend-specific settings
- `matter_power_spectrum`: "linear" or "nonlinear"
- `accuracy_boost`: Resolution parameter
- Transfer function and power spectrum method selection

**`[angular_power_spectra]`**: Computation settings
- `lmin`, `lmax`, `delta_l`: Multipole range
- `output_dir`: Results location
- `backend`: "ccl", "camb", or "fftlog" for integration method

**`[kernels]`**: Kernel computation grid
- `kmin`, `kmax`, `npoints`: Wavenumber sampling
- `method`: "fftlog" or "quad" for integration
- `padding_nfolds`: FFTLog padding configuration

**`[tracers.{tracer_name}]`**: Per-tracer configuration
- `include`: Boolean to enable/disable
- `zmin`, `zmax`, `npoints`: Redshift grid
- `bias_type`: "constant" or "power_law" with parameters
- Tracer-specific (has_rsd for galaxies, z_source for CMB lensing, sky_area_uncertainty for BBH)

**`[surveys]`**: List of surveys to process
- Examples: ["DESI", "4HS", "LSST"]
- Each survey loads corresponding data from `inputs/` directory

### Data Flow

```
config.toml
    ↓
Config.from_cli() → nested dict-like access
    ↓
BaseCosmology factory (CAMB/CLASS/CCL)
    ↓
Survey subclasses → (sky_area, DataFrame[z, nz])
    ↓
Tracer instances → window_function() + shot_noise()
    ↓
kernel.py → K_ℓ(k) via FFTLog or direct integration
    ↓
correlations.py → C_ℓ (Limber or FFTLog exact)
    ↓
covariance.py → Cov(C_ℓ^{ij}, C_ℓ'^{kl})
    ↓
results.npz with metadata
```

### Important Implementation Details

**Tracer labels:**
- `k`: CMB lensing convergence (survey-independent)
- `u`: Peculiar velocity field (survey-dependent)
- `g`: Galaxy clustering (survey-dependent)
- `b`: Binary black hole clustering (survey-independent)

**Window functions and kernels:**
- Each tracer defines `window_function(chi) → W(χ)` independent of k
- Tracer kernels K_ℓ(k) computed via FFTLog: ∫ W(χ) j_ℓ(kχ) dχ or K'_ℓ(k) with derivatives
- Peculiar velocity uses derivative spherical Bessel j'_ℓ(kχ) for proper radial velocity projection
- Standard tracers use regular j_ℓ(kχ)

**Integration methods:**
- **Limber approximation**: Fast, accurate for high-ℓ (ℓ > 100), flat-sky assumption
  - Formula: C^{ij}_ℓ = ∫ dχ W^i(χ) W^j(χ) P_m(k=(ℓ+0.5)/χ, z(χ))
  - Implemented in `correlations.py`
- **FFTLog exact**: Slower but exact for all ℓ, uses pre-computed kernels
  - Formula: C^{ij}_ℓ = (2/π) ∫ K^i_ℓ(k) K^j_ℓ(k) P_m(k) k² dk
  - 10-100x faster than naive numerical integration

**BBH damping factor:**
- Accounts for sky localization uncertainty from gravitational wave events
- Formula: exp(-ℓ(ℓ+1) / ℓ_dampen²) where ℓ_dampen = √(4π / ΔΩ)
- Applied to all BBH auto/cross correlations via tracer window function

**Output format:**
- NPY files with `.npy` extension (binary NumPy arrays)
- Metadata stored as JSON in output directory alongside results
- Configuration automatically saved for reproducibility
- Kernels optionally saved for validation/debugging

## Common Development Patterns

### Adding a new tracer type

1. Create tracer class in `tracers.py` inheriting from `Tracer` ABC
2. Implement `window_function(chi: np.ndarray) → np.ndarray` and `shot_noise() → float`
3. Add configuration section in `config.toml` under `[tracers.new_tracer]`
4. Register tracer in script via factory pattern or direct instantiation
5. If survey-dependent, create corresponding `Survey` subclass in `surveys/` package

### Adding a new survey

1. Create survey data file in `inputs/` directory or define path constant
2. Create survey loader class inheriting from `Survey` base class in `surveys/`
3. Implement `load()` method returning (sky_area, DataFrame with z, nz columns)
4. Add survey name to `[surveys]` section in `config.toml`
5. Update survey registry if using factory pattern

### Modifying integration settings

- For FFTLog: Adjust `kmin`, `kmax`, `npoints`, `padding_nfolds` in `[kernels]`
- For Limber vs FFTLog: Change `backend` in `[angular_power_spectra]` or use `method` in `[kernels]`
- For accuracy: Increase grid resolution (`npoints`) or reduce padding ratios

### Working with configuration

```python
from corrtracers.config import Config

# Load from TOML
config = Config.from_cli("config.toml")

# Nested access with dot notation
h = config["cosmology.h"]
lmin = config["angular_power_spectra.lmin"]

# Safe access with defaults
output_dir = config.get("output_dir", "./outputs")

# Get entire section
cosmo_params = config.get("cosmology")  # Returns dict-like object
```

### Reading output files

```python
import numpy as np
import json

# Load power spectra
cls = np.load("results/cls_uk_desi.npy")  # Shape (n_ell,)
ells = np.load("results/ells.npy")

# Load metadata
with open("results/metadata.json", "r") as f:
    metadata = json.load(f)
    config = metadata["config"]
    timestamp = metadata["timestamp"]

# Load kernels (if saved)
kernel_u = np.load("results/kernel_u_k.npy")  # Shape (n_ell, n_k)
```

### Creating custom observables

```python
from corrtracers.observables import Observable
from corrtracers.tracers import PeculiarVelocityTracer, GalaxyClusteringTracer

# Create tracer instances
tracer_u = PeculiarVelocityTracer(cosmology, z_grid, nz_data)
tracer_g = GalaxyClusteringTracer(cosmology, z_grid, nz_data, bias_type="constant")

# Create observable combining tracers
obs = Observable(tracer1=tracer_u, tracer2=tracer_g, label="u×g")

# Compute kernels and power spectra
kernels = obs.get_kernels(k_grid, ell_grid)
cls = obs.get_cls(cosmology.power_spectrum, ell_range=(2, 3000))
```

## Modern API Design Recommendations

For future refactoring, consider these patterns to improve usability and maintainability:

### 1. Lazy Evaluation with Cached Properties

Replace eager computation in `__init__` with `@cached_property` decorators:

```python
from functools import cached_property

class CLASSQuantities:
    def __init__(self, cosmology_params: dict, compute_config: dict):
        """Minimal initialization - store params only."""
        self.cosmology_params = cosmology_params
        self.compute_config = compute_config
        self._cosmo = None

    @cached_property
    def derived_params(self) -> dict:
        """Computed only when first accessed."""
        return {"H0": self.cosmo.h() * 100, ...}
```

**Benefits**: Only computes what's needed, reduces initialization overhead, clearer dependency graph.

### 2. Simple Callable Methods Instead of Interpolators

Replace scipy interpolator objects with direct callable methods:

```python
def power_spectrum(self, k: ArrayLike, z: ArrayLike, *, nonlinear: bool = False) -> np.ndarray:
    """Evaluate P(k,z) at arbitrary points with automatic broadcasting."""
    k, z = np.atleast_1d(k), np.atleast_1d(z)
    method = self.cosmo.pk if nonlinear else self.cosmo.pk_lin
    return np.vectorize(method)(k[:, None], z[None, :]).squeeze()

# Simpler interface
pk_lin = quantities.power_spectrum(k_array, z_array, nonlinear=False)
```

**Benefits**: No need to understand interpolator APIs, works at any k/z, natural broadcasting.

### 3. Context Managers for Resource Cleanup

Use context managers to ensure proper cleanup:

```python
class CLASSQuantities:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._cosmo is not None:
            self._cosmo.struct_cleanup()
            self._cosmo.empty()
        return False

# Usage
with CLASSQuantities.from_config(config) as cls:
    pk = cls.power_spectrum(k_array, z_array)
# Automatic cleanup
```

**Benefits**: Prevents memory leaks, explicit resource management, Pythonic.

### 4. Dataclasses for Type Safety

Separate configuration from computation with validated dataclasses:

```python
from dataclasses import dataclass

@dataclass
class CosmologyParams:
    """Type-safe cosmology parameters."""
    h: float
    omega_b: float
    omega_cdm: float
    A_s: float
    n_s: float
    N_eff: float = 3.046

    @classmethod
    def from_config(cls, config: Config) -> "CosmologyParams":
        return cls(h=config["cosmology.h"], ...)

    def validate(self):
        if not 0.4 < self.h < 1.0:
            raise ValueError(f"h={self.h} outside physical range")

@dataclass
class ComputeOptions:
    """Computation settings."""
    z_max: float = 10.0
    k_max: float = 10.0
    nonlinear: bool = True
    accuracy_boost: float = 1.0
```

**Benefits**: IDE autocomplete, type checking, clear separation, validation at creation.

### 5. Builder Pattern for Complex Setup

Provide fluent interface for configuration:

```python
class CLASSBuilder:
    def with_cosmology(self, **kwargs) -> "CLASSBuilder":
        self._params.update(kwargs)
        return self

    def with_nonlinear(self, enabled: bool = True) -> "CLASSBuilder":
        self._options["non linear"] = "halofit" if enabled else None
        return self

    def build(self) -> CLASSQuantities:
        return CLASSQuantities(self._params, self._options)

# Usage
cls = (CLASSBuilder()
       .with_cosmology(h=0.7, omega_b=0.02, A_s=2e-9, n_s=0.96)
       .with_nonlinear(True)
       .build())
```

**Benefits**: Self-documenting, discoverable, chainable, easier testing.

### 6. Structured Return Types

Replace dict returns with dataclasses:

```python
@dataclass
class BackgroundQuantities:
    """Container for background cosmology."""
    z: np.ndarray
    chi: np.ndarray          # comoving distance
    H: np.ndarray            # Hubble parameter
    growth_factor: np.ndarray
    growth_rate: np.ndarray

    def __getitem__(self, key: str) -> np.ndarray:
        """Allow dict-like access for backward compatibility."""
        return getattr(self, key)

def background(self, z: ArrayLike) -> BackgroundQuantities:
    """Get all background quantities at given redshifts."""
    z = np.atleast_1d(z)
    return BackgroundQuantities(
        z=z,
        chi=np.array([self.cosmo.comoving_distance(zi) for zi in z]),
        H=np.array([self.cosmo.Hubble(zi) for zi in z]),
        ...
    )
```

**Benefits**: Type hints, no dict key errors, better autocomplete, structured data.

### 7. Validation with Pydantic

Add runtime validation for inputs:

```python
from pydantic import BaseModel, validator

class CosmologyParams(BaseModel):
    h: float
    omega_b: float
    omega_cdm: float
    A_s: float
    n_s: float

    @validator("h")
    def validate_h(cls, v):
        if not 0.4 < v < 1.0:
            raise ValueError(f"h={v} outside physical range [0.4, 1.0]")
        return v

    class Config:
        extra = "forbid"  # Reject unknown parameters
```

**Benefits**: Catch errors early, self-documenting constraints, automatic validation.

### 8. Units Support with Astropy

Make units explicit to prevent errors:

```python
from astropy import units as u

def power_spectrum(
    self,
    k: u.Quantity | ArrayLike,
    z: ArrayLike,
    *,
    k_units: str = "1/Mpc",
) -> u.Quantity:
    """Power spectrum with explicit units."""
    if isinstance(k, u.Quantity):
        k = k.to(k_units).value
    pk = self._compute_pk(k, z)
    return pk * u.Mpc**3

# Usage with units
k = np.array([0.1, 1.0]) * u.Unit("1/Mpc")
pk = cls.power_spectrum(k, z=0.5)  # Returns Quantity with Mpc^3
```

**Benefits**: No unit confusion, explicit about expectations, prevents dimensional analysis errors.

### 9. Flexible Config Loading

Accept multiple input types:

```python
from typing import Protocol, Union
from pathlib import Path

class ConfigLike(Protocol):
    """Protocol for config-like objects."""
    def get(self, key: str, default=None): ...
    def __getitem__(self, key: str): ...

@classmethod
def from_config(
    cls,
    config: Union[ConfigLike, dict, Path, str],
    **overrides
) -> "CLASSQuantities":
    """Create from config with flexible input."""
    if isinstance(config, (Path, str)):
        config = Config.from_file(config)
    elif isinstance(config, dict):
        config = Config(config)

    params = CosmologyParams.from_config(config)

    # Apply overrides for quick testing
    for key, value in overrides.items():
        if hasattr(params, key):
            setattr(params, key, value)

    return cls(params)

# Usage
cls = CLASSQuantities.from_config("config.toml", h=0.72)
```

**Benefits**: Accepts multiple types, overrides for testing, type-safe with protocols.

### 10. Caching and Serialization

Add save/load for expensive computations:

```python
import pickle
from pathlib import Path

class CLASSQuantities:
    def save(self, path: Path | str):
        """Save computed quantities to disk."""
        data = {
            "params": self.params,
            "derived": self.derived_params,
            "cached_background": getattr(self, "_cached_background", None),
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def load(cls, path: Path | str) -> "CLASSQuantities":
        """Load from disk, avoiding recomputation."""
        with open(path, "rb") as f:
            data = pickle.load(f)
        instance = cls(data["params"])
        if data["cached_background"]:
            instance._cached_background = data["cached_background"]
        return instance
```

**Benefits**: Avoid recomputation, share results across sessions, faster iteration.

### Summary of Key Improvements

When refactoring modules like `classy.py` or `camb.py`, prioritize:

1. **Lazy evaluation** - Compute only what's needed
2. **Simple interfaces** - Direct callables over complex objects
3. **Resource management** - Context managers for cleanup
4. **Type safety** - Dataclasses and type hints
5. **Validation** - Catch errors early with Pydantic
6. **Structured data** - Named fields over dicts
7. **Flexible input** - Accept multiple types with protocols
8. **Caching** - Save expensive computations
9. **Units** - Explicit physical units where applicable
10. **Builder patterns** - For complex configurations

These patterns improve maintainability, reduce bugs, and create a more intuitive API without sacrificing functionality.

## Dependencies

**Core runtime:**
- `numpy>=2.3.2`: Numerical computations and arrays
- `pandas>=2.3.1`: Data handling and I/O
- `matplotlib`: Plotting and visualization
- `tomli>=2.2.1`: TOML configuration parsing
- `fftloggin`: FFTLog implementation for fast Hankel transforms
- `h5py>=3.14.0`: HDF5 file I/O (optional, for legacy format)

**Cosmology backends (choose at least one):**
- `pyccl>=3.2.1`: Core Cosmology Library for CCL backend
- `camb>=1.3.0`: CAMB Boltzmann solver for CAMB backend
- `classy`: CLASS Boltzmann solver for CLASS backend

**Development:**
- `ruff>=0.12.10`: Fast Python linter and formatter
- `pre-commit>=4.3.0`: Git hooks automation
- `nb-clean>=4.0.1`: Jupyter notebook cleaning
- `pytest`: Unit testing framework
- `pyrefly`: Type checking and analysis

**Optional:**
- `ipython`: Enhanced interactive development
- `jupyterlab`: Interactive notebook environment

## Git Workflow

### Branch Organization

- **Main branch**: `main` - stable, production-ready code
- **Development**: Feature branches from `main` with descriptive names
- **Current work**: Check git status for active branches

### Commit Practices

- **Commit format**: Enforce via commitizen hooks (configured in `pyproject.toml`)
- **Pre-commit hooks**: Automatically run `ruff format`, `ruff check --fix`, and `nb-clean` on all commits
- **Message style**: Conventional commits with type prefixes (feat:, fix:, refactor:, docs:, test:, chore:)
- **Notebook handling**: All notebook outputs/metadata cleaned before commit via `nb-clean`

### Development Workflow

1. Create feature branch: `git checkout -b <branch-name>`
2. Make changes with pixi environment: `pixi run <commands>`
3. Run tests before committing: `pixi run pytest`
4. Format code: `pixi run pre-commit run --all-files`
5. Commit with conventional message (enforced by hook): `git commit -m "feat: description"`
6. Push and create pull request: `git push origin <branch-name>`

## Architecture Evolution

The codebase has undergone significant modernization to improve modularity, performance, and flexibility:

### Key Improvements

**Object-Oriented Design**: Functional APIs replaced with class hierarchies:
- `Tracer` ABC with `PeculiarVelocityTracer`, `GalaxyClusteringTracer`, `BBHClusteringTracer`, `CMBLensingTracer`
- `BaseCosmology` ABC with `CCLCosmology`, `CAMBCosmology`, `CLASSCosmology` implementations
- `Survey` ABC with `NumberCountsSurvey`, `GWSurvey`, `CMBSurvey` subclasses

**Advanced Integration**: FFTLog-based fast Hankel transforms via `fftlog.py`
- 10-100x speedup vs direct numerical integration
- Supports both standard and derivative spherical Bessel functions
- Geometric grid spacing with configurable padding

**Modular Observables**: New `observables.py` module for flexible observable definitions
- Decouple observable definitions from computation backends
- Supports arbitrary tracer combinations
- Enables efficient parallelization across observable types

**Multi-Backend Support**: Unified cosmology interface enables easy switching
- CAMB and CLASS as alternatives to CCL
- Consistent API across backends for tracer/observable computation
- Backend selection via configuration parameters

**Comprehensive Testing**: Full pytest test suite added
- `tests/test_surveys.py`: Survey data loading and validation
- `tests/test_cosmology.py`: Backend initialization and consistency
- `tests/test_angular_power_spectra.py`: End-to-end pipeline validation
- `tests/test_observable.py`: Observable construction and kernel computation

**Enhanced I/O**: NPY output format with comprehensive metadata
- Binary NumPy arrays for efficient storage/loading
- JSON metadata files for reproducibility
- Automatic configuration saving alongside results

### Configuration Features

New configuration capabilities:
- Multi-backend selection: `[cosmology.camb]`, `[cosmology.class]` sections
- Integration method control: FFTLog vs quadrature via `[kernels.method]`
- PNG support: Scale-dependent bias via Dalal et al. 2008 formulation
- Output options: Save kernels, metadata, covariance matrices

### Example Usage (Modern API)

```python
# Load configuration
config = Config.from_cli("config.toml")

# Initialize cosmology (auto-detects backend from config)
cosmo = get_cosmology_from_config(config)

# Load survey data
surveys = {
    name: NumberCountsSurvey.from_config(config, name)
    for name in config["surveys"]
}

# Create tracers
peculiar_velocity = PeculiarVelocityTracer.from_config(cosmo, surveys["DESI"], config)
galaxy_clustering = GalaxyClusteringTracer.from_config(cosmo, surveys["DESI"], config)

# Create observable
obs_ug = Observable(peculiar_velocity, galaxy_clustering, label="u×g")

# Compute kernels
k_grid = np.logspace(np.log10(config["kernels.kmin"]), np.log10(config["kernels.kmax"]), 200)
ell_grid = np.arange(config["angular_power_spectra.lmin"], config["angular_power_spectra.lmax"], 1)
kernels = obs_ug.get_kernels(k_grid, ell_grid, method="fftlog")

# Compute power spectra
cls = obs_ug.get_cls(cosmo, ell_grid)

# Save results with metadata
output_dir = config["output_dir"]
obs_ug.save(output_dir, cls=cls, kernels=kernels, config=config)
```

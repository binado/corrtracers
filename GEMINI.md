# corrtracers

## Project Overview

`corrtracers` is a Python package designed to calculate the theoretical cross-correlations of various cosmological observables. It implements calculations for:
*   **CMB Lensing Convergence** ($\kappa$)
*   **Peculiar Velocity Fields** ($u$)
*   **Galaxy Clustering** ($g$)
*   **Binary Black Hole (BBH) Clustering** ($b$)

The project implements the methodology from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381). It features a modern, object-oriented "Tracer" API and supports two cosmology backends: **CAMB** and **PyCCL**. It provides both fast Limber approximation integrals and exact non-Limber integration using FFTLog (via fast Hankel transforms).

### Key Components

*   **Tracers (`src/corrtracers/tracers.py`):** Classes defining the physical properties (window functions, shot noise) of each observable.
*   **Integration Engines:**
    *   **FFTLog (`src/corrtracers/fftlog.py`):** Handles exact integration for all multipoles.
    *   **Limber (`src/corrtracers/correlations.py`):** Efficient approximation for high multipoles.
*   **Cosmology Wrappers (`src/corrtracers/cosmology.py`):** Unified interface for CAMB and CCL backends.
*   **Main Script (`src/corrtracers/scripts/angular_power_spectra.py`):** The primary driver for computing angular power spectra ($C_\ell$) using the modern API.

## Building and Running

### Installation

The project uses `pixi` or `conda` for environment management.

**Using Pixi (Recommended):**
```bash
pixi install
```

**Using Conda:**
```bash
conda env create -f environment.yml
conda activate corrtracers
pip install -e .
```

### Running the Analysis

The main analysis script computes auto- and cross-correlations for configured tracers.

1.  **Configuration:** Edit `config.toml` to set cosmological parameters, select surveys (e.g., DESI, LSST), and tune integration settings (e.g., `fftlog` vs `limber`).

2.  **Execution:**
    ```bash
    python src/corrtracers/scripts/angular_power_spectra.py config.toml
    ```
    *   **Input:** Reads survey data from the `inputs/` directory.
    *   **Output:** Saves results (power spectra, kernels) as `.npy` files in the directory specified by `output_dir` in `config.toml` (default: `outputs/`).

### Running Tests
*   **Tests:** Run tests using `pytest` (if configured) or check the `.github/workflows` for CI commands.
*   **Linting:** The project uses `ruff` for linting.
    ```bash
    ruff check .
    ```

## Development Conventions

*   **Code Style:** The project follows standard Python practices. Type hinting is encouraged.
*   **Configuration:** All simulation parameters (cosmology, survey specs, precision settings) should be exposed via `config.toml` rather than hardcoded.
*   **File Formats:**
    *   Inputs are typically `.dat` files in `inputs/`.
    *   Outputs are `.npy` (NumPy arrays) or `.npz` archives.
*   **Architecture:**
    *   **Tracer Classes:** Inherit from `Tracer` in `tracers.py`. Must implement `window_function` and `shot_noise`.
    *   **Kernels:** Computed via `compute_kernel` using FFTLog, cached in the Tracer instance.
    *   **Observables:** Higher-level abstractions (in `observables.py`) that may combine multiple kernels or handle specific survey logic.

### Key Files
*   `config.toml`: Central configuration file.
*   `src/corrtracers/scripts/angular_power_spectra.py`: Main entry point for the modern pipeline.
*   `notebooks/angular_power_spectra_camb.ipynb`: Interactive notebook mirroring the main script's logic, useful for debugging and visualization.

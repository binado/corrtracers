# corrtracers

This file provides comprehensive guidance for AI coding agents working with the corrtracers repository. This is a cosmological analysis package that computes theoretical cross-correlations between different observables including CMB lensing, galaxy clustering, peculiar velocity fields, and binary black hole clustering.

## Project Overview

**corrtracers** implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) using modern tracer-based APIs. The package supports multiple cosmology backends (CAMB, CLASS) and integration methods (Limber approximation, FFTLog for exact non-Limber integration).

See the [README](README.md) for detailed installation instructions, usage examples, and documentation.

### Package Management
The project uses **pixi** as the primary package manager with conda-forge channels. Alternative conda installation is supported via `environment.yml`.

**Important**: All Python scripts should be run in the pixi runtime using `pixi run -e dev <command>` to ensure proper dependency isolation and environment configuration.

### Pixi tasks

See tasks defined in [pyproject.toml](pyproject.toml) for available commands. Common tasks include:

```bash
# Run full test suite
pixi run test

# Run linter and formatter
pixi run check-all

### Testing

```bash
# Run specific test file (must specify dev environment)
pixi run -e dev pytest tests/test_surveys.py
```

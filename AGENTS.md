# corrtracers

This file provides comprehensive guidance for AI coding agents working with the corrtracers repository. This is a cosmological analysis package that computes theoretical cross-correlations between different observables including CMB lensing, galaxy clustering, peculiar velocity fields, and binary black hole clustering.

## Project Overview

**corrtracers** implements calculations from [Giani et al. 2023 (arXiv:2301.08381)](https://arxiv.org/abs/2301.08381) using modern tracer-based APIs. The package supports multiple cosmology backends (CAMB, CLASS) and integration methods (Limber approximation, FFTLog for exact non-Limber integration).

See the [README](README.md) for detailed installation instructions, usage examples, and documentation.

### Package Management

The project uses **uv** for environments and dependency locking. Alternative conda installation is supported via `environment.yml`.

**Important**: Run Python and tooling through uv so the project `.venv` and lockfile stay in sync, for example `uv run <command>` after `uv sync`.

Common commands:

```bash
# Create/update .venv from the lockfile (includes dev group by default)
uv sync

# Run full test suite
uv run pytest

# Lint and format (same checks as CI / local quality bar)
uv run ruff format
uv run ruff check --fix
uv run ty check
```

### Testing

```bash
# Run a specific test file
uv run pytest tests/test_surveys.py
```

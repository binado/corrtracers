# corrtracers

This file provides comprehensive guidance for AI coding agents working with the corrtracers repository. This is a cosmological analysis package that computes theoretical cross-correlations between different observables including CMB lensing, galaxy clustering, peculiar velocity fields, and binary black hole clustering.

### Conventions and styleguide

- Use type annotations
- Use the Conventional Commits specification for git commit messages
- Turn on `jax_enable_x64` when executing code
- Units in Mpc, not h / Mpc
- Docstrings are NumPy-style (`Parameters`, `Returns`, …). Write mathematics with RST `:math:` / `.. math::` (not unicode symbols); use raw docstrings (`r"""..."""`) when LaTeX backslashes appear
- Don't use code comments for enforcing patterns or invariants. Those should be set by
the API design. Use comments for documenting behavior or gotchas

### Package Management

The project uses **uv**. Run Python and tooling through uv so the `.venv` and lockfile stay in sync.

```bash
uv sync                       # runtime + dev group
uv sync --extra emulator      # CosmoPower-JAX
uv sync --group notebooks     # pyccl, camb, jupytext, ...

# Lint, format, and type-check
uv format
uv check --fix
```

## Testing

Use `uv run --dev pytest`

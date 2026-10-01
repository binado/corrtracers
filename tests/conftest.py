"""Shared test configuration: corrtracers requires 64-bit JAX."""

import jax

jax.config.update("jax_enable_x64", True)

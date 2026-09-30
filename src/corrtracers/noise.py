"""Noise power-spectrum models, added to the signal without beam convolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass

from corrtracers.cosmology.state import CosmoState


class Noise(Protocol):
    """Noise spectrum ``N_ℓ`` as a function of ℓ, state and tracer params."""

    def __call__(self, ells: Array, state: CosmoState, p: dict) -> Array: ...


@register_dataclass
@dataclass(frozen=True)
class Shot:
    """Poisson shot noise ``1 / n̄_Ω``.

    Parameters
    ----------
    n_bar
        Angular number density in sources per steradian.
    """

    n_bar: float

    def __call__(self, ells: Array, state: CosmoState, p: dict) -> Array:
        return jnp.full(jnp.shape(ells), 1.0 / self.n_bar)


@register_dataclass
@dataclass(frozen=True)
class Table:
    """Tabulated noise ``N_ℓ`` interpolated linearly at the requested ℓ.

    Smoothing, if wanted, is the caller's job.
    """

    ell: Array
    nl: Array

    def __call__(self, ells: Array, state: CosmoState, p: dict) -> Array:
        return jnp.interp(ells, self.ell, self.nl)

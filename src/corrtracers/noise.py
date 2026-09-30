"""Noise power-spectrum models, added to the signal without beam convolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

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


@register_dataclass
@dataclass(frozen=True)
class Shape:
    """Shape noise ``σ_e² / n̄`` of a weak-lensing sample.

    Parameters
    ----------
    sigma_e
        Intrinsic ellipticity dispersion per component.
    n_bar
        Angular number density in sources per steradian.
    """

    sigma_e: float
    n_bar: float

    def __call__(self, ells: Array, state: CosmoState, p: dict) -> Array:
        return jnp.full(jnp.shape(ells), self.sigma_e**2 / self.n_bar)


@register_dataclass
@dataclass(frozen=True)
class VelocityShot:
    """Peculiar-velocity shot noise ``[α H0 ⟨χ⟩]² / n̄``.

    ``⟨χ⟩ = ∫ n(z) χ(z) dz`` is evaluated with the current cosmology, so the
    noise depends on θ. Used by :class:`~corrtracers.tracers.PeculiarVelocity`,
    which supplies its redshift distribution.

    Parameters
    ----------
    n_bar
        Angular number density in sources per steradian.
    alpha
        Fractional distance error of the velocity estimator.
    """

    n_bar: float
    alpha: float = 0.2

    def __call__(
        self, ells: Array, state: CosmoState, p: dict, *, z: ArrayLike, nz: ArrayLike
    ) -> Array:
        z, nz = jnp.asarray(z), jnp.asarray(nz)
        chi_mean = jnp.trapezoid(nz * state.chi(z), z)
        noise = (self.alpha * state.H0 * chi_mean) ** 2 / self.n_bar
        return jnp.full(jnp.shape(ells), noise)

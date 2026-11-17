"""Fixed linear matter-power tables with native cosmograd growth."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from cosmograd import Background, Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


@register_dataclass
@dataclass(frozen=True)
class Tabulated:
    r"""Wrap perturbations with a fixed log-log interpolated P(k,0) in Mpc cubed.

    ``k`` is increasing, in 1/Mpc. The fixed table has zero cosmological
    derivatives; background, primordial power and growth remain differentiable.
    Growth is assumed scale independent and normalized at z=0. CosmoPower
    growth is valid only through z=5; CosmoPower with CMB lensing is unsupported.
    """

    perturbations: Perturbations
    k: ArrayLike
    pk: ArrayLike

    @property
    def background(self) -> Background:
        return self.perturbations.background

    def primordial_power_spectrum(self, k: ArrayLike) -> Array:
        return self.perturbations.primordial_power_spectrum(k)

    def growth_function(self, z: ArrayLike, *, k: ArrayLike | None = None) -> Array:
        return self.perturbations.growth_function(z, k=k)

    def growth_rate(self, z: ArrayLike, *, k: ArrayLike | None = None) -> Array:
        return self.perturbations.growth_rate(z, k=k)

    def linear_matter_power_spectrum(self, k: ArrayLike, z: ArrayLike) -> Array:
        lnp = jnp.interp(
            jnp.log(k),
            jnp.log(jax.lax.stop_gradient(jnp.asarray(self.k))),
            jnp.log(jax.lax.stop_gradient(jnp.asarray(self.pk))),
        )
        return jnp.exp(lnp) * self.growth_function(z) ** 2

    def matter_power_spectrum(self, k: ArrayLike, z: ArrayLike) -> Array:
        return self.linear_matter_power_spectrum(k, z)

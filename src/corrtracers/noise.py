"""Noise power-spectrum models, added to the signal without beam convolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


class Noise(Protocol):
    r"""Noise spectrum :math:`N_\ell` as a function of :math:`\ell`, cosmology and tracer params."""

    def __call__(self, ells: ArrayLike, cosmology: Perturbations, p: dict) -> Array: ...


@register_dataclass
@dataclass(frozen=True)
class Shot:
    r"""Poisson shot noise :math:`1 / \bar{n}_\Omega`.

    Parameters
    ----------
    n_bar
        Angular number density in sources per steradian.
    """

    n_bar: float

    def __call__(self, ells: ArrayLike, cosmology: Perturbations, p: dict) -> Array:
        return jnp.full(jnp.shape(ells), 1.0 / self.n_bar)


@register_dataclass
@dataclass(frozen=True)
class Table:
    r"""Tabulated noise :math:`N_\ell` interpolated linearly at the requested :math:`\ell`.

    Smoothing, if wanted, is the caller's job.
    """

    ell: Array
    nl: Array

    def __call__(self, ells: ArrayLike, cosmology: Perturbations, p: dict) -> Array:
        return jnp.interp(ells, self.ell, self.nl)


@register_dataclass
@dataclass(frozen=True)
class Shape:
    r"""Shape noise :math:`\sigma_e^2 / \bar{n}` of a weak-lensing sample.

    Parameters
    ----------
    sigma_e
        Intrinsic ellipticity dispersion per component.
    n_bar
        Angular number density in sources per steradian.
    """

    sigma_e: float
    n_bar: float

    def __call__(self, ells: ArrayLike, cosmology: Perturbations, p: dict) -> Array:
        return jnp.full(jnp.shape(ells), self.sigma_e**2 / self.n_bar)


@register_dataclass
@dataclass(frozen=True)
class VelocityShot:
    r"""Peculiar-velocity shot noise :math:`[\alpha H_0 \langle\chi\rangle]^2 / \bar{n}`.

    :math:`\langle\chi\rangle = \int n(z)\, \chi(z)\, dz` is evaluated with the current
    cosmology, so the noise depends on :math:`\theta`. Used by
    :class:`~corrtracers.tracers.PeculiarVelocity`, which supplies its redshift
    distribution.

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
        self,
        ells: ArrayLike,
        cosmology: Perturbations,
        p: dict,
        *,
        z: ArrayLike,
        nz: ArrayLike,
    ) -> Array:
        z, nz = jnp.asarray(z), jnp.asarray(nz)
        chi_mean = jnp.trapezoid(nz * cosmology.background.comoving_distance(z), z)
        noise = (
            self.alpha * cosmology.background.hubble_constant * chi_mean
        ) ** 2 / self.n_bar
        return jnp.full(jnp.shape(ells), noise)

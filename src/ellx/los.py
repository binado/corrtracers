r"""Cosmology sampled along the line of sight, shared by every tracer on one :math:`\chi` grid."""

from __future__ import annotations

from functools import cached_property
from typing import Protocol

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike


class LineOfSight(Protocol):
    r"""Radial cosmological quantities on one grid of comoving distances.

    A :class:`~ellx.Model` builds one per :math:`\chi` grid and hands the same
    object to every tracer's :meth:`~ellx.Tracer.windows`, so each quantity is
    evaluated once per grid however many tracers read it. Quantities not offered
    here are available from :attr:`cosmology`.
    """

    @property
    def chi(self) -> Array:
        r"""Comoving distances :math:`\chi` in Mpc, shape ``(n_chi,)``."""
        ...

    @property
    def z(self) -> Array:
        r"""Redshift :math:`z(\chi)`."""
        ...

    @property
    def growth(self) -> Array:
        r"""Scale-independent linear growth :math:`D(z(\chi))`, normalised to 1 at :math:`z = 0`."""
        ...

    @property
    def growth_rate(self) -> Array:
        r"""Scale-independent growth rate :math:`f(z(\chi))`."""
        ...

    @property
    def hubble(self) -> Array:
        r"""Hubble parameter :math:`H(z(\chi))` in 1/Mpc."""
        ...

    @property
    def cosmology(self) -> Perturbations:
        """Perturbations the quantities are evaluated from."""
        ...


class DirectLineOfSight:
    r"""Evaluate the :class:`LineOfSight` quantities from ``cosmology`` on ``chi``.

    Each quantity is computed on first access and kept, so one instance shared by
    several tracers evaluates it once, and a quantity no tracer reads is never
    traced.

    Parameters
    ----------
    chi
        Comoving distances in Mpc, shape ``(n_chi,)``, at which the background
        is invertible.
    cosmology
        Perturbations for the current parameters.
    """

    def __init__(self, chi: ArrayLike, cosmology: Perturbations) -> None:
        self._chi = jnp.asarray(chi)
        self._cosmology = cosmology

    @property
    def chi(self) -> Array:
        return self._chi

    @property
    def cosmology(self) -> Perturbations:
        return self._cosmology

    @cached_property
    def z(self) -> Array:
        return self._cosmology.background.redshift_at_comoving_distance(self._chi)

    @cached_property
    def growth(self) -> Array:
        return self._cosmology.growth_function(self.z)

    @cached_property
    def growth_rate(self) -> Array:
        return self._cosmology.growth_rate(self.z)

    @cached_property
    def hubble(self) -> Array:
        return self._cosmology.background.hubble_parameter(self.z)

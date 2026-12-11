r"""Cosmology sampled along the line of sight, shared by every tracer on one :math:`\chi` grid."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_pytree_node_class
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


@register_pytree_node_class
class DirectLineOfSight:
    r"""Evaluate the :class:`LineOfSight` quantities from ``cosmology`` on ``chi``.

    Every quantity is computed at construction, so one instance shared by several
    tracers evaluates each once. The instance is a pytree of those arrays: like
    any array, it may be built outside a transformation and passed in, but one
    built inside ``jax.jit`` holds that trace's values and must not escape it.

    Parameters
    ----------
    chi
        Comoving distances in Mpc, shape ``(n_chi,)``, at which the background
        is invertible.
    cosmology
        Perturbations for the current parameters.
    """

    __slots__ = ("_chi", "_z", "_growth", "_growth_rate", "_hubble", "_cosmology")

    def __init__(self, chi: ArrayLike, cosmology: Perturbations) -> None:
        chi = jnp.asarray(chi)
        bg = cosmology.background
        z = bg.redshift_at_comoving_distance(chi)
        self._chi = chi
        self._z = z
        self._growth = cosmology.growth_function(z)
        self._growth_rate = cosmology.growth_rate(z)
        self._hubble = bg.hubble_parameter(z)
        self._cosmology = cosmology

    @property
    def chi(self) -> Array:
        return self._chi

    @property
    def z(self) -> Array:
        return self._z

    @property
    def growth(self) -> Array:
        return self._growth

    @property
    def growth_rate(self) -> Array:
        return self._growth_rate

    @property
    def hubble(self) -> Array:
        return self._hubble

    @property
    def cosmology(self) -> Perturbations:
        return self._cosmology

    def tree_flatten(self) -> tuple[tuple[Any, ...], None]:
        return tuple(getattr(self, name) for name in self.__slots__), None

    @classmethod
    def tree_unflatten(cls, aux: None, children: Iterable[Any]) -> DirectLineOfSight:
        # Rebuild from the stored values; __init__ would re-evaluate the cosmology.
        out = object.__new__(cls)
        for name, value in zip(cls.__slots__, children):
            setattr(out, name, value)
        return out

"""Peculiar-velocity tracer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.beam import Beam
from corrtracers.cosmology.state import CosmoState
from corrtracers.noise import VelocityShot
from corrtracers.terms import Term, Velocity
from corrtracers.tracers.base import (
    Tracer,
    canonical_terms,
    normalise_nz,
    nz_selection,
    nz_support_max,
)


@register_dataclass
@dataclass(frozen=True)
class PeculiarVelocity(Tracer):
    r"""Radial peculiar velocities of sources with redshift distribution ``n(z)``.

    Parameters
    ----------
    z, nz
        Redshift grid and (unnormalised) distribution.
    terms
        Defaults to ``{"velocity": Velocity()}``.
    noise
        :class:`~corrtracers.noise.VelocityShot`; its :math:`\langle\chi\rangle` uses this tracer's
        ``n(z)`` and the current cosmology. ``None`` means no noise.
    """

    z: ArrayLike
    nz: ArrayLike
    terms: Mapping[str, Term] = field(default_factory=lambda: {"velocity": Velocity()})
    noise: VelocityShot | None = None
    beam: Beam | None = None

    def __post_init__(self) -> None:
        z, nz = normalise_nz(self.z, self.nz)
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "nz", nz)
        object.__setattr__(self, "terms", canonical_terms(self.terms))

    @property
    def z_max(self) -> float:
        return nz_support_max(self.z, self.nz)

    def selection(self, chi: ArrayLike, z: ArrayLike, state: CosmoState) -> Array:
        return nz_selection(self.z, self.nz, z, state)

    def noise_spectrum(self, ells: ArrayLike, state: CosmoState, p: dict) -> Array:
        if self.noise is None:
            return super().noise_spectrum(ells, state, p)
        return self.noise(ells, state, p, z=self.z, nz=self.nz)

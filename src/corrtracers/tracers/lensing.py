"""Lensing tracers: CMB convergence and galaxy weak lensing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping

from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.beam import Beam
from corrtracers.cosmology.state import CosmoState
from corrtracers.noise import Noise
from corrtracers.terms import Lensing, Term
from corrtracers.tracers.base import (
    Tracer,
    canonical_terms,
    normalise_nz,
    nz_selection,
    nz_support_max,
)


@register_dataclass
@dataclass(frozen=True)
class CMBLensing(Tracer):
    r"""CMB lensing convergence :math:`\kappa` with the source plane at last scattering."""

    terms: Mapping[str, Term] = field(default_factory=lambda: {"lensing": Lensing()})
    noise: Noise | None = None
    beam: None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "terms", canonical_terms(self.terms))


@register_dataclass
@dataclass(frozen=True)
class WeakLensing(Tracer):
    """Galaxy weak-lensing shear (E mode) for sources with ``n(z)``.

    Parameters
    ----------
    z, nz
        Redshift grid and (unnormalised) distribution.
    terms
        Defaults to the shear term ``{"shear": Lensing(source="galaxies")}``.
    noise
        Typically :class:`~corrtracers.noise.Shape`.
    """

    z: ArrayLike
    nz: ArrayLike
    terms: Mapping[str, Term] = field(
        default_factory=lambda: {"shear": Lensing(source="galaxies")}
    )
    noise: Noise | None = None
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

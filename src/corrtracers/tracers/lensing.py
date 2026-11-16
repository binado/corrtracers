"""Lensing tracers: CMB convergence and galaxy weak lensing."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Mapping

from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.beam import Beam
from corrtracers.noise import Noise
from corrtracers.terms import Lensing, Term
from corrtracers.tracers.base import (
    Tracer,
    canonical_terms,
    normalise_nz,
    nz_selection,
    nz_support_max,
)


@partial(
    register_dataclass, data_fields=["terms", "noise", "beam"], meta_fields=["z_source"]
)
@dataclass(frozen=True)
class CMBLensing(Tracer):
    r"""CMB lensing convergence :math:`\kappa` with a static source redshift ``z_source``.

    CosmoPower with CMB lensing is unsupported: its growth is valid only
    through z=5. Use e.g. native EisensteinHu perturbations.

    Parameters
    ----------
    z_source
        Source-plane redshift (static), also used by the default lensing term.
    terms
        Named terms; defaults to ``Lensing(z_source=z_source)``.
    noise
        Optional convergence reconstruction noise.
    """

    z_source: float = 1090.0
    terms: Mapping[str, Term] = field(default_factory=dict)
    noise: Noise | None = None
    beam: None = None

    def __post_init__(self) -> None:
        terms = self.terms or {"lensing": Lensing(z_source=self.z_source)}
        object.__setattr__(self, "terms", canonical_terms(terms))

    @property
    def z_max(self) -> float:
        return self.z_source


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

    def selection(self, chi: ArrayLike, z: ArrayLike, state: Perturbations) -> Array:
        return nz_selection(self.z, self.nz, z, state)

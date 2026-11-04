"""Number-count tracers (galaxies, binary black holes)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.beam import Beam
from corrtracers.bias import Bias
from corrtracers.cosmology.state import CosmoState
from corrtracers.noise import Noise
from corrtracers.terms import Term
from corrtracers.tracers.base import (
    Tracer,
    canonical_terms,
    normalise_nz,
    nz_selection,
    nz_support_max,
)


@register_dataclass
@dataclass(frozen=True)
class NumberCounts(Tracer):
    r"""Clustered sources with redshift distribution ``n(z)``.

    ``nz`` is normalised to :math:`\int n\, dz = 1` on construction (host side) and
    interpolated at evaluation time onto :math:`z(\chi; \theta)`, so the window follows the
    current cosmology instead of freezing :math:`\chi(z)` at the fiducial one.

    Parameters
    ----------
    z, nz
        Redshift grid and (unnormalised) distribution.
    terms
        Named contributions to the kernel, one slot each, e.g.
        ``{"density": Density(), "rsd": RSD()}``.
    bias
        Bias model.
    noise, beam
        Optional noise spectrum (zeros if ``None``) and signal beam.
    """

    z: ArrayLike
    nz: ArrayLike
    terms: Mapping[str, Term]
    bias: Bias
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

    def default_params(self) -> dict:
        return {**self.bias.default_params(), **super().default_params()}

    def selection(self, chi: ArrayLike, z: ArrayLike, state: CosmoState) -> Array:
        return nz_selection(self.z, self.nz, z, state)

    def bias_at(self, z: ArrayLike, state: CosmoState, p: dict) -> Array:
        return self.bias(z, state, p)

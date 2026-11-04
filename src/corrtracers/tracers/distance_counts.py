"""Number counts binned in luminosity distance (gravitational-wave sources)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import jax.numpy as jnp
import numpy as np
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
    dl_selection,
    normalise_nz,
)

#: Relative headroom on :math:`d_{L,\max}` for the static :math:`\chi` grid: at fixed
#: :math:`d_L` the :math:`\chi` edge of the window moves with :math:`\theta`.
_CHI_MARGIN = 0.25


@register_dataclass
@dataclass(frozen=True)
class DistanceCounts(Tracer):
    r"""Clustered sources with a distribution ``ndl`` fixed in luminosity distance.

    Gravitational-wave sources are binned in :math:`d_L`, not in redshift, so their
    redshift footprint depends on the cosmology through :math:`d_L(z; \theta)`
    (Pedrotti et al. 2025, arXiv:2504.10482, Eq. 8). ``ndl`` is normalised to
    :math:`\int n\, dd_L = 1` on construction (host side) and the selection is

    .. math::

        \frac{dN}{d\chi} = n\big(d_L(\chi)\big)\,\big[(1 + z) + \chi H(z)\big],
        \qquad d_L = (1 + z)\,\chi,

    evaluated at the current :math:`z(\chi; \theta)`, so it stays normalised and
    shifts in :math:`\chi` as :math:`\theta` varies.

    The terms are the redshift-space ones of
    :class:`~corrtracers.tracers.NumberCounts`: ``RSD`` and ``Magnification`` stand
    in for the luminosity-distance-space distortions and lensing (Pedrotti et al.
    2025, Eqs. A.6, A.8 and A.22), which are not implemented.

    Parameters
    ----------
    dl, ndl
        Luminosity-distance grid (Mpc, increasing) and (unnormalised)
        distribution :math:`dN/dd_L`.
    terms
        Named contributions to the kernel, one slot each, e.g.
        ``{"density": Density()}``.
    bias
        Bias model, evaluated at :math:`z(\chi; \theta)`.
    noise, beam
        Optional noise spectrum (zeros if ``None``) and signal beam.
    """

    dl: ArrayLike
    ndl: ArrayLike
    terms: Mapping[str, Term]
    bias: Bias
    noise: Noise | None = None
    beam: Beam | None = None

    def __post_init__(self) -> None:
        dl, ndl = normalise_nz(self.dl, self.ndl)
        object.__setattr__(self, "dl", dl)
        object.__setattr__(self, "ndl", ndl)
        object.__setattr__(self, "terms", canonical_terms(self.terms))

    @property
    def dl_max(self) -> float:
        """Largest luminosity distance (Mpc) where ``ndl > 0``."""
        support = np.nonzero(np.asarray(self.ndl) > 0)[0]
        return float(np.asarray(self.dl)[support[-1]])

    def chi_max(self, state: CosmoState) -> float:
        r""":math:`\chi` at :math:`(1 + \mathrm{margin})\, d_{L,\max}` for ``state``."""
        z = jnp.asarray(np.geomspace(1e-4, 20.0, 4096))
        chi = np.asarray(state.chi(z))
        dl = (1.0 + np.asarray(z)) * chi
        return float(np.interp((1.0 + _CHI_MARGIN) * self.dl_max, dl, chi))

    def default_params(self) -> dict:
        return {**self.bias.default_params(), **super().default_params()}

    def selection(self, chi: ArrayLike, z: ArrayLike, state: CosmoState) -> Array:
        return dl_selection(self.dl, self.ndl, chi, z, state)

    def bias_at(self, z: ArrayLike, state: CosmoState, p: dict) -> Array:
        return self.bias(z, state, p)

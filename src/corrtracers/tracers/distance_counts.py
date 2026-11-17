"""Number counts binned in luminosity distance (gravitational-wave sources)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax.numpy as jnp
import numpy as np
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.beam import Beam
from corrtracers.bias import Bias
from corrtracers.noise import Noise
from corrtracers.tracers.base import (
    Tracer,
    counts_default_params,
    counts_ell_factors,
    counts_only,
    counts_terms,
    counts_windows,
    dl_selection,
)

#: Relative headroom on :math:`d_{L,\max}` for the static :math:`\chi` grid: at fixed
#: :math:`d_L` the :math:`\chi` edge of the window moves with :math:`\theta`.
_CHI_MARGIN = 0.25


@partial(
    register_dataclass,
    data_fields=["dl", "ndl", "bias", "noise", "beam"],
    meta_fields=["density", "rsd", "magnification", "png"],
)
@dataclass(frozen=True)
class DistanceCounts(Tracer):
    r"""Clustered sources with a distribution ``ndl`` fixed in luminosity distance.

    Gravitational-wave sources are binned in :math:`d_L`, not in redshift, so their
    redshift footprint depends on the cosmology through :math:`d_L(z; \theta)`
    (Pedrotti et al. 2025, arXiv:2504.10482, Eq. 8). Build it with
    :func:`~corrtracers.tracers.factories.distance_counts`, which normalises ``ndl`` to
    :math:`\int n\, dd_L = 1` on the host. The selection is

    .. math::

        \frac{dN}{d\chi} = n\big(d_L(\chi)\big)\,\big[(1 + z) + \chi H(z)\big],
        \qquad d_L = (1 + z)\,\chi,

    evaluated at the current :math:`z(\chi; \theta)`, so it stays normalised and
    shifts in :math:`\chi` as :math:`\theta` varies.

    The terms are the redshift-space ones of
    :class:`~corrtracers.tracers.NumberCounts`: ``rsd`` and ``magnification`` stand
    in for the luminosity-distance-space distortions and lensing (Pedrotti et al.
    2025, Eqs. A.6, A.8 and A.22), which are not implemented.

    Parameters
    ----------
    dl, ndl
        Luminosity-distance grid (Mpc, increasing) and normalised
        distribution :math:`dN/dd_L`.
    bias
        Bias model, evaluated at :math:`z(\chi; \theta)`.
    noise, beam
        Optional noise spectrum (zeros if ``None``) and signal beam.
    density, rsd, magnification, png
        Term switches, as for :class:`~corrtracers.tracers.NumberCounts`.
    """

    dl: ArrayLike
    ndl: ArrayLike
    bias: Bias
    noise: Noise | None = None
    beam: Beam | None = None
    density: bool = True
    rsd: bool = False
    magnification: float | None = None
    png: float | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return counts_terms(
            density=self.density,
            rsd=self.rsd,
            magnification=self.magnification,
            png=self.png,
        )

    def only(self, term: str) -> DistanceCounts:
        return counts_only(self, term)

    @property
    def dl_max(self) -> float:
        """Largest luminosity distance (Mpc) where ``ndl > 0``."""
        support = np.nonzero(np.asarray(self.ndl) > 0)[0]
        return float(np.asarray(self.dl)[support[-1]])

    def chi_max(self, state: Perturbations) -> Array:
        r""":math:`\chi` at :math:`(1 + \mathrm{margin})\, d_{L,\max}` for ``state``."""
        z = jnp.asarray(np.geomspace(1e-4, 20.0, 4096))
        chi = state.background.comoving_distance(z)
        dl = (1.0 + z) * chi
        return jnp.interp((1.0 + _CHI_MARGIN) * self.dl_max, dl, chi)

    def default_params(self) -> dict:
        return counts_default_params(self)

    def selection(self, chi: ArrayLike, z: ArrayLike, state: Perturbations) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return dl_selection(self.dl, self.ndl, chi, z, state)

    def windows(
        self, chi: ArrayLike, state: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        z = state.background.redshift_at_comoving_distance(chi)
        sel = self.selection(chi, z, state)
        return counts_windows(self, chi, z, sel, state, p, fnl)

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        return counts_ell_factors(self, ell, p)

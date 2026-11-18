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


@partial(
    register_dataclass,
    data_fields=["dl", "ndl", "bias", "noise", "area_deg2"],
    meta_fields=["label", "density", "rsd", "magnification", "png"],
)
@dataclass(frozen=True)
class DistanceCounts(Tracer):
    r"""Clustered sources with a distribution ``ndl`` fixed in luminosity distance.

    Gravitational-wave sources are binned in :math:`d_L`, not in redshift, so their
    redshift footprint depends on the cosmology through :math:`d_L(z; \theta)`
    (Pedrotti et al. 2025, arXiv:2504.10482, Eq. 8). Build it with
    :func:`~corrtracers.tracers.factories.gw_cbc_clustering`, which normalises ``ndl`` to
    :math:`\int n\, dd_L = 1` on the host. The selection is

    .. math::

        \frac{dN}{d\chi} = n\big(d_L(\chi)\big)\,\big[(1 + z) + \chi H(z)\big],
        \qquad d_L = (1 + z)\,\chi,

    evaluated at the current :math:`z(\chi; \theta)`, so it stays normalised and
    shifts in :math:`\chi` as :math:`\theta` varies. Choose the integrator's ``zmax``
    with headroom for that shift.

    The terms are the redshift-space ones of
    :class:`~corrtracers.tracers.NumberCounts`: ``rsd`` and ``magnification`` stand
    in for the luminosity-distance-space distortions and lensing (Pedrotti et al.
    2025, Eqs. A.6, A.8 and A.22), which are not implemented.

    Parameters
    ----------
    label
        Unique observable label (letters, digits, underscores), e.g. ``"lsst_0"``.
    dl, ndl
        Luminosity-distance grid (Mpc, increasing) and normalised
        distribution :math:`dN/dd_L`.
    bias
        Bias model, evaluated at :math:`z(\chi; \theta)`.
    noise
        Optional noise spectrum (zeros if ``None``).
    area_deg2
        Typical sky-localisation area :math:`\Delta\Omega` in square degrees. If
        given, every term's :math:`\ell` factor is damped by the Gaussian beam
        :math:`\exp(-\ell(\ell+1)/\ell_d^2)` with
        :math:`\ell_d = \pi^{3/4}/\sqrt{\Delta\Omega}`.
    density, rsd, magnification, png
        Term switches, as for :class:`~corrtracers.tracers.NumberCounts`.
    """

    label: str
    dl: ArrayLike
    ndl: ArrayLike
    bias: Bias
    noise: Noise | None = None
    area_deg2: float | None = None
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

    def default_params(self) -> dict:
        return counts_default_params(self)

    def selection(
        self, chi: ArrayLike, z: ArrayLike, cosmology: Perturbations
    ) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return dl_selection(self.dl, self.ndl, chi, z, cosmology)

    def windows(
        self, chi: ArrayLike, cosmology: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        z = cosmology.background.redshift_at_comoving_distance(chi)
        sel = self.selection(chi, z, cosmology)
        return counts_windows(self, chi, z, sel, cosmology, p, fnl)

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        factors = counts_ell_factors(self, ell, p)
        if self.area_deg2 is None:
            return factors
        ell = jnp.asarray(ell, dtype=float)
        area_sr = self.area_deg2 * (np.pi / 180.0) ** 2
        ell_d2 = np.pi**1.5 / area_sr
        beam = jnp.exp(-ell * (ell + 1.0) / ell_d2)
        return {name: factor * beam for name, factor in factors.items()}

"""Number-count tracers (galaxies, binary black holes)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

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
    nz_selection,
    nz_support_max,
)


@partial(
    register_dataclass,
    data_fields=["z", "nz", "bias", "noise", "beam"],
    meta_fields=["density", "rsd", "magnification", "png"],
)
@dataclass(frozen=True)
class NumberCounts(Tracer):
    r"""Clustered sources with redshift distribution ``n(z)``.

    Build it with :func:`~corrtracers.tracers.factories.galaxy_clustering`, which
    normalises ``nz`` to :math:`\int n\, dz = 1` on the host. The distribution is
    interpolated at evaluation time onto :math:`z(\chi; \theta)`, so the window
    follows the current cosmology instead of freezing :math:`\chi(z)` at the
    fiducial one.

    Parameters
    ----------
    z, nz
        Redshift grid and normalised distribution.
    bias
        Bias model.
    noise, beam
        Optional noise spectrum (zeros if ``None``) and signal beam.
    density, rsd
        Include intrinsic clustering and Kaiser redshift-space distortions.
    magnification
        Slope :math:`s` of the cumulative counts, ``d log10 N / dm``, if the
        magnification bias :math:`(5s - 2)\kappa` is included (``None`` drops it).
        Also the default of the runtime parameter ``p["s"]``.
    png
        Default response :math:`b_\phi` if local primordial non-Gaussianity is
        included (``None`` drops it); the runtime parameter is ``p["bphi"]``.
    """

    z: ArrayLike
    nz: ArrayLike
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

    def only(self, term: str) -> NumberCounts:
        return counts_only(self, term)

    @property
    def z_max(self) -> float:
        return nz_support_max(self.z, self.nz)

    def default_params(self) -> dict:
        return counts_default_params(self)

    def selection(self, chi: ArrayLike, z: ArrayLike, state: Perturbations) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return nz_selection(self.z, self.nz, z, state)

    def windows(
        self, chi: ArrayLike, state: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        z = state.background.redshift_at_comoving_distance(chi)
        sel = self.selection(chi, z, state)
        return counts_windows(self, chi, z, sel, state, p, fnl)

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        return counts_ell_factors(self, ell, p)

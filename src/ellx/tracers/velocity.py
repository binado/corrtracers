"""Peculiar-velocity tracer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from ellx import physics
from ellx.los import LineOfSight
from ellx.noise import VelocityShot
from ellx.tracers.base import Tracer, nz_selection


@partial(register_dataclass, data_fields=["z", "nz", "noise"], meta_fields=["label"])
@dataclass(frozen=True)
class PeculiarVelocity(Tracer):
    r"""Radial peculiar velocities of sources with redshift distribution ``n(z)``.

    Carries the single term ``"velocity"``, :math:`(a H f D\, T_\delta / k)\,
    j'_\ell(k\chi)` over :math:`dN/d\chi`. Build it with
    :func:`~ellx.tracers.factories.peculiar_velocity`.

    Parameters
    ----------
    label
        Unique observable label (letters, digits, underscores), e.g. ``"lsst_0"``.
    z, nz
        Redshift grid and normalised distribution.
    noise
        :class:`~ellx.noise.VelocityShot`; its :math:`\langle\chi\rangle` uses this tracer's
        ``n(z)`` and the current cosmology. ``None`` means no noise.
    """

    label: str
    z: ArrayLike
    nz: ArrayLike
    noise: VelocityShot | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("velocity",)

    def only(self, term: str) -> PeculiarVelocity:
        if term != "velocity":
            raise KeyError(f"tracer has no term {term!r}; terms are {self.terms}")
        return replace(self, noise=None)

    def selection(self, los: LineOfSight) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid of ``los``."""
        return nz_selection(self.z, self.nz, los)

    def windows(
        self, los: LineOfSight, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        return {
            "velocity": physics.velocity(
                self.selection(los), los.hubble, los.growth_rate, los.growth, los.z
            )
        }

    def noise_spectrum(
        self, ells: ArrayLike, cosmology: Perturbations, p: dict
    ) -> Array:
        if self.noise is None:
            return super().noise_spectrum(ells, cosmology, p)
        return self.noise(ells, cosmology, p, z=self.z, nz=self.nz)

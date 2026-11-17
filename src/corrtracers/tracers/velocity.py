"""Peculiar-velocity tracer."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers import physics
from corrtracers.beam import Beam
from corrtracers.noise import VelocityShot
from corrtracers.tracers.base import Tracer, nz_selection, nz_support_max


@partial(register_dataclass, data_fields=["z", "nz", "noise", "beam"], meta_fields=[])
@dataclass(frozen=True)
class PeculiarVelocity(Tracer):
    r"""Radial peculiar velocities of sources with redshift distribution ``n(z)``.

    Carries the single term ``"velocity"``, :math:`(a H f D\, T_\delta / k)\,
    j'_\ell(k\chi)` over :math:`dN/d\chi`. Build it with
    :func:`~corrtracers.tracers.factories.peculiar_velocity`.

    Parameters
    ----------
    z, nz
        Redshift grid and normalised distribution.
    noise
        :class:`~corrtracers.noise.VelocityShot`; its :math:`\langle\chi\rangle` uses this tracer's
        ``n(z)`` and the current cosmology. ``None`` means no noise.
    """

    z: ArrayLike
    nz: ArrayLike
    noise: VelocityShot | None = None
    beam: Beam | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("velocity",)

    def only(self, term: str) -> PeculiarVelocity:
        if term != "velocity":
            raise KeyError(f"tracer has no term {term!r}; terms are {self.terms}")
        return replace(self, noise=None)

    @property
    def z_max(self) -> float:
        return nz_support_max(self.z, self.nz)

    def selection(self, chi: ArrayLike, z: ArrayLike, state: Perturbations) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return nz_selection(self.z, self.nz, z, state)

    def windows(
        self, chi: ArrayLike, state: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        z = state.background.redshift_at_comoving_distance(chi)
        return {
            "velocity": physics.velocity(
                self.selection(chi, z, state),
                state.background.hubble_parameter(z),
                state.growth_rate(z),
                state.growth_function(z),
                z,
            )
        }

    def noise_spectrum(self, ells: ArrayLike, state: Perturbations, p: dict) -> Array:
        if self.noise is None:
            return super().noise_spectrum(ells, state, p)
        return self.noise(ells, state, p, z=self.z, nz=self.nz)

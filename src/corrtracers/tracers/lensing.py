"""Lensing tracers: CMB convergence and galaxy weak lensing."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers import physics
from corrtracers.beam import Beam
from corrtracers.noise import Noise
from corrtracers.tracers.base import Tracer, nz_selection, nz_support_max


@partial(register_dataclass, data_fields=["noise", "beam"], meta_fields=["z_source"])
@dataclass(frozen=True)
class CMBLensing(Tracer):
    r"""CMB lensing convergence :math:`\kappa` with a static source redshift ``z_source``.

    Carries the single term ``"lensing"``: the convergence of one source plane at
    :math:`\chi_*`, window :math:`(1 + z)\, D\, (\chi_* - \chi)/(\chi_* \chi)\,
    \Theta(\chi_* - \chi)` and :math:`\ell` factor :math:`-\ell(\ell+1)`.

    CosmoPower with CMB lensing is unsupported: its growth is valid only
    through z=5. Use e.g. native EisensteinHu perturbations.

    Parameters
    ----------
    z_source
        Source-plane redshift (static).
    noise
        Optional convergence reconstruction noise.
    """

    z_source: float = 1090.0
    noise: Noise | None = None
    beam: None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("lensing",)

    def only(self, term: str) -> CMBLensing:
        if term != "lensing":
            raise KeyError(f"tracer has no term {term!r}; terms are {self.terms}")
        return replace(self, noise=None)

    @property
    def z_max(self) -> float:
        return self.z_source

    def windows(
        self, chi: ArrayLike, state: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        bg = state.background
        z = bg.redshift_at_comoving_distance(chi)
        efficiency = physics.cmb_efficiency(chi, bg.comoving_distance(self.z_source))
        return {
            "lensing": physics.convergence(chi, efficiency, z, state.growth_function(z))
        }

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        ell = jnp.asarray(ell, dtype=float)
        return {"lensing": -ell * (ell + 1.0)}


@partial(register_dataclass, data_fields=["z", "nz", "noise", "beam"], meta_fields=[])
@dataclass(frozen=True)
class WeakLensing(Tracer):
    r"""Galaxy weak-lensing shear (E mode) for sources with ``n(z)``.

    Carries the single term ``"shear"``: window :math:`(1 + z)\, D\, g(\chi)/\chi`
    with the efficiency :math:`g` of the tracer's own ``n(z)`` and
    :math:`\ell` factor :math:`-\sqrt{(\ell+2)!/(\ell-2)!}`. Build it with
    :func:`~corrtracers.tracers.factories.weak_lensing`.

    Parameters
    ----------
    z, nz
        Redshift grid and normalised distribution.
    noise
        Typically :class:`~corrtracers.noise.Shape`.
    """

    z: ArrayLike
    nz: ArrayLike
    noise: Noise | None = None
    beam: Beam | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("shear",)

    def only(self, term: str) -> WeakLensing:
        if term != "shear":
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
        efficiency = physics.lensing_efficiency(chi, self.selection(chi, z, state))
        return {
            "shear": physics.convergence(chi, efficiency, z, state.growth_function(z))
        }

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        ell = jnp.asarray(ell, dtype=float)
        return {"shear": -jnp.sqrt((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))}

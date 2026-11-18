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
from corrtracers.noise import Noise
from corrtracers.tracers.base import Tracer, nz_selection


@partial(register_dataclass, data_fields=["noise"], meta_fields=["label", "z_source"])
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
    label
        Unique observable label (letters, digits, underscores), e.g. ``"lsst_0"``.
    z_source
        Source-plane redshift (static).
    noise
        Optional convergence reconstruction noise.
    """

    label: str
    z_source: float = 1090.0
    noise: Noise | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("lensing",)

    def only(self, term: str) -> CMBLensing:
        if term != "lensing":
            raise KeyError(f"tracer has no term {term!r}; terms are {self.terms}")
        return replace(self, noise=None)

    def windows(
        self, chi: ArrayLike, cosmology: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        bg = cosmology.background
        z = bg.redshift_at_comoving_distance(chi)
        efficiency = physics.cmb_efficiency(chi, bg.comoving_distance(self.z_source))
        return {
            "lensing": physics.convergence(
                chi, efficiency, z, cosmology.growth_function(z)
            )
        }

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        ell = jnp.asarray(ell, dtype=float)
        return {"lensing": -ell * (ell + 1.0)}


@partial(register_dataclass, data_fields=["z", "nz", "noise"], meta_fields=["label"])
@dataclass(frozen=True)
class WeakLensing(Tracer):
    r"""Galaxy weak-lensing shear (E mode) for sources with ``n(z)``.

    Carries the single term ``"shear"``: window :math:`(1 + z)\, D\, g(\chi)/\chi`
    with the efficiency :math:`g` of the tracer's own ``n(z)`` and
    :math:`\ell` factor :math:`-\sqrt{(\ell+2)!/(\ell-2)!}`. Build it with
    :func:`~corrtracers.tracers.factories.weak_lensing`.

    Parameters
    ----------
    label
        Unique observable label (letters, digits, underscores), e.g. ``"lsst_0"``.
    z, nz
        Redshift grid and normalised distribution.
    noise
        Typically :class:`~corrtracers.noise.Shape`.
    """

    label: str
    z: ArrayLike
    nz: ArrayLike
    noise: Noise | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        return ("shear",)

    def only(self, term: str) -> WeakLensing:
        if term != "shear":
            raise KeyError(f"tracer has no term {term!r}; terms are {self.terms}")
        return replace(self, noise=None)

    def selection(
        self, chi: ArrayLike, z: ArrayLike, cosmology: Perturbations
    ) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return nz_selection(self.z, self.nz, z, cosmology)

    def windows(
        self, chi: ArrayLike, cosmology: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        z = cosmology.background.redshift_at_comoving_distance(chi)
        efficiency = physics.lensing_efficiency(chi, self.selection(chi, z, cosmology))
        return {
            "shear": physics.convergence(
                chi, efficiency, z, cosmology.growth_function(z)
            )
        }

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        ell = jnp.asarray(ell, dtype=float)
        return {"shear": -jnp.sqrt((ell + 2.0) * (ell + 1.0) * ell * (ell - 1.0))}

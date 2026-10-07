r"""Integrator protocol: per-:math:`\ell` angular spectra for the model's :math:`\ell` map."""

from __future__ import annotations

from typing import Callable, Protocol, Sequence

import jax
import jax.numpy as jnp
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
from corrtracers.terms import Term

#: One multipole to ``(sources, k)`` with shapes ``(n_slots, n_k)`` and ``(n_k,)``.
SourceFn = Callable[[Array], tuple[Array, Array]]

#: ``(ell, pref) -> (n_obs, n_obs)`` spectra of one multipole; ``pref`` holds the
#: slots' ``ell_prefactor`` at that multipole, shape ``(n_slots,)``.
SpectraFn = Callable[[Array, Array], Array]


class Integrator(Protocol):
    r"""Turns radial windows into angular spectra :math:`C_\ell^{ij}`, one :math:`\ell` at a time.

    :class:`~corrtracers.Model` maps the returned function over :math:`\ell` in
    batches, so per-multipole intermediates (sources, Mellin lattices) for all
    multipoles are never held at once.
    """

    #: ``True`` for the Limber approximation (selects the terms' Limber windows).
    is_limber: bool

    def prepare(self, grids: Grids) -> Grids:
        """Adjust the fixed grids at model construction (e.g. pad or add a k grid)."""
        ...

    def spectra_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        slot_obs: npt.NDArray,
        n_obs: int,
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> SpectraFn:
        r"""Per-:math:`\ell` spectra function.

        All :math:`\ell`-independent setup happens here, once per call of
        :meth:`~corrtracers.Model.cl`.

        Parameters
        ----------
        win
            Windows of shape ``(n_slots, n_chi)`` on ``grids.chi``.
        terms
            The term of each slot.
        slot_obs
            Observable index of each slot, sorted (static).
        n_obs
            Number of observables.
        state
            Cosmological state for the current parameters.
        ells
            All multipoles of the model. Static: host-side setup may need concrete
            values (FFTLog places its bias inside the Mellin strip at the smallest
            :math:`\ell`), so they are never traced; the traced multipole is the
            first argument of the returned function.
        grids
            The model's fixed grids.

        Returns
        -------
        SpectraFn
            ``(ell, pref) -> (n_obs, n_obs)`` signal spectra (beams excluded), with
            ``pref`` the slots' ``ell_prefactor`` at ``ell``.
        """
        ...


def spectra_from_sources(
    source_at: SourceFn,
    dlnk: float,
    state: CosmoState,
    slot_obs: npt.NDArray,
    n_obs: int,
) -> SpectraFn:
    r"""Spectra from per-:math:`\ell` k-sources, :math:`4\pi \int d\ln k\, \Delta^2_R\, S_i S_j`.

    The k integral is a trapezoid sum on the sources' uniform :math:`\ln k` grid.
    """
    segments = jnp.asarray(slot_obs)

    def spectra_at(ell: Array, pref: Array) -> Array:
        src, k = source_at(ell)  # (n_slots, n_k), (n_k,)
        # Sum each tracer's terms before squaring: the k integral is bilinear,
        # so this equals mixing the slot x slot spectra, at O(n_obs^2) per ell.
        obs = jax.ops.segment_sum(
            src * pref[:, None],
            segments,
            num_segments=n_obs,
            indices_are_sorted=True,
        )
        # Trapezoid weights on the uniform ln k grid.
        w = jnp.full(k.shape[-1], dlnk).at[jnp.array([0, -1])].multiply(0.5)
        weight = 4.0 * jnp.pi * state.primordial(k) * w
        return jnp.einsum("ik,jk->ij", obs * weight, obs)

    return spectra_at

r"""Integrator protocol: per-:math:`\ell` source terms for the model's :math:`\ell` map."""

from __future__ import annotations

from typing import Callable, Protocol, Sequence

import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
from corrtracers.terms import Term

#: One multipole to ``(sources, k)`` with shapes ``(n_slots, n_k)`` and ``(n_k,)``.
SourceFn = Callable[[Array], tuple[Array, Array]]


class Integrator(Protocol):
    r"""Turns radial windows into source terms :math:`S_a(\ell, k)`, one :math:`\ell` at a time.

    :class:`~corrtracers.Model` maps the returned function over :math:`\ell` in
    batches and reduces each multipole to observable spectra inside the map, so
    sources for all multipoles are never held at once.
    """

    #: ``True`` for the Limber approximation (selects the terms' Limber windows).
    is_limber: bool

    def prepare(self, grids: Grids) -> Grids:
        """Adjust the fixed grids at model construction (e.g. pad or add a k grid)."""
        ...

    def source_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> tuple[SourceFn, float]:
        r"""Per-:math:`\ell` source function and the :math:`\ln k` step.

        All :math:`\ell`-independent setup happens here, once per call of
        :meth:`~corrtracers.Model.cl`. The sources exclude the terms'
        ``ell_prefactor``, which the model applies.

        Parameters
        ----------
        win
            Windows of shape ``(n_slots, n_chi)`` on ``grids.chi``.
        terms
            The term of each slot.
        state
            Cosmological state for the current parameters.
        ells
            All multipoles of the model. Static: host-side setup may need concrete
            values (FFTLog places its bias inside the Mellin strip at the smallest
            :math:`\ell`), so they are never traced; the traced multipole is the
            argument of ``source_at``.
        grids
            The model's fixed grids.

        Returns
        -------
        source_at
            ``ell -> (sources, k)`` with shapes ``(n_slots, n_k)`` and ``(n_k,)``.
        dlnk
            Uniform :math:`\ln k` step of the k nodes.
        """
        ...

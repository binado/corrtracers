"""Limber approximation on a fixed k grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
from corrtracers.integrate.base import SourceFn, SpectraFn, spectra_from_sources
from corrtracers.terms import Term


@dataclass(frozen=True)
class Limber:
    r"""Limber approximation, :math:`\chi = (\ell + 1/2)/k`.

    With the shared :math:`4\pi \int d\ln k\, \Delta^2_R S_a S_b` convention, the source is

    .. math::

        S = \sqrt{\frac{\pi}{2(\ell+1/2)}}\,\frac{1}{k}\,
            W(\chi_{\ell k})\, z_{\mathrm{part}}\, k_{\mathrm{part}}\,
            k_{\mathrm{prefactor}}\, \ell_{\mathrm{prefactor}},

    which reproduces the usual :math:`2\pi^2 / ((\ell+1/2) k^2)` Limber weight.

    Terms with Bessel derivatives (``RSD``, ``Velocity``) have no simple Limber
    form and raise :class:`NotImplementedError`; use FFTLog for them.

    Parameters
    ----------
    n_k, k_min, k_max
        Size and range (1/Mpc) of the log-spaced k grid.
    """

    n_k: int = 1024
    k_min: float = 1e-4
    k_max: float = 100.0

    is_limber = True

    def k_grid(self) -> npt.NDArray:
        return np.geomspace(self.k_min, self.k_max, self.n_k)

    def prepare(self, grids: Grids) -> Grids:
        return grids.with_k(self.k_grid())

    def source_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> tuple[SourceFn, float]:
        r"""Per-:math:`\ell` Limber sources on the fixed k grid; see :class:`~corrtracers.integrate.Integrator`."""
        assert grids.chi is not None and grids.k is not None
        unsupported = sorted({type(t).__name__ for t in terms if t.derivative_order})
        if unsupported:
            raise NotImplementedError(
                f"Limber does not support Bessel-derivative terms ({', '.join(unsupported)}); "
                "use the FFTLog integrator."
            )
        chi = jnp.asarray(grids.chi)
        win = jnp.asarray(win)
        k = jnp.asarray(grids.k)

        # θ-dependent but ℓ-independent k amplitudes, computed once.
        k_parts = {
            kind: state.transfer_factors(kind)[0](k)
            for kind in {t.transfer for t in terms}
        }
        amp = jnp.stack(
            [k_parts[term.transfer] * term.k_prefactor(k, state) / k for term in terms]
        )  # (n_slots, n_k)

        def source_at(ell: Array) -> tuple[Array, Array]:
            ell_h = ell + 0.5
            # Windows interpolated onto χ = (ℓ + ½)/k; zero outside the tabulated range.
            w = jax.vmap(lambda w: jnp.interp(ell_h / k, chi, w, left=0.0, right=0.0))(
                win
            )
            return jnp.sqrt(jnp.pi / (2.0 * ell_h)) * w * amp, k

        dlnk = float(np.log(self.k_max / self.k_min) / (self.n_k - 1))
        return source_at, dlnk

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
        r"""Spectra from :meth:`source_fn`; see :class:`~corrtracers.integrate.Integrator`."""
        source_at, dlnk = self.source_fn(win, terms, state, ells, grids)
        return spectra_from_sources(source_at, dlnk, state, slot_obs, n_obs)

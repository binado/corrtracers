"""Limber approximation on a fixed k grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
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

    def k_grid(self) -> np.ndarray:
        return np.geomspace(self.k_min, self.k_max, self.n_k)

    def prepare(self, grids: Grids) -> Grids:
        return grids.with_k(self.k_grid())

    def sources(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: np.ndarray,
        grids: Grids,
    ) -> tuple[Array, Array, float]:
        """Return ``(sources, k, dlnk)`` with shapes ``(n_ell, n_slots, n_k)``,
        ``(n_ell, n_k)`` and a float."""
        assert grids.chi is not None and grids.k is not None
        unsupported = sorted({type(t).__name__ for t in terms if t.derivative_order})
        if unsupported:
            raise NotImplementedError(
                f"Limber does not support Bessel-derivative terms ({', '.join(unsupported)}); "
                "use the FFTLog integrator."
            )
        chi = jnp.asarray(grids.chi)
        k = jnp.asarray(grids.k)
        ell_h = jnp.asarray(ells + 0.5)[:, None]
        chi_lk = ell_h / k[None, :]  # (n_ell, n_k)
        k_b = jnp.broadcast_to(k, chi_lk.shape)

        # Windows interpolated onto χ_ℓk; zero outside the tabulated range.
        w_lk = jax.vmap(lambda w: jnp.interp(chi_lk, chi, w, left=0.0, right=0.0))(win)
        w_lk = jnp.moveaxis(w_lk, 0, 1)  # (n_ell, n_slots, n_k)

        norm = jnp.sqrt(jnp.pi / (2.0 * ell_h)) / k[None, :]
        k_parts: dict = {}
        out = []
        for s, term in enumerate(terms):
            if term.transfer not in k_parts:
                k_parts[term.transfer] = state.transfer_factors(term.transfer)[0](k)
            amp = norm * k_parts[term.transfer][None, :]
            amp = amp * term.k_prefactor(k_b, state)
            amp = amp * jnp.asarray(term.ell_prefactor(ells))[:, None]
            out.append(w_lk[:, s, :] * amp)
        dlnk = float(np.log(self.k_max / self.k_min) / (self.n_k - 1))
        return jnp.stack(out, axis=1), k_b, dlnk

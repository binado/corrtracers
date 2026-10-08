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
from corrtracers.integrate.base import SourceFn
from corrtracers.terms import Term


def bessel_stencil(ell: ArrayLike, order: int) -> dict[int, Array]:
    r"""Coefficients :math:`c_m` of :math:`j^{(n)}_\ell = \sum_m c_m(\ell)\, j_{\ell+m}`.

    From the recurrences
    :math:`(2\ell+1)\, j'_\ell = \ell\, j_{\ell-1} - (\ell+1)\, j_{\ell+1}` and

    .. math::

        j''_\ell = \frac{\ell(\ell-1)}{(2\ell-1)(2\ell+1)} j_{\ell-2}
            - \frac{2\ell^2+2\ell-1}{(2\ell-1)(2\ell+3)} j_\ell
            + \frac{(\ell+1)(\ell+2)}{(2\ell+1)(2\ell+3)} j_{\ell+2}.

    Coefficients of negative orders vanish (:math:`c_{-1} \propto \ell`,
    :math:`c_{-2} \propto \ell(\ell-1)`).

    Parameters
    ----------
    ell
        Multipole :math:`\ell \ge 0`.
    order
        Derivative order :math:`n \in \{0, 1, 2\}`.

    Returns
    -------
    dict
        ``{m: c_m}``: ``{0}``, ``{-1, 1}`` or ``{-2, 0, 2}`` for orders 0, 1, 2.
    """
    ell = jnp.asarray(ell, dtype=float)
    if order == 0:
        return {0: jnp.ones_like(ell)}
    if order == 1:
        return {-1: ell / (2 * ell + 1), 1: -(ell + 1) / (2 * ell + 1)}
    if order == 2:
        return {
            -2: ell * (ell - 1) / ((2 * ell - 1) * (2 * ell + 1)),
            0: -(2 * ell**2 + 2 * ell - 1) / ((2 * ell - 1) * (2 * ell + 3)),
            2: (ell + 1) * (ell + 2) / ((2 * ell + 1) * (2 * ell + 3)),
        }
    raise NotImplementedError(f"no Limber stencil for Bessel derivative order {order}")


@dataclass(frozen=True)
class Limber:
    r"""Limber approximation, :math:`\chi = (\ell + 1/2)/k`.

    With the shared :math:`4\pi \int d\ln k\, \Delta^2_R S_a S_b` convention, the source is

    .. math::

        S = \sqrt{\frac{\pi}{2(\ell+1/2)}}\,\frac{1}{k}\,
            W(\chi_{\ell k})\, z_{\mathrm{part}}\, k_{\mathrm{part}}\,
            k_{\mathrm{prefactor}}\, \ell_{\mathrm{prefactor}},

    which reproduces the usual :math:`2\pi^2 / ((\ell+1/2) k^2)` Limber weight.

    Terms with Bessel derivatives (``RSD``, ``Velocity``) use the extended Limber
    stencil of Tanidis & Camera (2019, arXiv:1902.07226): the derivative is
    expanded as :math:`j^{(n)}_\ell = \sum_m c^{(n)}_m(\ell)\, j_{\ell+m}` and each
    order is Limber-projected with its own :math:`\nu_m = \ell + m + 1/2`,

    .. math::

        \sqrt{\frac{\pi}{2(\ell+1/2)}}\, W(\chi_{\ell k}) \;\to\;
        \sum_m c^{(n)}_m(\ell) \sqrt{\frac{\pi}{2\nu_m}}\, W(\nu_m / k).

    The window rows already carry the transfer z-part (e.g. :math:`f D`), so the whole
    source is sampled at the shifted distances. The terms' ``ell_prefactor`` (the minus
    sign of ``RSD``) is still applied by the model. FFTLog remains the reference: the
    stencil is a near-cancellation and degrades at low :math:`\ell`, particularly for
    ``Velocity``.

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
        orders = [t.derivative_order for t in terms]
        # Static: which Bessel orders ℓ + m the slots need (raises for unsupported n).
        offsets = sorted({m for n in set(orders) for m in bessel_stencil(0.0, n)})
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
            coeffs = {n: bessel_stencil(ell, n) for n in set(orders)}
            src = jnp.zeros_like(amp)
            # jit unrolls this Python loop at trace time (at most 5 offsets).
            for m in offsets:
                nu = ell + m + 0.5
                # Windows interpolated onto χ = ν/k; zero outside the tabulated range.
                w = jax.vmap(lambda w: jnp.interp(nu / k, chi, w, left=0.0, right=0.0))(
                    win
                )
                # Orders ℓ + m < 0 have c_m = 0; guard ν ≤ 0 so 0 · NaN never appears.
                weight = jnp.where(
                    nu > 0, jnp.sqrt(jnp.pi / (2.0 * jnp.where(nu > 0, nu, 1.0))), 0.0
                )
                c = jnp.stack([coeffs[n].get(m, jnp.zeros(())) for n in orders])
                src = src + (c * weight)[:, None] * w
            return src * amp, k

        dlnk = float(np.log(self.k_max / self.k_min) / (self.n_k - 1))
        return source_at, dlnk

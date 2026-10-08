"""Limber approximation on the model's χ grid."""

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
    r"""Limber approximation, :math:`k = (\ell + 1/2)/\chi`, on the model's :math:`\chi` grid.

    With the shared :math:`4\pi \int d\ln k\, \Delta^2_R S_a S_b` convention, the source is

    .. math::

        S = \sqrt{\frac{\pi}{2(\ell+1/2)}}\,\frac{1}{k}\,
            W(\chi)\, z_{\mathrm{part}}\, k_{\mathrm{part}}\,
            k_{\mathrm{prefactor}}\, \ell_{\mathrm{prefactor}},

    which reproduces the usual :math:`2\pi^2 / ((\ell+1/2) k^2)` Limber weight.

    The nodes are the :math:`\chi` grid itself, :math:`k_i = (\ell + 1/2)/\chi_i`.
    The grid is log-spaced, so the :math:`\ln k` step is the :math:`\ln\chi` step at
    every :math:`\ell` and the windows are read at their own nodes. (A fixed k grid
    would sample :math:`W(\nu/k)` with a step of :math:`d\ln k` in :math:`\ln\chi`
    and alias windows narrower than that step into :math:`\ell`-to-:math:`\ell`
    noise.)

    Terms with Bessel derivatives (``RSD``, ``Velocity``) use the extended Limber
    stencil of Tanidis & Camera (2019, arXiv:1902.07226): the derivative is
    expanded as :math:`j^{(n)}_\ell = \sum_m c^{(n)}_m(\ell)\, j_{\ell+m}` and each
    order is Limber-projected with its own :math:`\nu_m = \ell + m + 1/2`,

    .. math::

        \sqrt{\frac{\pi}{2(\ell+1/2)}}\, W(\chi) \;\to\;
        \sum_m c^{(n)}_m(\ell) \sqrt{\frac{\pi}{2\nu_m}}\, W(\nu_m / k).

    The shifted distances :math:`\chi\,\nu_m/\nu` fall between the :math:`\chi`
    nodes and are read from a :math:`C^1` cubic Hermite interpolant in
    :math:`\ln\chi`: at high :math:`\ell` the shifts drop below the grid step, where
    second differences of a linear interpolant would vanish inside cells and spike
    at nodes. (Integrating by parts onto :math:`W^{(n)}` avoids the shifts, but its
    :math:`(\chi/\nu)^n W^{(n)}` diverges at low :math:`\ell` for windows with sharp
    edges, where the stencil stays bounded.)
    The window rows already carry the transfer z-part (e.g. :math:`f D`), so the
    whole source is sampled at the shifted distances. The terms' ``ell_prefactor``
    (the minus sign of ``RSD``) is still applied by the model. FFTLog remains the
    reference: the stencil is a near-cancellation, projected RSD is
    :math:`\mathcal{O}(\ell^{-2})` of density, and Limber needs
    :math:`\ell \gg 1/\sigma_{\ln\chi}` for windows with edges of width
    :math:`\sigma_{\ln\chi}`.

    The :math:`\ell`-independent k amplitudes are tabulated once on ``n_k`` points
    over :math:`[\nu_{\min}/\chi_{\max}, \nu_{\max}/\chi_{\min}]` and interpolated
    in :math:`\ln k`.

    Parameters
    ----------
    n_k
        Size of the log-spaced amplitude table.
    """

    n_k: int = 1024

    is_limber = True

    def prepare(self, grids: Grids) -> Grids:
        return grids

    def source_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> tuple[SourceFn, float]:
        r"""Per-:math:`\ell` Limber sources; see :class:`~corrtracers.integrate.Integrator`."""
        assert grids.chi is not None
        chi = np.asarray(grids.chi)
        dlnchi = float(np.log(chi[1] / chi[0]))
        nu = np.asarray(ells, dtype=float) + 0.5
        k_tab = jnp.asarray(
            np.geomspace(nu.min() / chi[-1], nu.max() / chi[0], self.n_k)
        )

        # θ-dependent but ℓ-independent k amplitudes, computed once.
        k_parts = {
            kind: state.transfer_factors(kind)[0](k_tab)
            for kind in {t.transfer for t in terms}
        }
        amp_tab = jnp.stack(
            [k_parts[t.transfer] * t.k_prefactor(k_tab, state) / k_tab for t in terms]
        )  # (n_slots, n_k)
        ln_k_tab = jnp.log(k_tab)

        orders = [t.derivative_order for t in terms]
        # Static: which Bessel orders ℓ + m the slots need (raises for unsupported n).
        offsets = sorted({m for n in set(orders) for m in bessel_stencil(0.0, n)})
        chi_desc = jnp.asarray(chi[::-1])  # so k ascends
        win = jnp.asarray(win)
        dwin = jnp.asarray(jnp.gradient(win, dlnchi, axis=-1))
        ln_chi0 = float(np.log(chi[0]))

        def source_at(ell: Array) -> tuple[Array, Array]:
            k = (ell + 0.5) / chi_desc
            amp = jax.vmap(lambda a: jnp.interp(jnp.log(k), ln_k_tab, a))(amp_tab)
            coeffs = {n: bessel_stencil(ell, n) for n in set(orders)}
            src = jnp.zeros_like(amp)
            # jit unrolls this Python loop at trace time (at most 5 offsets).
            for m in offsets:
                nu_m = ell + m + 0.5
                # Orders ℓ + m < 0 have c_m = 0; guard ν ≤ 0 so 0 · NaN never appears.
                pos = nu_m > 0
                nu_safe = jnp.where(pos, nu_m, 1.0)
                weight = jnp.where(pos, jnp.sqrt(jnp.pi / (2.0 * nu_safe)), 0.0)
                # m = 0 reads the χ nodes; other orders interpolate, zero outside.
                t = (jnp.log(nu_safe / k) - ln_chi0) / dlnchi
                w = _hermite(t, win, dwin, dlnchi)
                c = jnp.stack([coeffs[n].get(m, jnp.zeros(())) for n in orders])
                src = src + (c * weight)[:, None] * w
            return src * amp, k

        return source_at, dlnchi


def _hermite(t: Array, w: Array, dw: Array, h: float) -> Array:
    r"""Cubic Hermite interpolation of rows ``w`` on a uniform grid, zero outside.

    ``t`` is the fractional node index and ``dw`` the slopes per unit of the grid
    variable (step ``h``). The interpolant is :math:`C^1`, so second differences
    on scales below ``h`` converge to the window's curvature, unlike linear
    interpolation, whose second differences vanish inside cells and spike at nodes.
    """
    n = w.shape[-1]
    i = jnp.clip(jnp.floor(t).astype(int), 0, n - 2)
    s = t - i
    s2, s3 = s * s, s * s * s
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    out = (
        h00 * w[:, i] + h10 * h * dw[:, i] + h01 * w[:, i + 1] + h11 * h * dw[:, i + 1]
    )
    return jnp.where((t >= 0) & (t <= n - 1), out, 0.0)

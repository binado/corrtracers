"""Limber approximation on the model's χ grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike

from corrtracers.integrate.base import (
    TransferFn,
    WindowFn,
    flatten_terms,
    map_ells,
    pair_spectra,
    trapezoid_weights,
    validate_batch_size,
    validate_redshift_range,
)
from corrtracers.terms import TERMS
from corrtracers.transfers import linear_fields
from corrtracers.utils.interpolate import hermite_cubic_shift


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


@dataclass(frozen=True, kw_only=True)
class Limber:
    r"""Limber approximation, :math:`k = (\ell + 1/2)/\chi`, on a log-spaced :math:`\chi` grid.

    With the shared :math:`4\pi \int d\ln k\, \Delta^2_R S_a S_b` convention, the source is

    .. math::

        S = \sqrt{\frac{\pi}{2(\ell+1/2)}}\,\frac{1}{k}\,
            W(\chi)\, T(k)\, L(\ell),

    which reproduces the usual :math:`2\pi^2 / ((\ell+1/2) k^2)` Limber weight.

    The nodes are ``n_chi`` log-spaced distances over the model's ``chi_range``,
    :math:`k_i = (\ell + 1/2)/\chi_i`.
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

    The :math:`m = 0` order reads the windows at their nodes. On the log-spaced
    grid the other orders' distances :math:`\chi\,\nu_m/\nu` are every node shifted
    by the same :math:`\ln(\nu_m/\nu)/\Delta\ln\chi` nodes, which fall between the
    nodes and are read from a :math:`C^1` cubic Hermite interpolant in
    :math:`\ln\chi` with weights shared by all nodes
    (:func:`~corrtracers.utils.interpolate.hermite_cubic_shift`), so the windows
    are combined as shifted slices rather than gathered per node, which is what
    keeps ``jax.jacfwd`` cheap. At high :math:`\ell` the shifts drop below the grid step, where
    second differences of a linear interpolant would vanish inside cells and spike
    at nodes. (Integrating by parts onto :math:`W^{(n)}` avoids the shifts, but its
    :math:`(\chi/\nu)^n W^{(n)}` diverges at low :math:`\ell` for windows with sharp
    edges, where the stencil stays bounded.)
    The window rows already carry the growth part of the transfer (e.g. :math:`f D`), so the
    whole source is sampled at the shifted distances. The terms' :math:`\ell` factors
    multiply the sources. FFTLog remains the
    reference: the stencil is a near-cancellation, projected RSD is
    :math:`\mathcal{O}(\ell^{-2})` of density, and Limber needs
    :math:`\ell \gg 1/\sigma_{\ln\chi}` for windows with edges of width
    :math:`\sigma_{\ln\chi}`.

    The :math:`\ell`-independent k amplitudes are tabulated once on ``n_k`` points
    over :math:`[\nu_{\min}/\chi_{\max}, \nu_{\max}/\chi_{\min}]` and interpolated
    in :math:`\ln k`.

    Parameters
    ----------
    zmax
        Upper redshift edge of the :math:`\chi` grid; every window must have
        vanished by then (checked by :class:`~corrtracers.Model` at the fiducial).
        For luminosity-distance tracers leave headroom for the window moving
        outward with :math:`\theta`.
    zmin
        Lower redshift edge of the :math:`\chi` grid.
    n_k
        Size of the log-spaced amplitude table.
    n_chi
        Number of log-spaced :math:`\chi` nodes over the model's ``chi_range``.
    ell_batch_size
        Multipoles processed at once inside a ``jax.lax.map``; peak memory scales
        with ``ell_batch_size * n_terms * n_chi``. The map body is checkpointed,
        as for :class:`~corrtracers.integrate.FFTLog`.
    """

    zmax: float
    zmin: float = 1e-3
    n_k: int = 1024
    n_chi: int = 2048
    ell_batch_size: int = 32

    def __post_init__(self) -> None:
        validate_redshift_range(self.zmin, self.zmax)
        validate_batch_size(self.ell_batch_size)

    def spectra(
        self,
        terms: Sequence[Sequence[str]],
        windows: WindowFn,
        transfers: TransferFn,
        pref: npt.ArrayLike,
        ells: npt.NDArray,
        chi_range: tuple[float, float],
        cosmology: Perturbations,
        k_range: tuple[float, float],
    ) -> Array:
        r"""Limber spectra on the :math:`\chi` nodes; see :class:`~corrtracers.integrate.Integrator`."""
        flat, obs_index = flatten_terms(terms)
        chi = np.geomspace(*chi_range, self.n_chi)
        win = jnp.concatenate(list(windows(jnp.asarray(chi))), axis=0)
        dlnchi = float(np.log(chi[1] / chi[0]))
        nu = np.asarray(ells, dtype=float) + 0.5
        k_tab = jnp.asarray(
            np.geomspace(nu.min() / chi[-1], nu.max() / chi[0], self.n_k)
        )

        # θ-dependent but ℓ-independent k amplitudes, computed once.
        amp_tab = (
            jnp.concatenate(list(transfers(linear_fields(cosmology, k_tab, k_range))))
            / k_tab
        )  # (n_terms, n_k)
        ln_k_tab = jnp.log(k_tab)

        orders = [TERMS[name].bessel_derivative for name in flat]
        # Static: which Bessel orders ℓ + m the terms need (raises for unsupported n).
        offsets = sorted({m for n in set(orders) for m in bessel_stencil(0.0, n)})
        chi_desc = jnp.asarray(chi[::-1])  # so k ascends
        win_desc = win[:, ::-1]
        shifts = [m for m in offsets if m != 0]
        if shifts:
            # ν_m/ν shifts every node by the same ln(ν_m/ν)/dlnχ; pad by the largest.
            nu_shift = nu[:, None] + np.asarray(shifts)
            nu_shift = np.where(nu_shift > 0, nu_shift, 1.0)
            ln_ratio = np.abs(np.log(nu_shift / nu[:, None])).max()
            pad = int(np.ceil(ln_ratio / dlnchi)) + 1
            dwin = jnp.asarray(jnp.gradient(win, dlnchi, axis=-1))
            win_pad, dwin_pad = (
                jnp.pad(x, ((0, 0), (pad, pad + 1))) for x in (win, dwin)
            )

        weights = trapezoid_weights(self.n_chi, dlnchi)

        def one_ell(ell: Array, pref: Array) -> Array:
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
                proj = jnp.where(pos, jnp.sqrt(jnp.pi / (2.0 * nu_safe)), 0.0)
                # χ' = χ ν_m/ν: m = 0 reads the nodes, other orders a constant shift.
                if m == 0:
                    w = win_desc
                else:
                    delta = jnp.log(nu_safe / (ell + 0.5)) / dlnchi
                    w = hermite_cubic_shift(win_pad, dwin_pad, delta, dlnchi, pad)
                    w = w[:, ::-1]
                c = jnp.stack([coeffs[n].get(m, jnp.zeros(())) for n in orders])
                src = src + (c * proj)[:, None] * w
            weight = 4.0 * jnp.pi * cosmology.primordial_power_spectrum(k) * weights
            return pair_spectra(src * amp, pref, obs_index, len(terms), weight)

        return map_ells(one_ell, ells, pref, self.ell_batch_size)

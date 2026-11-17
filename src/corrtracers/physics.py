r"""Radial windows of the individual physical contributions, as pure functions.

Every function returns the full radial amplitude :math:`W(\chi)` of one term on a
:math:`\chi` grid, with the redshift part of the linear transfer (growth) already
included, so that the angular spectrum of a term is

.. math::

    \Delta_\ell(k) = L(\ell)\, T(k) \int d\chi\, W(\chi)\, j_\ell^{(n)}(k\chi),

with :math:`T(k)` from :mod:`corrtracers.transfers`. Nothing here knows about
tracers: the same functions serve number counts binned in redshift or in
luminosity distance. Distances are in Mpc and :math:`H` in 1/Mpc (:math:`c = 1`).
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def density(sel: ArrayLike, bias: ArrayLike, growth: ArrayLike) -> Array:
    r"""Intrinsic clustering :math:`b(z)\, D(z)\, dN/d\chi`."""
    return jnp.asarray(bias) * jnp.asarray(growth) * jnp.asarray(sel)


def rsd(sel: ArrayLike, growth_rate: ArrayLike, growth: ArrayLike) -> Array:
    r"""Kaiser redshift-space distortions :math:`-f(z)\, D(z)\, dN/d\chi`.

    Pair with ``bessel_derivative = 2`` and the matter transfer: the term is
    :math:`-f D\, T_\delta(k)\, j''_\ell(k\chi)`.
    """
    return -jnp.asarray(growth_rate) * jnp.asarray(growth) * jnp.asarray(sel)


def png(sel: ArrayLike, fnl: ArrayLike, bphi: ArrayLike) -> Array:
    r"""Local primordial non-Gaussianity :math:`(3/5)\, f_{\mathrm{NL}}\, b_\phi\, dN/d\chi`.

    Pair with the unit (primordial curvature) transfer.
    """
    return (3.0 / 5.0) * jnp.asarray(fnl) * jnp.asarray(bphi) * jnp.asarray(sel)


def velocity(
    sel: ArrayLike,
    hubble: ArrayLike,
    growth_rate: ArrayLike,
    growth: ArrayLike,
    z: ArrayLike,
) -> Array:
    r"""Radial peculiar velocity :math:`[a H f D]\, dN/d\chi`.

    Pair with ``bessel_derivative = 1`` and the velocity transfer
    :math:`T_\delta / k`.
    """
    z = jnp.asarray(z)
    return (
        jnp.asarray(hubble)
        * jnp.asarray(growth_rate)
        * jnp.asarray(growth)
        / (1.0 + z)
        * jnp.asarray(sel)
    )


def lensing_efficiency(chi: ArrayLike, sel: ArrayLike) -> Array:
    r"""Lensing efficiency :math:`g(\chi) = \int_\chi n(\chi')(1 - \chi/\chi')\, d\chi'` of a source population.

    Computed as :math:`N_{\ge}(\chi) - \chi M_{\ge}(\chi)` from two reverse cumulative trapezoid sums
    on the fixed :math:`\chi` grid (:math:`O(n_\chi)`), with :math:`n = \mathrm{sel}`
    (:math:`dN/d\chi`) and :math:`M_{\ge} = \int_\chi n/\chi'`.
    """
    chi = jnp.asarray(chi)
    sel = jnp.asarray(sel)
    dchi = jnp.diff(chi)

    def reverse_cumulative(f: ArrayLike) -> Array:
        f = jnp.asarray(f)
        area = 0.5 * (f[1:] + f[:-1]) * dchi
        tail = jnp.cumsum(area[::-1])[::-1]
        return jnp.concatenate([tail, jnp.zeros(1)])

    return reverse_cumulative(sel) - chi * reverse_cumulative(sel / chi)


def cmb_efficiency(chi: ArrayLike, chi_star: ArrayLike) -> Array:
    r"""Single-source-plane efficiency :math:`(\chi_* - \chi)/\chi_*\, \Theta(\chi_* - \chi)`.

    The step is continuous (the efficiency vanishes linearly at :math:`\chi_*`);
    the double ``where`` keeps gradients away from a NaN branch.
    """
    chi = jnp.asarray(chi)
    chi_star = jnp.asarray(chi_star)
    inside = chi < chi_star
    efficiency = jnp.where(inside, chi_star - jnp.where(inside, chi, 0.0), 0.0)
    return efficiency / chi_star


def convergence(
    chi: ArrayLike, efficiency: ArrayLike, z: ArrayLike, growth: ArrayLike
) -> Array:
    r"""Weyl-potential projection :math:`(1 + z)\, D(z)\, g(\chi) / \chi`.

    The physical window of every lensing-like term (CMB convergence, galaxy
    shear, magnification). Pair with ``chi_power = -1`` and the Weyl transfer.
    """
    z = jnp.asarray(z)
    return (1.0 + z) * jnp.asarray(growth) * jnp.asarray(efficiency) / jnp.asarray(chi)

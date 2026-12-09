r"""Radial windows of the individual physical contributions, as pure functions.

Every function returns the full radial amplitude :math:`W(\chi)` of one term on a
:math:`\chi` grid, with the redshift part of the linear transfer (growth) already
included, so that the angular spectrum of a term is

.. math::

    \Delta_\ell(k) = L(\ell)\, T(k) \int d\chi\, W(\chi)\, j_\ell^{(n)}(k\chi),

with :math:`T(k)` from :mod:`corrtracers.transfers`. Nothing here knows about
tracers. Number counts binned in redshift and in luminosity distance share
:func:`density`, :func:`png` and :func:`convergence`; distortions and lensing
efficiency have distance-space variants (:func:`lsd`,
:func:`distance_lensing_beta`, :func:`distance_lensing_efficiency`). Distances are in Mpc and :math:`H` in 1/Mpc (:math:`c = 1`).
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


def _reverse_cumulative(chi: Array, f: Array) -> Array:
    r"""Reverse cumulative trapezoid integral :math:`\int_\chi^{\chi_{\max}} f(\chi')\, d\chi'`."""
    dchi = jnp.diff(chi)
    area = 0.5 * (f[1:] + f[:-1]) * dchi
    tail = jnp.cumsum(area[::-1])[::-1]
    return jnp.concatenate([tail, jnp.zeros(1)])


def lensing_efficiency(chi: ArrayLike, sel: ArrayLike) -> Array:
    r"""Lensing efficiency :math:`g(\chi) = \int_\chi n(\chi')(1 - \chi/\chi')\, d\chi'` of a source population.

    Computed as :math:`N_{\ge}(\chi) - \chi M_{\ge}(\chi)` from two reverse cumulative trapezoid sums
    on the fixed :math:`\chi` grid (:math:`O(n_\chi)`), with :math:`n = \mathrm{sel}`
    (:math:`dN/d\chi`) and :math:`M_{\ge} = \int_\chi n/\chi'`.
    """
    chi = jnp.asarray(chi)
    sel = jnp.asarray(sel)
    return _reverse_cumulative(chi, sel) - chi * _reverse_cumulative(chi, sel / chi)


def distance_gamma(chi: ArrayLike, hubble: ArrayLike, z: ArrayLike) -> Array:
    r"""Luminosity-distance-space factor :math:`\gamma(\chi) = \chi\mathcal{H}/(1 + \chi\mathcal{H})` with :math:`\mathcal{H} = H / (1 + z)`."""
    chi_ch = jnp.asarray(chi) * jnp.asarray(hubble) / (1.0 + jnp.asarray(z))
    return chi_ch / (1.0 + chi_ch)


def lsd(
    sel: ArrayLike, growth_rate: ArrayLike, growth: ArrayLike, gamma: ArrayLike
) -> Array:
    r"""Luminosity-distance-space distortions :math:`-2\gamma(z)\, f(z)\, D(z)\, dN/d\chi`.

    Pair with ``bessel_derivative = 2`` and the matter transfer: the term is
    :math:`-2\gamma f D\, T_\delta(k)\, j''_\ell(k\chi)` (Pedrotti et al. 2025,
    arXiv:2504.10482, Eq. A.8; Fonseca et al. 2023, arXiv:2304.14253, Eq. 2.64b).
    """
    return (
        -2.0
        * jnp.asarray(gamma)
        * jnp.asarray(growth_rate)
        * jnp.asarray(growth)
        * jnp.asarray(sel)
    )


def distance_lensing_beta(
    gamma: ArrayLike, hubble_prime_ratio: ArrayLike, s: ArrayLike, be: ArrayLike
) -> Array:
    r"""Luminosity-distance-space lensing coefficient :math:`\beta(\chi)`.

    Evaluates the singularity-free (:math:`\chi \to 0`-safe) identity using
    :math:`\gamma / (\chi\mathcal{H}) = 1 - \gamma`,

    .. math::

        \beta = 3 - 5s - 4\gamma + \gamma^2\left(1 + \frac{\mathcal{H}'}{\mathcal{H}^2}\right) - \gamma b_e
        = 1 - 5s + \gamma\left[\frac{2}{\chi\mathcal{H}} + \gamma\left(\frac{\mathcal{H}'}{\mathcal{H}^2} - \frac{1}{\chi\mathcal{H}}\right) - 1 - b_e\right],

    where ``hubble_prime_ratio`` is :math:`\mathcal{H}'/\mathcal{H}^2 = 1 + \dot{H}/H^2`
    and :math:`b_e` is the evolution bias, following Fonseca et al. (2023,
    arXiv:2304.14253; Erratum JCAP 06 (2024) E02).
    """
    gamma = jnp.asarray(gamma)
    return (
        3.0
        - 5.0 * jnp.asarray(s)
        - 4.0 * gamma
        + gamma**2 * (1.0 + jnp.asarray(hubble_prime_ratio))
        - gamma * jnp.asarray(be)
    )


def distance_lensing_efficiency(
    chi: ArrayLike, sel: ArrayLike, gamma: ArrayLike, beta: ArrayLike
) -> Array:
    r"""Luminosity-distance-space lensing efficiency :math:`g_{\mathrm{LDS}}(\chi)`.

    Computes

    .. math::

        g_{\mathrm{LDS}}(\chi) = \int_\chi n(\chi')\left[
            \left(1 - \frac{\chi}{\chi'}\right)(\beta(\chi') - 2)
            + \frac{\chi}{\chi'}(1 - \gamma(\chi'))
        \right] d\chi'

    in :math:`O(n_\chi)` via reverse cumulative trapezoid sums. Pair with
    :func:`convergence` and :math:`L(\ell) = -\ell(\ell + 1)` (Pedrotti et al.
    2025, arXiv:2504.10482, Eq. A.6).
    """
    chi = jnp.asarray(chi)
    sel = jnp.asarray(sel)
    gamma = jnp.asarray(gamma)
    beta = jnp.asarray(beta)
    return _reverse_cumulative(chi, sel * (beta - 2.0)) - chi * _reverse_cumulative(
        chi, sel * (beta + gamma - 3.0) / chi
    )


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

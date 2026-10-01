"""Eisenstein & Hu (1998) transfer function with baryon wiggles, in JAX."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Mapping

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.cosmology.background import omega_matter
from corrtracers.cosmology.growth import growth_md

_PIVOT = 0.05  # 1/Mpc
_LNA_COARSE = np.linspace(np.log(1e-4), 0.0, 512)


def _t0(q: ArrayLike, alpha: ArrayLike, beta: ArrayLike) -> Array:
    """EH98 Eqs. 19-20."""
    c = 14.2 / alpha + 386.0 / (1.0 + 69.9 * q**1.08)
    lg = jnp.log(jnp.e + 1.8 * beta * q)
    return lg / (lg + c * q**2)


def eh98_transfer(
    k: ArrayLike, omega_b: ArrayLike, omega_m_h2: ArrayLike, t_cmb: float = 2.7255
) -> Array:
    r"""Matter transfer function ``T(k)`` of EH98 (:math:`\to 1` as :math:`k \to 0`).

    Parameters
    ----------
    k
        Wavenumbers in 1/Mpc.
    omega_b
        Physical baryon density :math:`\Omega_b h^2`.
    omega_m_h2
        Physical matter density :math:`\Omega_m h^2`.
    t_cmb
        CMB temperature in K.
    """
    wm, wb = omega_m_h2, omega_b
    theta = t_cmb / 2.7
    fb = wb / wm
    fc = 1.0 - fb

    z_eq = 2.50e4 * wm * theta**-4
    k_eq = 7.46e-2 * wm * theta**-2
    b1 = 0.313 * wm**-0.419 * (1.0 + 0.607 * wm**0.674)
    b2 = 0.238 * wm**0.223
    z_d = 1291.0 * wm**0.251 / (1.0 + 0.659 * wm**0.828) * (1.0 + b1 * wb**b2)

    def r_ratio(z: ArrayLike) -> Array:
        return jnp.asarray(31.5 * wb * theta**-4 * (1000.0 / z))

    r_d, r_eq = r_ratio(z_d), r_ratio(z_eq)
    s = (
        2.0
        / (3.0 * k_eq)
        * jnp.sqrt(6.0 / r_eq)
        * jnp.log((jnp.sqrt(1.0 + r_d) + jnp.sqrt(r_d + r_eq)) / (1.0 + jnp.sqrt(r_eq)))
    )
    k_silk = 1.6 * wb**0.52 * wm**0.73 * (1.0 + (10.4 * wm) ** -0.95)

    q = k / (13.41 * k_eq)
    ks = k * s

    # CDM part
    a1 = (46.9 * wm) ** 0.670 * (1.0 + (32.1 * wm) ** -0.532)
    a2 = (12.0 * wm) ** 0.424 * (1.0 + (45.0 * wm) ** -0.582)
    alpha_c = a1**-fb * a2 ** (-(fb**3))
    b1c = 0.944 / (1.0 + (458.0 * wm) ** -0.708)
    b2c = (0.395 * wm) ** -0.0266
    beta_c = 1.0 / (1.0 + b1c * (fc**b2c - 1.0))
    f = 1.0 / (1.0 + (ks / 5.4) ** 4)
    t_c = f * _t0(q, 1.0, beta_c) + (1.0 - f) * _t0(q, alpha_c, beta_c)

    # Baryon part
    y = (1.0 + z_eq) / (1.0 + z_d)
    sqy = jnp.sqrt(1.0 + y)
    g = y * (-6.0 * sqy + (2.0 + 3.0 * y) * jnp.log((sqy + 1.0) / (sqy - 1.0)))
    alpha_b = 2.07 * k_eq * s * (1.0 + r_d) ** -0.75 * g
    beta_b = 0.5 + fb + (3.0 - 2.0 * fb) * jnp.sqrt((17.2 * wm) ** 2 + 1.0)
    beta_node = 8.41 * wm**0.435
    s_tilde = s / (1.0 + (beta_node / ks) ** 3) ** (1.0 / 3.0)
    x = k * s_tilde
    j0 = jnp.sinc(x / jnp.pi)
    t_b = (
        _t0(q, 1.0, 1.0) / (1.0 + (ks / 5.2) ** 2)
        + alpha_b / (1.0 + (beta_b / ks) ** 3) * jnp.exp(-((k / k_silk) ** 1.4))
    ) * j0
    return fb * t_b + fc * t_c


@partial(register_dataclass, data_fields=[], meta_fields=["t_cmb", "m_nu", "k_range"])
@dataclass(frozen=True)
class EisensteinHu:
    r"""Analytic linear ``P(k)`` from the EH98 fitting formula.

    Normalised through ``A_s``: with :math:`T_{\mathrm{EH}} \to 1` at low ``k``,

    .. math::

        P = \frac{2\pi^2}{k^3} \Delta^2_R(k)
            \left[\frac{2}{5} \frac{k^2 T_{\mathrm{EH}} D_{\mathrm{md}}(0)}
            {\Omega_m H_0^2}\right]^2.

    Neutrino masses are ignored by the fit; ``m_nu`` only shifts :math:`\Omega_m`.

    Parameters
    ----------
    t_cmb
        CMB temperature in K.
    m_nu
        Fixed neutrino mass sum in eV, treated as matter.
    """

    t_cmb: float = 2.7255
    m_nu: float = 0.0
    k_range: tuple[float, float] = (1e-5, 1e3)

    def __call__(self, cosmo: Mapping[str, ArrayLike], k: ArrayLike) -> Array:
        omega_b, omega_cdm, h = cosmo["omega_b"], cosmo["omega_cdm"], cosmo["h"]
        n_s, a_s = cosmo["n_s"], jnp.exp(cosmo["ln10As"]) * 1e-10
        omega_m = omega_matter(omega_b, omega_cdm, h, self.m_nu)
        omega_m_h2 = omega_m * h**2
        h0 = h * 100.0 / SPEED_OF_LIGHT
        d_md0 = growth_md(jnp.asarray(_LNA_COARSE), omega_m)[0][-1]
        t = eh98_transfer(k, omega_b, omega_m_h2, self.t_cmb)
        delta_r2 = a_s * (k / _PIVOT) ** (n_s - 1.0)
        delta = 0.4 * k**2 * t * d_md0 / (omega_m * h0**2)
        return 2.0 * jnp.pi**2 / k**3 * delta_r2 * delta**2

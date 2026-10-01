r"""Flat-:math:`\Lambda`CDM background on a fixed ``ln a`` grid.

Units: distances in Mpc, wavenumbers in 1/Mpc and ``H`` in 1/Mpc (``c = 1``).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.constants import SPEED_OF_LIGHT

# Ω_γ h² for T_cmb = 2.7255 K; scales as T⁴.
_OMEGA_GAMMA_H2_REF = 2.4728e-5
_T_CMB_REF = 2.7255
_NEUTRINO_FACTOR = 7.0 / 8.0 * (4.0 / 11.0) ** (4.0 / 3.0)
# ω_ν = Σm_ν / 93.14 eV for fixed-mass neutrinos treated as matter.
_EV_PER_OMEGA_NU_H2 = 93.14


def cumulative_simpson(y: ArrayLike, dx: ArrayLike) -> Array:
    """Cumulative integral on a uniform grid, third-order accurate per interval.

    Each interval uses the quadratic through three neighbouring nodes (the
    forward stencil for the first interval, the centred one after that), so the
    result is exact for quadratics and differentiable in ``y``. Returns an array
    of the same length as ``y`` that starts at zero.
    """
    y = jnp.asarray(y)
    first = (5.0 * y[0] + 8.0 * y[1] - y[2]) * dx / 12.0
    rest = (-y[:-2] + 8.0 * y[1:-1] + 5.0 * y[2:]) * dx / 12.0
    return jnp.concatenate(
        [jnp.zeros(1), jnp.cumsum(jnp.concatenate([first[None], rest]))]
    )


def omega_radiation(h: ArrayLike, t_cmb: float, n_eff: float) -> Array:
    r"""Photons plus ``n_eff`` massless neutrino species, :math:`\Omega_r`."""
    omega_gamma_h2 = _OMEGA_GAMMA_H2_REF * (t_cmb / _T_CMB_REF) ** 4
    return jnp.asarray(omega_gamma_h2 * (1.0 + _NEUTRINO_FACTOR * n_eff) / h**2)


def omega_matter(
    omega_b: ArrayLike, omega_cdm: ArrayLike, h: ArrayLike, m_nu: float
) -> Array:
    r""":math:`\Omega_m` including the fixed-mass neutrinos, which are treated as matter."""
    return jnp.asarray((omega_b + omega_cdm + m_nu / _EV_PER_OMEGA_NU_H2) / h**2)


@register_dataclass
@dataclass(frozen=True)
class Background:
    """Expansion history on the fixed grid ``lna``.

    ``chi_grid`` holds the comoving distance to ``z = 0`` at each grid node, so
    it is decreasing in ``lna``.
    """

    lna: Array
    chi_grid: Array
    h: Array
    omega_m: Array
    omega_r: Array

    @classmethod
    def build(
        cls,
        lna: ArrayLike,
        *,
        omega_b: ArrayLike,
        omega_cdm: ArrayLike,
        h: ArrayLike,
        t_cmb: float,
        n_eff: float,
        m_nu: float,
    ) -> Background:
        lna = jnp.asarray(lna)
        h = jnp.asarray(h)
        omega_m = omega_matter(omega_b, omega_cdm, h, m_nu)
        omega_r = omega_radiation(h, t_cmb, n_eff)
        bg = cls(
            lna=lna, chi_grid=jnp.zeros_like(lna), h=h, omega_m=omega_m, omega_r=omega_r
        )
        a = jnp.exp(lna)
        # χ(a) = ∫_a^1 d ln a' / (a' H)
        integrand = 1.0 / (a * bg._H_of_a(a))
        cum = cumulative_simpson(integrand, lna[1] - lna[0])
        chi_grid = cum[-1] - cum
        return cls(lna=lna, chi_grid=chi_grid, h=h, omega_m=omega_m, omega_r=omega_r)

    @property
    def H0(self) -> Array:
        """Hubble constant in 1/Mpc."""
        return self.h / SPEED_OF_LIGHT * 100.0

    def E(self, z: ArrayLike) -> Array:
        r"""Dimensionless expansion rate ``H(z) / H0`` for flat :math:`\Lambda`CDM + radiation."""
        return self._E_of_a(1.0 / (1.0 + z))

    def H(self, z: ArrayLike) -> Array:
        """Hubble rate in 1/Mpc."""
        return self.H0 * self.E(z)

    def _E_of_a(self, a: ArrayLike) -> Array:
        omega_l = 1.0 - self.omega_m - self.omega_r
        return jnp.sqrt(self.omega_r * a**-4 + self.omega_m * a**-3 + omega_l)

    def _H_of_a(self, a: ArrayLike) -> Array:
        return self.H0 * self._E_of_a(a)

    def chi(self, z: ArrayLike) -> Array:
        """Comoving distance in Mpc."""
        return jnp.interp(-jnp.log1p(z), self.lna, self.chi_grid)

    def z_of_chi(self, chi: ArrayLike) -> Array:
        """Inverse of :meth:`chi`; clamps to the tabulated range."""
        # chi_grid decreases with lna, so flip to get increasing abscissae.
        lna = jnp.interp(chi, self.chi_grid[::-1], self.lna[::-1])
        return jnp.expm1(-lna)

    def z_star(self, omega_b: ArrayLike, omega_m_h2: ArrayLike) -> Array:
        """Redshift of decoupling from the Hu & Sugiyama (1996) fitting formula."""
        omega_b = jnp.asarray(omega_b)
        omega_m_h2 = jnp.asarray(omega_m_h2)
        g1 = 0.0783 * omega_b**-0.238 / (1.0 + 39.5 * omega_b**0.763)
        g2 = 0.560 / (1.0 + 21.1 * omega_b**1.81)
        return 1048.0 * (1.0 + 0.00124 * omega_b**-0.738) * (1.0 + g1 * omega_m_h2**g2)

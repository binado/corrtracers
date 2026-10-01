r"""Linear growth of matter perturbations in flat :math:`\Lambda`CDM.

:math:`D(a) \propto H(a) \int_0^a da' / (a' H(a'))^3` is evaluated by a cumulative
integral on the same ``ln a`` grid as the background, starting from the analytic
matter-era value at ``a_min``.

Radiation is neglected in the growth integral: ``H`` here is the matter +
:math:`\Lambda` expansion rate with :math:`\Omega_\Lambda = 1 - \Omega_m`. The error is
negligible for :math:`a \gg a_{\mathrm{eq}}` and the normalisations below absorb the
constant offset.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.cosmology.background import cumulative_simpson


def _E_growth(a: ArrayLike, omega_m: ArrayLike) -> Array:
    return jnp.sqrt(omega_m * a**-3 + (1.0 - omega_m))


def growth_md(lna: ArrayLike, omega_m: ArrayLike) -> tuple[Array, Array]:
    r"""Return ``(D_md, f)`` on the grid, with :math:`D_{\mathrm{md}} \to a` in matter domination."""
    lna = jnp.asarray(lna)
    omega_m = jnp.asarray(omega_m)
    a = jnp.exp(lna)
    E = _E_growth(a, omega_m)
    # ∫ da'/(a'E)³ = ∫ d ln a' / (a'² E³); matter-era start (2/5) a^{5/2} Ω_m^{-3/2}.
    integrand = 1.0 / (a**2 * E**3)
    start = 0.4 * a[0] ** 2.5 * omega_m**-1.5
    integral = start + cumulative_simpson(integrand, lna[1] - lna[0])
    d_md = 2.5 * omega_m * E * integral
    dlnE = -1.5 * omega_m * a**-3 / E**2
    f = dlnE + 1.0 / (a**2 * E**3 * integral)
    return d_md, f


@register_dataclass
@dataclass(frozen=True)
class Growth:
    """Growth factor and rate tabulated on ``lna``."""

    lna: Array
    d_md: Array
    f_grid: Array

    @classmethod
    def build(cls, lna: ArrayLike, omega_m: ArrayLike) -> Growth:
        lna = jnp.asarray(lna)
        d_md, f = growth_md(lna, omega_m)
        return cls(lna=lna, d_md=d_md, f_grid=f)

    def _at(self, table: ArrayLike, z: ArrayLike) -> Array:
        return jnp.interp(-jnp.log1p(z), self.lna, table)

    def D_md(self, z: ArrayLike) -> Array:
        """Growth factor normalised to ``a`` in matter domination."""
        return self._at(self.d_md, z)

    def D(self, z: ArrayLike) -> Array:
        """Growth factor normalised to 1 at ``z = 0``."""
        return self.D_md(z) / self.d_md[-1]

    def f(self, z: ArrayLike) -> Array:
        """Growth rate d ln D / d ln a."""
        return self._at(self.f_grid, z)

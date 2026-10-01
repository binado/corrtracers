"""Terms: individual physical contributions to a tracer's kernel.

A term knows which linear transfer function sources it (``transfer``), how many
derivatives of the spherical Bessel function it needs (``derivative_order``),
the FFTLog power-law shift of its window (``fftlog_shift``), and three pieces of
amplitude:

* ``window`` — radial function of χ, *before* the z-part of the transfer;
* ``k_prefactor`` — extra k dependence applied after the radial transform;
* ``ell_prefactor`` — extra ℓ dependence (static, NumPy).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass

from corrtracers.cosmology.state import CosmoState, Transfer


class Term:
    """Base class; subclasses are frozen, registered dataclasses."""

    transfer: ClassVar[Transfer]
    derivative_order: ClassVar[int] = 0
    fftlog_shift: ClassVar[int] = 0

    def window(
        self, chi: Array, state: CosmoState, sel: Array, bias: Array, *, limber: bool
    ) -> Array:
        """Radial window on the χ grid, in the Limber convention.

        Parameters
        ----------
        chi
            Comoving distances in Mpc, shape ``(n_chi,)``.
        state
            Cosmological state for the current parameters.
        sel
            Tracer selection ``dN/dχ`` on ``chi`` (ones for tracers without one).
        bias
            Tracer bias ``b(z(χ))`` on ``chi`` (ones for tracers without one).
        limber
            ``True`` for the Limber integrator. Terms whose window diverges as
            ``1/χ`` differ from the FFTLog form by a factor of χ.
        """
        raise NotImplementedError

    def ell_prefactor(self, ells: np.ndarray) -> np.ndarray:
        return np.ones_like(ells, dtype=float)

    def k_prefactor(self, k: Array, state: CosmoState) -> Array | float:
        return 1.0


@register_dataclass
@dataclass(frozen=True)
class Density(Term):
    """Intrinsic clustering: ``W = b(z) dN/dχ`` with the density transfer."""

    transfer: ClassVar[Transfer] = Transfer.DENSITY

    def window(self, chi, state, sel, bias, *, limber):
        return bias * sel


@register_dataclass
@dataclass(frozen=True)
class Lensing(Term):
    """CMB lensing convergence with a single source plane at χ*.

    The window is ``(χ* - χ)/(χ* χ) Θ(χ* - χ)`` for Limber and
    ``(χ* - χ)/χ* Θ(χ* - χ)`` for FFTLog (shift −1).
    """

    transfer: ClassVar[Transfer] = Transfer.WEYL
    fftlog_shift: ClassVar[int] = -1

    def window(self, chi, state, sel, bias, *, limber):
        chi_star = state.chi_star
        # Double `where`: the efficiency vanishes linearly at χ*, so the step
        # is continuous and gradients never meet a NaN branch.
        inside = chi < chi_star
        efficiency = jnp.where(inside, chi_star - jnp.where(inside, chi, 0.0), 0.0)
        efficiency = efficiency / chi_star
        return efficiency / chi if limber else efficiency

    def ell_prefactor(self, ells):
        ells = np.asarray(ells, dtype=float)
        return -ells * (ells + 1.0)

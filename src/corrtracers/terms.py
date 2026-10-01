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
from functools import partial
from typing import ClassVar, Literal

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass

from corrtracers.constants import DELTA_C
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


def lensing_efficiency(chi: Array, sel: Array) -> Array:
    """Lensing efficiency ``g(χ) = ∫_χ n(χ')(1 - χ/χ') dχ'`` of a source population.

    Computed as ``N_≥(χ) - χ M_≥(χ)`` from two reverse cumulative trapezoid sums
    on the fixed χ grid (O(n_χ)), with ``n = sel`` (``dN/dχ``) and ``M_≥ = ∫_χ n/χ'``.
    """
    dchi = jnp.diff(chi)

    def reverse_cumulative(f: Array) -> Array:
        area = 0.5 * (f[1:] + f[:-1]) * dchi
        tail = jnp.cumsum(area[::-1])[::-1]
        return jnp.concatenate([tail, jnp.zeros(1)])

    return reverse_cumulative(sel) - chi * reverse_cumulative(sel / chi)


@register_dataclass
@dataclass(frozen=True)
class RSD(Term):
    """Kaiser redshift-space distortions, ``-f D T_δ(k) j''_ℓ(kχ)``.

    The window ``dN/dχ / (aH)`` times the velocity transfer ``a H f D`` leaves the
    growth rate ``f``; ``k_prefactor = k`` restores ``T_δ`` from ``T_δ/k``.
    """

    transfer: ClassVar[Transfer] = Transfer.VELOCITY
    derivative_order: ClassVar[int] = 2

    def window(self, chi, state, sel, bias, *, limber):
        z = state.z_of_chi(chi)
        return sel * (1.0 + z) / state.H(z)

    def ell_prefactor(self, ells):
        return -np.ones_like(ells, dtype=float)

    def k_prefactor(self, k, state):
        return k


@register_dataclass
@dataclass(frozen=True)
class PNG(Term):
    """Primordial non-Gaussianity through the scale-dependent bias.

    ``Δb(k, z) = 2 δ_c (b - p) f_NL · 3 Ω_m H0² / (2 k² T(k) D_md(z))`` with ``T``
    the transfer function normalised to 1 at low ``k`` and ``D_md → a`` in matter
    domination. ``f_NL`` is read from the ``cosmo`` parameters.

    Parameters
    ----------
    p
        Response to the tracer's formation history (``p = 1`` for recent
        mergers/halos, ``1.6`` for mass-selected samples).
    """

    p: float = 1.0

    transfer: ClassVar[Transfer] = Transfer.DENSITY

    def window(self, chi, state, sel, bias, *, limber):
        z = state.z_of_chi(chi)
        return 2.0 * DELTA_C * (bias - self.p) * sel / state.D_md(z)

    def k_prefactor(self, k, state):
        return state.fNL * 1.5 * state.omega_m * state.H0**2 / (k**2 * state.T_shape(k))


@register_dataclass
@dataclass(frozen=True)
class Magnification(Term):
    """Magnification bias ``(5s - 2) κ`` with the tracer's own ``n(z)``.

    ``ℓ(ℓ+1)`` times the Weyl potential projected with ``g(χ)/χ``, following the
    CCL/CAMB convention.

    Parameters
    ----------
    s
        Slope of the cumulative number counts, ``d log10 N / dm``.
    """

    s: float = 0.0

    transfer: ClassVar[Transfer] = Transfer.WEYL
    fftlog_shift: ClassVar[int] = -1

    def window(self, chi, state, sel, bias, *, limber):
        g = lensing_efficiency(chi, sel)
        return g / chi if limber else g

    def ell_prefactor(self, ells):
        ells = np.asarray(ells, dtype=float)
        return -(5.0 * self.s - 2.0) * ells * (ells + 1.0)


@partial(register_dataclass, data_fields=[], meta_fields=["source"])
@dataclass(frozen=True)
class Lensing(Term):
    """Weak lensing of a source population.

    * ``source="cmb"``: convergence of a single source plane at χ*. The window
      is ``(χ* - χ)/(χ* χ) Θ(χ* - χ)`` for Limber and ``(χ* - χ)/χ* Θ(χ* - χ)``
      for FFTLog (shift −1); ``ℓ``-prefactor ``-ℓ(ℓ+1)``.
    * ``source="galaxies"``: E-mode shear of the tracer's own ``n(z)``, window
      ``g(χ)/χ``; ``ℓ``-prefactor ``-sqrt((ℓ+2)!/(ℓ-2)!)``.
    """

    source: Literal["cmb", "galaxies"] = "cmb"

    transfer: ClassVar[Transfer] = Transfer.WEYL
    fftlog_shift: ClassVar[int] = -1

    def window(self, chi, state, sel, bias, *, limber):
        if self.source == "galaxies":
            efficiency = lensing_efficiency(chi, sel)
        else:
            chi_star = state.chi_star
            # Double `where`: the efficiency vanishes linearly at χ*, so the step
            # is continuous and gradients never meet a NaN branch.
            inside = chi < chi_star
            efficiency = jnp.where(inside, chi_star - jnp.where(inside, chi, 0.0), 0.0)
            efficiency = efficiency / chi_star
        return efficiency / chi if limber else efficiency

    def ell_prefactor(self, ells):
        ells = np.asarray(ells, dtype=float)
        if self.source == "galaxies":
            return -np.sqrt((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0))
        return -ells * (ells + 1.0)


@register_dataclass
@dataclass(frozen=True)
class Velocity(Term):
    """Radial peculiar velocity ``(a H f D T_δ / k) j'_ℓ(kχ)`` over ``dN/dχ``."""

    transfer: ClassVar[Transfer] = Transfer.VELOCITY
    derivative_order: ClassVar[int] = 1

    def window(self, chi, state, sel, bias, *, limber):
        return sel

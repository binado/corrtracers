r"""Terms: individual physical contributions to a tracer's kernel.

A term knows which linear transfer function sources it (``transfer``), how many
derivatives of the spherical Bessel function it needs (``derivative_order``),
the FFTLog power-law shift of its window (``fftlog_shift``), and three pieces of
amplitude:

* ``window`` — radial function of :math:`\chi`, *before* the z-part of the transfer;
* ``k_prefactor`` — extra k dependence applied after the radial transform;
* ``ell_prefactor`` — extra :math:`\ell` dependence (static, NumPy).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import ClassVar, Literal

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.transfers import Transfer


class Term:
    """Base class; subclasses are frozen, registered dataclasses."""

    transfer: ClassVar[Transfer]
    derivative_order: ClassVar[int] = 0
    fftlog_shift: ClassVar[int] = 0

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        r"""Radial window on the :math:`\chi` grid, in the Limber convention.

        Parameters
        ----------
        chi
            Comoving distances in Mpc, shape ``(n_chi,)``.
        state
            Native cosmograd perturbations for the current parameters.
        sel
            Tracer selection :math:`dN/d\chi` on ``chi`` (ones for tracers without one).
        bias
            Tracer bias :math:`b(z(\chi))` on ``chi`` (ones for tracers without one).
        params
            Runtime parameters belonging to this named term.
        limber
            ``True`` for the Limber integrator. Terms whose window diverges as
            :math:`1/\chi` differ from the FFTLog form by a factor of :math:`\chi`.
        fNL
            Shared local PNG amplitude from the top-level runtime parameters.
        """
        raise NotImplementedError

    def default_params(self) -> dict:
        """Default runtime parameters for this term."""
        return {}

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        return np.ones_like(ells, dtype=float)

    def k_prefactor(self, k: ArrayLike, state: Perturbations) -> Array | float:
        return 1.0


@register_dataclass
@dataclass(frozen=True)
class Density(Term):
    r"""Intrinsic clustering: :math:`W = b(z)\, dN/d\chi` with the density transfer."""

    transfer: ClassVar[Transfer] = Transfer.DENSITY

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        return jnp.asarray(bias) * jnp.asarray(sel)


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


@register_dataclass
@dataclass(frozen=True)
class RSD(Term):
    r"""Kaiser redshift-space distortions, :math:`-f D T_\delta(k)\, j''_\ell(k\chi)`.

    The window :math:`dN/d\chi / (aH)` times the velocity transfer :math:`a H f D` leaves the
    growth rate :math:`f`; ``k_prefactor = k`` restores :math:`T_\delta` from :math:`T_\delta/k`.
    """

    transfer: ClassVar[Transfer] = Transfer.VELOCITY
    derivative_order: ClassVar[int] = 2

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        z = state.background.redshift_at_comoving_distance(chi)
        return sel * (1.0 + z) / state.background.hubble_parameter(z)

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        return -np.ones_like(ells, dtype=float)

    def k_prefactor(self, k: ArrayLike, state: Perturbations) -> Array | float:
        return jnp.asarray(k)


@register_dataclass
@dataclass(frozen=True)
class PNG(Term):
    r"""Primordial non-Gaussianity with an independent response bias.

    The curvature transfer is unity; the window is
    :math:`(3/5) f_{\mathrm{NL}} b_\phi\,dN/d\chi`.
    ``fNL`` is shared through the model's top-level runtime parameter.

    Parameters
    ----------
    bphi
        Default response, constant within the tracer/bin. Initialize with
        :func:`corrtracers.bias.universal_bphi` if desired; runtime density
        bias changes do not alter this independent parameter.
    """

    bphi: float

    def default_params(self) -> dict:
        return {"bphi": self.bphi}

    transfer: ClassVar[Transfer] = Transfer.CURVATURE

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        return (3.0 / 5.0) * jnp.asarray(fNL) * params["bphi"] * sel


@register_dataclass
@dataclass(frozen=True)
class Magnification(Term):
    r"""Magnification bias :math:`(5s - 2) \kappa` with the tracer's own ``n(z)``.

    :math:`\ell(\ell+1)` times the Weyl potential projected with :math:`g(\chi)/\chi`,
    following the CCL/CAMB convention.

    Parameters
    ----------
    s
        Slope of the cumulative number counts, ``d log10 N / dm``.
    """

    s: float = 0.0

    transfer: ClassVar[Transfer] = Transfer.WEYL
    fftlog_shift: ClassVar[int] = -1

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        g = lensing_efficiency(chi, sel)
        return g / chi if limber else g

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        ells = np.asarray(ells, dtype=float)
        return -(5.0 * self.s - 2.0) * ells * (ells + 1.0)


@partial(register_dataclass, data_fields=[], meta_fields=["source", "z_source"])
@dataclass(frozen=True)
class Lensing(Term):
    r"""Weak lensing of a source population.

    * ``source="cmb"``: convergence of a single source plane at :math:`\chi_*`. The window
      is :math:`(\chi_* - \chi)/(\chi_* \chi)\, \Theta(\chi_* - \chi)` for Limber and
      :math:`(\chi_* - \chi)/\chi_*\, \Theta(\chi_* - \chi)` for FFTLog (shift :math:`-1`);
      :math:`\ell`-prefactor :math:`-\ell(\ell+1)`.
    * ``source="galaxies"``: E-mode shear of the tracer's own ``n(z)``, window
      :math:`g(\chi)/\chi`; :math:`\ell`-prefactor :math:`-\sqrt{(\ell+2)!/(\ell-2)!}`.
    """

    source: Literal["cmb", "galaxies"] = "cmb"
    z_source: float = 1090.0

    transfer: ClassVar[Transfer] = Transfer.WEYL
    fftlog_shift: ClassVar[int] = -1

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        if self.source == "galaxies":
            efficiency = lensing_efficiency(chi, sel)
        else:
            chi_star = state.background.comoving_distance(self.z_source)
            # Double `where`: the efficiency vanishes linearly at χ*, so the step
            # is continuous and gradients never meet a NaN branch.
            inside = chi < chi_star
            efficiency = jnp.where(inside, chi_star - jnp.where(inside, chi, 0.0), 0.0)
            efficiency = efficiency / chi_star
        return efficiency / chi if limber else efficiency

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        ells = np.asarray(ells, dtype=float)
        if self.source == "galaxies":
            return -np.sqrt((ells + 2.0) * (ells + 1.0) * ells * (ells - 1.0))
        return -ells * (ells + 1.0)


@register_dataclass
@dataclass(frozen=True)
class Velocity(Term):
    r"""Radial peculiar velocity :math:`(a H f D T_\delta / k)\, j'_\ell(k\chi)` over :math:`dN/d\chi`."""

    transfer: ClassVar[Transfer] = Transfer.VELOCITY
    derivative_order: ClassVar[int] = 1

    def window(
        self,
        chi: ArrayLike,
        state: Perturbations,
        sel: ArrayLike,
        bias: ArrayLike,
        *,
        params: dict,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        return jnp.asarray(sel)

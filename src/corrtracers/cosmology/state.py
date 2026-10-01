r"""Cosmological state: background, growth and transfer functions for one :math:`\theta`."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import partial
from typing import Callable, Mapping, cast

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.cosmology.background import Background
from corrtracers.cosmology.growth import Growth
from corrtracers.cosmology.pk.base import PowerSpectrum
from corrtracers.grids import Grids

K_PIVOT = 0.05  # 1/Mpc

#: Planck 2018 (TT,TE,EE+lowE+lensing) fiducial parameters in the emulator basis.
PLANCK18: dict[str, float] = {
    "omega_b": 0.02237,
    "omega_cdm": 0.1200,
    "h": 0.6736,
    "n_s": 0.9649,
    "ln10As": 3.044,
}


class Transfer(Enum):
    """Kinds of linear transfer function sourcing a tracer term."""

    DENSITY = "density"
    WEYL = "weyl"
    VELOCITY = "velocity"


@partial(
    register_dataclass,
    data_fields=["background", "growth", "cosmo", "pk"],
    meta_fields=["k_pivot"],
)
@dataclass(frozen=True)
class CosmoState:
    r"""Everything the tracers and integrators need for one parameter vector.

    Transfers are rank-1 (:math:`T(k, z) = k_{\mathrm{part}}(k) \cdot z_{\mathrm{part}}(z)`)
    so that the z-dependence can be folded into the radial windows before the FFTLog.
    """

    background: Background
    growth: Growth
    cosmo: Mapping[str, Array]
    pk: PowerSpectrum
    k_pivot: float = K_PIVOT

    # -- background ---------------------------------------------------------
    @property
    def H0(self) -> Array:
        return self.background.H0

    @property
    def omega_m(self) -> Array:
        return self.background.omega_m

    @property
    def fNL(self) -> Array:
        return jnp.asarray(self.cosmo.get("fNL", 0.0))

    @property
    def A_s(self) -> Array:
        return jnp.exp(self.cosmo["ln10As"]) * 1e-10

    @property
    def n_s(self) -> Array:
        return self.cosmo["n_s"]

    @property
    def chi_star(self) -> Array:
        omega_m_h2 = self.omega_m * self.cosmo["h"] ** 2
        z_star = self.background.z_star(self.cosmo["omega_b"], omega_m_h2)
        return self.background.chi(z_star)

    def chi(self, z: ArrayLike) -> Array:
        return self.background.chi(z)

    def z_of_chi(self, chi: ArrayLike) -> Array:
        return self.background.z_of_chi(chi)

    def H(self, z: ArrayLike) -> Array:
        return self.background.H(z)

    def D(self, z: ArrayLike) -> Array:
        return self.growth.D(z)

    def D_md(self, z: ArrayLike) -> Array:
        return self.growth.D_md(z)

    def f(self, z: ArrayLike) -> Array:
        return self.growth.f(z)

    # -- primordial and transfer -------------------------------------------
    def primordial(self, k: ArrayLike) -> Array:
        r"""Dimensionless primordial curvature spectrum :math:`\Delta^2_R(k)`."""
        return self.A_s * (k / self.k_pivot) ** (self.n_s - 1.0)

    def _T_delta_raw(self, k: ArrayLike) -> Array:
        pk = self.pk(self.cosmo, k)
        return jnp.sqrt(k**3 * pk / (2.0 * jnp.pi**2 * self.primordial(k)))

    def T_delta(self, k: ArrayLike) -> Array:
        r"""Density transfer :math:`T_\delta(k) = [k^3 P(k,0) / (2\pi^2 \Delta^2_R)]^{1/2}`.

        Below the backend's ``k_range`` the shape :math:`T_\delta/k^2` is held constant
        (primordial slope); above it :math:`T_\delta` is extrapolated as a power law in
        ``k`` using the local log-log slope.
        """
        k_lo, k_hi = self.pk.k_range
        k = jnp.asarray(k)
        kc = jnp.clip(k, k_lo, k_hi)
        t = self._T_delta_raw(kc)
        low = t * (k / kc) ** 2
        t_hi = self._T_delta_raw(jnp.asarray(k_hi))
        t_hi_b = self._T_delta_raw(jnp.asarray(0.9 * k_hi))
        slope = jnp.log(t_hi / t_hi_b) / jnp.log(1.0 / 0.9)
        return jnp.where(k > k_hi, t_hi * (k / k_hi) ** slope, low)

    def T_shape(self, k: ArrayLike) -> Array:
        r""":math:`T_\delta(k) / k^2` normalised to 1 at the backend's lowest wavenumber."""
        k_lo = self.pk.k_range[0]
        ref = self._T_delta_raw(jnp.asarray(k_lo)) / k_lo**2
        return self.T_delta(k) / k**2 / ref

    def transfer_factors(
        self, kind: Transfer
    ) -> tuple[Callable[[ArrayLike], Array], Callable[[ArrayLike], Array]]:
        r"""Return ``(k_part, z_part)`` with :math:`T_{\mathrm{kind}}(k, z) = k_{\mathrm{part}}(k) \cdot z_{\mathrm{part}}(z)`."""
        if kind is Transfer.DENSITY:
            return self.T_delta, self.D
        if kind is Transfer.WEYL:
            pref = -1.5 * self.omega_m * self.H0**2

            def k_part(k: ArrayLike) -> Array:
                return pref * self.T_delta(k) / k**2

            def z_part(z: ArrayLike) -> Array:
                return (1.0 + z) * self.D(z)

            return k_part, z_part
        if kind is Transfer.VELOCITY:

            def k_part(k: ArrayLike) -> Array:
                return self.T_delta(k) / k

            def z_part(z: ArrayLike) -> Array:
                return self.H(z) * self.f(z) * self.D(z) / (1.0 + z)

            return k_part, z_part
        raise ValueError(f"unknown transfer kind {kind!r}")

    def transfer(self, kind: Transfer, k: ArrayLike, z: ArrayLike) -> Array:
        """Full transfer ``T_kind(k, z)``, as the product of its rank-1 factors."""
        k_part, z_part = self.transfer_factors(kind)
        return k_part(k) * z_part(z)


@partial(
    register_dataclass,
    data_fields=["pk"],
    meta_fields=["t_cmb", "n_eff", "m_nu", "k_pivot"],
)
@dataclass(frozen=True)
class Cosmology:
    """Static cosmology configuration; call it with parameters to get a state.

    Parameters
    ----------
    pk
        Linear power-spectrum backend.
    t_cmb, n_eff
        CMB temperature (K) and effective number of massless neutrinos.
    m_nu
        Fixed neutrino mass sum in eV, treated as matter.
    k_pivot
        Pivot scale of the primordial spectrum in 1/Mpc.
    """

    pk: PowerSpectrum
    t_cmb: float = 2.7255
    n_eff: float = 3.044
    m_nu: float = 0.0
    k_pivot: float = K_PIVOT

    def __post_init__(self) -> None:
        # Backends that bake in a neutrino mass (e.g. EisensteinHu) expose it as ``m_nu``.
        pk_m_nu = getattr(self.pk, "m_nu", None)
        if pk_m_nu is not None and pk_m_nu != self.m_nu:
            raise ValueError(
                f"Cosmology.m_nu={self.m_nu} differs from the power-spectrum "
                f"backend's m_nu={pk_m_nu}"
            )

    def __call__(self, cosmo: Mapping[str, ArrayLike], grids: Grids) -> CosmoState:
        lna = jnp.asarray(grids.lna)
        bg = Background.build(
            lna,
            omega_b=cosmo["omega_b"],
            omega_cdm=cosmo["omega_cdm"],
            h=cosmo["h"],
            t_cmb=self.t_cmb,
            n_eff=self.n_eff,
            m_nu=self.m_nu,
        )
        growth = Growth.build(lna, bg.omega_m)
        return CosmoState(
            background=bg,
            growth=growth,
            cosmo=cast(Mapping[str, Array], cosmo),
            pk=self.pk,
            k_pivot=self.k_pivot,
        )

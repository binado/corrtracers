"""Number counts binned in luminosity distance (gravitational-wave sources)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers import physics
from corrtracers.bias import Bias
from corrtracers.noise import Noise
from corrtracers.tracers.base import (
    Tracer,
    counts_default_params,
    counts_only,
    counts_terms,
    dl_selection,
)


@partial(
    register_dataclass,
    data_fields=["dl", "ndl", "bias", "noise", "area_deg2"],
    meta_fields=[
        "label",
        "density",
        "rsd",
        "magnification",
        "png",
        "evolution_bias",
    ],
)
@dataclass(frozen=True)
class DistanceCounts(Tracer):
    r"""Clustered sources with a distribution ``ndl`` fixed in luminosity distance.

    Gravitational-wave sources are binned in :math:`d_L`, not in redshift, so their
    redshift footprint depends on the cosmology through :math:`d_L(z; \theta)`
    (Pedrotti et al. 2025, arXiv:2504.10482, Eq. 8). Build it with
    :func:`~corrtracers.tracers.factories.gw_cbc_clustering`, which normalises ``ndl`` to
    :math:`\int n\, dd_L = 1` on the host. The selection is

    .. math::

        \frac{dN}{d\chi} = n\big(d_L(\chi)\big)\,\big[(1 + z) + \chi H(z)\big],
        \qquad d_L = (1 + z)\,\chi,

    evaluated at the current :math:`z(\chi; \theta)`, so it stays normalised and
    shifts in :math:`\chi` as :math:`\theta` varies. Choose the integrator's ``zmax``
    with headroom for that shift.

    The ``rsd`` and ``magnification`` switches keep their names for compatibility
    with :class:`~corrtracers.tracers.NumberCounts`, but evaluate the
    luminosity-distance-space (LDS) expressions of Pedrotti et al. (2025,
    arXiv:2504.10482, Appendix A) and Fonseca et al. (2023, arXiv:2304.14253):

    * ``rsd`` — luminosity-distance-space distortions (LSD),
      :math:`-2\gamma(z) f(z) D(z)\, dN/d\chi` with
      :math:`\gamma = \chi\mathcal{H}/(1 + \chi\mathcal{H})`;
    * ``magnification`` — LDS lensing with efficiency
      :math:`g_{\mathrm{LDS}}(\chi)` depending on both the magnification slope
      ``p["s"]`` and the evolution bias ``p["be"]``, using the post-erratum
      :math:`\beta = 1 - 5s + \gamma[\dots]` from Fonseca et al. (2023; Erratum
      JCAP 06 (2024) E02) rather than the pre-erratum ``5s - 1`` written in
      Pedrotti et al. (2025, Eq. A.10).

    For these sources ``p["s"]`` is the gravitational-wave magnification bias
    :math:`s = -\frac{1}{5}\, \partial\ln n / \partial\ln\sigma_{\mathrm{th}}`, with
    :math:`\sigma_{\mathrm{th}}` the signal-to-noise detection threshold (Fonseca et
    al. 2023, Eq. 2.25b). Its sign convention is opposite to that of a
    magnitude-limited sample, and it enters through :math:`\beta` rather than a
    :math:`5s - 2` prefactor. Both ``p["s"]`` and ``p["be"]`` are one constant per
    tracer, not functions of redshift. The Doppler, gravitational-potential,
    time-delay and integrated Sachs-Wolfe terms are not modelled.

    Parameters
    ----------
    label
        Unique observable label (letters, digits, underscores), e.g. ``"lsst_0"``.
    dl, ndl
        Luminosity-distance grid (Mpc, increasing) and normalised
        distribution :math:`dN/dd_L`.
    bias
        Bias model, evaluated at :math:`z(\chi; \theta)`.
    noise
        Optional noise spectrum (zeros if ``None``).
    area_deg2
        Typical sky-localisation area :math:`\Delta\Omega` in square degrees. If
        given, every term's :math:`\ell` factor is damped by the Gaussian beam
        :math:`\exp(-\ell(\ell+1)/\ell_d^2)` with
        :math:`\ell_d = \pi^{3/4}/\sqrt{\Delta\Omega}`.
    density, rsd, magnification, png
        Term switches, as for :class:`~corrtracers.tracers.NumberCounts`, except
        that ``magnification`` sets the default of the gravitational-wave
        :math:`s` defined above.
    evolution_bias
        Default evolution bias :math:`b_e = \partial\ln n / \partial\ln a` when
        ``magnification`` is enabled; sets the default of runtime ``p["be"]``.
    """

    label: str
    dl: ArrayLike
    ndl: ArrayLike
    bias: Bias
    noise: Noise | None = None
    area_deg2: float | None = None
    density: bool = True
    rsd: bool = False
    magnification: float | None = None
    png: float | None = None
    evolution_bias: float = 0.0

    @property
    def terms(self) -> tuple[str, ...]:
        return counts_terms(
            density=self.density,
            rsd=self.rsd,
            magnification=self.magnification,
            png=self.png,
        )

    def only(self, term: str) -> DistanceCounts:
        return counts_only(self, term)

    def default_params(self) -> dict:
        params = counts_default_params(self)
        if self.magnification is not None:
            params["be"] = float(self.evolution_bias)
        return params

    def selection(
        self, chi: ArrayLike, z: ArrayLike, cosmology: Perturbations
    ) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid."""
        return dl_selection(self.dl, self.ndl, chi, z, cosmology)

    def windows(
        self, chi: ArrayLike, cosmology: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        chi = jnp.asarray(chi)
        bg = cosmology.background
        z = bg.redshift_at_comoving_distance(chi)
        sel = self.selection(chi, z, cosmology)
        growth = cosmology.growth_function(z)
        out: dict[str, Array] = {}
        if self.density:
            out["density"] = physics.density(sel, self.bias(z, cosmology, p), growth)
        if self.rsd or self.magnification is not None:
            if self.magnification is not None:
                hubble, dh_dz = jax.jvp(bg.hubble_parameter, (z,), (jnp.ones_like(z),))
            else:
                hubble = bg.hubble_parameter(z)
            gamma = physics.distance_gamma(chi, hubble, z)
        if self.rsd:
            out["rsd"] = physics.lsd(sel, cosmology.growth_rate(z), growth, gamma)
        if self.magnification is not None:
            hubble_prime_ratio = 1.0 - (1.0 + z) * dh_dz / hubble
            beta = physics.distance_lensing_beta(
                gamma, hubble_prime_ratio, p["s"], p["be"]
            )
            efficiency = physics.distance_lensing_efficiency(chi, sel, gamma, beta)
            out["magnification"] = physics.convergence(chi, efficiency, z, growth)
        if self.png is not None:
            out["png"] = physics.png(sel, fnl, p["bphi"])
        return out

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        ell = jnp.asarray(ell, dtype=float)
        one = jnp.ones_like(ell)
        factors = {name: one for name in self.terms}
        if self.magnification is not None:
            factors["magnification"] = -ell * (ell + 1.0)
        if self.area_deg2 is None:
            return factors
        area_sr = self.area_deg2 * (np.pi / 180.0) ** 2
        ell_d2 = np.pi**1.5 / area_sr
        beam = jnp.exp(-ell * (ell + 1.0) / ell_d2)
        return {name: factor * beam for name, factor in factors.items()}

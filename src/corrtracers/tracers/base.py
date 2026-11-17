r"""Tracer base class: one field on the sky, one row/column of the :math:`C_\ell` matrix."""

from __future__ import annotations

from dataclasses import Field, replace
from typing import Any, ClassVar

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike

from corrtracers import physics
from corrtracers.terms import TERMS
from corrtracers.transfers import LinearFields
from corrtracers.utils.interpolate import cubic_interp


class Tracer:
    r"""Base class for tracers.

    Subclasses are frozen, registered dataclasses with (at least) the attributes
    ``noise`` and ``beam``, built by the factory functions in
    :mod:`corrtracers.tracers.factories`. Which physical contributions a tracer
    carries is fixed at construction by switches (``rsd=True``, ...) and reported
    by :attr:`terms`. Each term contributes one *slot*, labelled by its name
    (``g.0.rsd``); the model later mixes the slots of a tracer into its observable.

    A tracer exposes three pure functions, each returning a ``dict`` keyed by term
    name with the keys of :attr:`terms`:

    * :meth:`windows` — radial window :math:`W(\chi)` including the growth part of
      the transfer (traced, evaluated once per spectrum evaluation);
    * :meth:`transfers` — wavenumber part :math:`T(k)` (by default read from
      :data:`corrtracers.terms.TERMS`);
    * :meth:`ell_factors` — multipole factor :math:`L(\ell)` for a scalar
      :math:`\ell`.

    The spectrum of a term is :math:`L(\ell)\, T(k) \int d\chi\, W(\chi)\, j_\ell^{(n)}(k\chi)`.
    """

    noise: Any
    beam: Any
    # Declares the dataclass contract to type checkers (e.g. for `dataclasses.replace`).
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    #: Largest redshift with support, or ``None`` if the tracer has no n(z).
    z_max: float | None = None

    @property
    def terms(self) -> tuple[str, ...]:
        """Names of the enabled terms, sorted (static)."""
        raise NotImplementedError

    def only(self, term: str) -> Tracer:
        """A noiseless copy carrying only ``term`` (for per-term slot spectra)."""
        raise NotImplementedError

    def default_params(self) -> dict:
        """Default runtime parameters of this tracer (flat dict)."""
        return {}

    def chi_max(self, state: Perturbations) -> Array:
        r"""Largest :math:`\chi` with support at ``state``.

        Tracers must declare finite support or override this method.
        """
        if self.z_max is None:
            raise ValueError("tracers must declare finite distance support")
        return state.background.comoving_distance(jnp.asarray(self.z_max))

    def windows(
        self, chi: ArrayLike, state: Perturbations, p: dict, fnl: ArrayLike = 0.0
    ) -> dict[str, Array]:
        r"""Radial window of each term on the :math:`\chi` grid, growth included.

        Parameters
        ----------
        chi
            Comoving distances in Mpc, shape ``(n_chi,)``. The model only passes
            distances at which the background is invertible.
        state
            Native cosmograd perturbations for the current parameters.
        p
            Runtime parameters of this tracer.
        fnl
            Shared local PNG amplitude from the top-level runtime parameters.

        Returns
        -------
        dict
            ``{term: (n_chi,) array}`` with the keys of :attr:`terms`.
        """
        raise NotImplementedError

    def ell_factors(self, ell: ArrayLike, p: dict) -> dict[str, Array]:
        r"""Multipole factor of each term at a scalar :math:`\ell` (ones by default)."""
        one = jnp.ones_like(jnp.asarray(ell, dtype=float))
        return {name: one for name in self.terms}

    def transfers(self, fields: LinearFields, state: Perturbations) -> dict[str, Array]:
        r"""Wavenumber part :math:`T(k)` of each term on ``fields.k``.

        The default reads the pure function of each term from
        :data:`corrtracers.terms.TERMS`; override for transfers that depend on the
        tracer itself.
        """
        return {name: TERMS[name].k_part(fields, state) for name in self.terms}

    def noise_spectrum(self, ells: ArrayLike, state: Perturbations, p: dict) -> Array:
        r"""Noise power :math:`N_\ell` of shape ``(n_ell,)``; zeros when ``noise`` is None."""
        if self.noise is None:
            return jnp.zeros_like(ells)
        return self.noise(ells, state, p)

    def beam_at(self, ells: ArrayLike) -> Array:
        r"""Beam :math:`B_\ell` multiplying the signal; ones when ``beam`` is None."""
        if self.beam is None:
            return jnp.ones_like(ells)
        return self.beam(ells)


def counts_terms(
    *, density: bool, rsd: bool, magnification: float | None, png: float | None
) -> tuple[str, ...]:
    """Sorted names of the enabled terms of a number-count tracer."""
    enabled = {
        "density": density,
        "magnification": magnification is not None,
        "png": png is not None,
        "rsd": rsd,
    }
    return tuple(name for name, on in sorted(enabled.items()) if on)


def counts_only(tracer: Any, term: str) -> Any:
    """``tracer`` (a number-count tracer) restricted to ``term``, without noise."""
    if term not in tracer.terms:
        raise KeyError(f"tracer has no term {term!r}; terms are {tracer.terms}")
    return replace(
        tracer,
        density=term == "density",
        rsd=term == "rsd",
        magnification=tracer.magnification if term == "magnification" else None,
        png=tracer.png if term == "png" else None,
        noise=None,
    )


def counts_default_params(tracer: Any) -> dict:
    """Bias parameters plus the slope ``s`` and response ``bphi`` of enabled terms."""
    params = dict(tracer.bias.default_params())
    if tracer.magnification is not None:
        params["s"] = float(tracer.magnification)
    if tracer.png is not None:
        params["bphi"] = float(tracer.png)
    return params


def counts_windows(
    tracer: Any,
    chi: ArrayLike,
    z: ArrayLike,
    sel: ArrayLike,
    state: Perturbations,
    p: dict,
    fnl: ArrayLike,
) -> dict[str, Array]:
    r"""Windows of a number-count tracer with selection ``sel`` :math:`= dN/d\chi`.

    Shared by redshift-binned and luminosity-distance-binned counts; ``z`` is
    :math:`z(\chi)` at the current parameters.
    """
    growth = state.growth_function(z)
    out: dict[str, Array] = {}
    if tracer.density:
        out["density"] = physics.density(sel, tracer.bias(z, state, p), growth)
    if tracer.rsd:
        out["rsd"] = physics.rsd(sel, state.growth_rate(z), growth)
    if tracer.magnification is not None:
        efficiency = physics.lensing_efficiency(chi, sel)
        out["magnification"] = physics.convergence(chi, efficiency, z, growth)
    if tracer.png is not None:
        out["png"] = physics.png(sel, fnl, p["bphi"])
    return out


def counts_ell_factors(tracer: Any, ell: ArrayLike, p: dict) -> dict[str, Array]:
    r"""Multipole factors of a number-count tracer: only magnification has one."""
    ell = jnp.asarray(ell, dtype=float)
    one = jnp.ones_like(ell)
    out = {name: one for name in tracer.terms}
    if tracer.magnification is not None:
        out["magnification"] = -(5.0 * p["s"] - 2.0) * ell * (ell + 1.0)
    return out


def normalise_nz(
    z: npt.ArrayLike, nz: npt.ArrayLike
) -> tuple[npt.NDArray, npt.NDArray]:
    r"""Host-side check and :math:`\int n\, dz = 1` normalisation of a redshift distribution."""
    z = np.asarray(z, dtype=float)
    nz = np.asarray(nz, dtype=float)
    if z.ndim != 1 or z.shape != nz.shape:
        raise ValueError("z and nz must be one-dimensional arrays of equal length")
    norm = np.trapezoid(nz, z)
    if not norm > 0:
        raise ValueError("nz must have a positive integral")
    return z, nz / norm


def nz_support_max(z: npt.ArrayLike, nz: npt.ArrayLike) -> float:
    """Largest redshift where ``nz > 0``."""
    support = np.nonzero(np.asarray(nz) > 0)[0]
    return float(np.asarray(z)[support[-1]])


def nz_selection(
    z_grid: ArrayLike, nz_grid: ArrayLike, z: ArrayLike, state: Perturbations
) -> Array:
    r""":math:`dN/d\chi = n(z(\chi)) H(z(\chi))` with ``n`` interpolated at the current :math:`z(\chi)`.

    ``n`` is read with the :math:`C^1` :func:`~corrtracers.utils.interpolate.cubic_interp`:
    :math:`\partial_\theta n = n'(z)\, \partial_\theta z` needs a continuous
    :math:`n'`, or the :math:`\chi` quadrature of the derivative aliases against the
    ``z_grid`` nodes (and Fisher matrices depend on the :math:`\chi` grid).
    """
    nz = cubic_interp(z, z_grid, nz_grid)
    return nz * state.background.hubble_parameter(z)


def dl_selection(
    dl_grid: ArrayLike,
    ndl_grid: ArrayLike,
    chi: ArrayLike,
    z: ArrayLike,
    state: Perturbations,
) -> Array:
    r""":math:`dN/d\chi` of a distribution fixed in luminosity distance.

    With :math:`d_L = (1 + z)\chi` and :math:`dz/d\chi = H` (:math:`c = 1`),

    .. math::

        \frac{dN}{d\chi} = n\big(d_L(\chi)\big)\,\big[(1 + z) + \chi H(z)\big],

    with ``n`` interpolated (:math:`C^1`, see :func:`nz_selection`) at the current
    :math:`d_L(\chi)`.
    """
    chi = jnp.asarray(chi)
    z = jnp.asarray(z)
    dl = (1.0 + z) * chi
    ndl = cubic_interp(dl, dl_grid, ndl_grid)
    return ndl * ((1.0 + z) + chi * state.background.hubble_parameter(z))

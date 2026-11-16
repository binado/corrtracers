r"""Tracer base class: one field on the sky, one row/column of the :math:`C_\ell` matrix."""

from __future__ import annotations

from dataclasses import Field
from typing import Any, ClassVar, Mapping

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike

from corrtracers.terms import Term
from corrtracers.transfers import z_factor
from corrtracers.utils.interpolate import cubic_interp


class Tracer:
    """Base class for tracers.

    Subclasses are frozen, registered dataclasses with (at least) the attributes
    ``terms``, ``noise`` and ``beam``. ``terms`` maps a name to each
    :class:`~corrtracers.terms.Term` and is stored with its names sorted (see
    :func:`canonical_terms`). Each term contributes one *slot*, labelled by its
    name (``g.0.terms.rsd``); the model later mixes the slots of a tracer into
    its observable.
    """

    terms: Mapping[str, Term]
    noise: Any
    beam: Any
    # Declares the dataclass contract to type checkers (e.g. for `dataclasses.replace`).
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]

    #: Largest redshift with support, or ``None`` if the tracer has no n(z).
    z_max: float | None = None

    def default_params(self) -> dict:
        terms = {
            name: defaults
            for name, term in self.terms.items()
            if (defaults := term.default_params())
        }
        return {"terms": terms} if terms else {}

    def chi_max(self, state: Perturbations) -> Array:
        r"""Largest :math:`\chi` with support at ``state``.

        Tracers must declare finite support or override this method.
        """
        if self.z_max is None:
            raise ValueError("tracers must declare finite distance support")
        return state.background.comoving_distance(jnp.asarray(self.z_max))

    def selection(self, chi: ArrayLike, z: ArrayLike, state: Perturbations) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid; ones for tracers without a selection."""
        return jnp.ones_like(chi)

    def bias_at(self, z: ArrayLike, state: Perturbations, p: dict) -> Array:
        return jnp.ones_like(z)

    def windows(
        self,
        chi: ArrayLike,
        state: Perturbations,
        p: dict,
        *,
        limber: bool,
        fNL: ArrayLike = 0.0,
    ) -> Array:
        r"""Effective windows :math:`W(\chi) \cdot z_{\mathrm{part}}(z(\chi))` of shape ``(n_terms, n_chi)``."""
        # FFTLog pads beyond physical support, potentially past the horizon.
        # Evaluate the backend only on the supported distances and zero padding.
        chi = jnp.asarray(chi)
        edge = self.chi_max(state)
        inside = chi <= edge
        safe_chi = jnp.minimum(chi, edge)
        z = state.background.redshift_at_comoving_distance(safe_chi)
        sel = jnp.where(inside, self.selection(safe_chi, z, state), 0.0)
        bias = self.bias_at(z, state, p)
        rows = []
        for name, term in self.terms.items():
            w = term.window(
                safe_chi,
                state,
                sel,
                bias,
                params=p.get("terms", {}).get(name, {}),
                limber=limber,
                fNL=fNL,
            )
            rows.append(jnp.where(inside, w * z_factor(state, term.transfer, z), 0.0))
        return jnp.stack(rows)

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


def canonical_terms(terms: Mapping[str, Term]) -> dict[str, Term]:
    """Check a ``{name: Term}`` mapping and return it with its names sorted.

    Sorted is the order ``jax.tree_util`` visits dict keys, so the slots (one per
    term) do not depend on insertion order.

    Raises
    ------
    TypeError
        If ``terms`` is not a mapping, a name is not a non-empty string, or a
        value is not a :class:`~corrtracers.terms.Term`.
    """
    if not isinstance(terms, Mapping):
        raise TypeError(
            "terms must map names to Terms, e.g. "
            f'terms={{"density": ct.Density()}}; got {type(terms).__name__}'
        )
    for name, term in terms.items():
        if not (isinstance(name, str) and name):
            raise TypeError(f"term names must be non-empty strings, got {name!r}")
        if not isinstance(term, Term):
            raise TypeError(f"terms[{name!r}] must be a Term, got {term!r}")
    return dict(sorted(terms.items()))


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

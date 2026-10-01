r"""Tracer base class: one field on the sky, one row/column of the :math:`C_\ell` matrix."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.terms import Term


class Tracer:
    """Base class for tracers.

    Subclasses are frozen, registered dataclasses with (at least) the attributes
    ``terms``, ``noise`` and ``beam``. Each term contributes one *slot*; the
    model later mixes the slots of a tracer into its observable.
    """

    terms: tuple[Term, ...]
    noise: Any
    beam: Any

    #: Largest redshift with support, or ``None`` if the tracer has no n(z).
    z_max: float | None = None

    def default_params(self) -> dict:
        return {}

    def selection(self, chi: ArrayLike, z: ArrayLike, state: CosmoState) -> Array:
        r""":math:`dN/d\chi` on the :math:`\chi` grid; ones for tracers without a selection."""
        return jnp.ones_like(chi)

    def bias_at(self, z: ArrayLike, state: CosmoState, p: dict) -> Array:
        return jnp.ones_like(z)

    def windows(
        self, chi: ArrayLike, state: CosmoState, p: dict, *, limber: bool
    ) -> Array:
        r"""Effective windows :math:`W(\chi) \cdot z_{\mathrm{part}}(z(\chi))` of shape ``(n_terms, n_chi)``."""
        z = state.z_of_chi(chi)
        sel = self.selection(chi, z, state)
        bias = self.bias_at(z, state, p)
        rows = []
        for term in self.terms:
            w = term.window(chi, state, sel, bias, limber=limber)
            _, z_part = state.transfer_factors(term.transfer)
            rows.append(w * z_part(z))
        return jnp.stack(rows)

    def noise_spectrum(self, ells: ArrayLike, state: CosmoState, p: dict) -> Array:
        r"""Noise power :math:`N_\ell` of shape ``(n_ell,)``; zeros when ``noise`` is None."""
        if self.noise is None:
            return jnp.zeros_like(ells)
        return self.noise(ells, state, p)

    def beam_at(self, ells: ArrayLike) -> Array:
        r"""Beam :math:`B_\ell` multiplying the signal; ones when ``beam`` is None."""
        if self.beam is None:
            return jnp.ones_like(ells)
        return self.beam(ells)


def normalise_nz(z: npt.ArrayLike, nz: npt.ArrayLike) -> tuple[np.ndarray, np.ndarray]:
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
    z_grid: ArrayLike, nz_grid: ArrayLike, z: ArrayLike, state: CosmoState
) -> Array:
    r""":math:`dN/d\chi = n(z(\chi)) H(z(\chi))` with ``n`` interpolated at the current :math:`z(\chi)`."""
    nz = jnp.interp(z, jnp.asarray(z_grid), jnp.asarray(nz_grid), left=0.0, right=0.0)
    return nz * state.H(z)

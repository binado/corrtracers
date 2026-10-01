"""Number-count tracers (galaxies, binary black holes)."""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass

from corrtracers.beam import Beam
from corrtracers.bias import Bias
from corrtracers.cosmology.state import CosmoState
from corrtracers.noise import Noise
from corrtracers.terms import Term
from corrtracers.tracers.base import Tracer


@register_dataclass
@dataclass(frozen=True)
class NumberCounts(Tracer):
    """Clustered sources with redshift distribution ``n(z)``.

    ``nz`` is normalised to ``∫ n dz = 1`` on construction (host side) and
    interpolated at evaluation time onto ``z(χ; θ)``, so the window follows the
    current cosmology instead of freezing χ(z) at the fiducial one.

    Parameters
    ----------
    z, nz
        Redshift grid and (unnormalised) distribution.
    terms
        Contributions to the kernel, one slot each.
    bias
        Bias model.
    noise, beam
        Optional noise spectrum (zeros if ``None``) and signal beam.
    """

    z: Array
    nz: Array
    terms: tuple[Term, ...]
    bias: Bias
    noise: Noise | None = None
    beam: Beam | None = None

    def __post_init__(self) -> None:
        z = np.asarray(self.z, dtype=float)
        nz = np.asarray(self.nz, dtype=float)
        if z.ndim != 1 or z.shape != nz.shape:
            raise ValueError("z and nz must be one-dimensional arrays of equal length")
        norm = np.trapezoid(nz, z)
        if not norm > 0:
            raise ValueError("nz must have a positive integral")
        object.__setattr__(self, "z", z)
        object.__setattr__(self, "nz", nz / norm)
        object.__setattr__(self, "terms", tuple(self.terms))

    @property
    def z_max(self) -> float:
        support = np.nonzero(np.asarray(self.nz) > 0)[0]
        return float(np.asarray(self.z)[support[-1]])

    def default_params(self) -> dict:
        return dict(self.bias.default_params())

    def selection(self, chi: Array, z: Array, state: CosmoState) -> Array:
        nz = jnp.interp(
            z, jnp.asarray(self.z), jnp.asarray(self.nz), left=0.0, right=0.0
        )
        return nz * state.H(z)

    def bias_at(self, z: Array, state: CosmoState, p: dict) -> Array:
        return self.bias(z, state, p)

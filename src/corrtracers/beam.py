"""Beam (window) functions, applied to the signal only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass


class Beam(Protocol):
    def __call__(self, ells: Array) -> Array: ...


@register_dataclass
@dataclass(frozen=True)
class SkyLocalization:
    """Gaussian smoothing from a finite sky-localisation area.

    ``B_ℓ = exp(-ℓ(ℓ+1)/ℓ_d²)`` with ``ℓ_d = π^{3/4} / sqrt(ΔΩ)``.

    Parameters
    ----------
    area_deg2
        Typical localisation area ΔΩ in square degrees.
    """

    area_deg2: float

    def __call__(self, ells: Array) -> Array:
        area_sr = self.area_deg2 * (np.pi / 180.0) ** 2
        ell_d2 = np.pi**1.5 / area_sr
        return jnp.exp(-ells * (ells + 1.0) / ell_d2)

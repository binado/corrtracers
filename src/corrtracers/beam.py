"""Beam (window) functions, applied to the signal only."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


class Beam(Protocol):
    def __call__(self, ells: ArrayLike) -> Array: ...


@register_dataclass
@dataclass(frozen=True)
class SkyLocalization:
    r"""Gaussian smoothing from a finite sky-localisation area.

    :math:`B_\ell = \exp(-\ell(\ell+1)/\ell_d^2)` with
    :math:`\ell_d = \pi^{3/4}/\sqrt{\Delta\Omega}`.

    Parameters
    ----------
    area_deg2
        Typical localisation area :math:`\Delta\Omega` in square degrees.
    """

    area_deg2: float

    def __call__(self, ells: ArrayLike) -> Array:
        ells = jnp.asarray(ells)
        area_sr = self.area_deg2 * (np.pi / 180.0) ** 2
        ell_d2 = np.pi**1.5 / area_sr
        return jnp.exp(-ells * (ells + 1.0) / ell_d2)

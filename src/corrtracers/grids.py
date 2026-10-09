"""Fixed quadrature grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

A_MIN = 1e-4
Z_MIN = 1e-3


@dataclass(frozen=True)
class Grids:
    r"""Quadrature grids fixed at :class:`~corrtracers.Model` construction.

    Plain NumPy constants built from the fiducial cosmology; they close over
    ``Model.cl`` and never move with :math:`\theta`, so all shapes stay static.

    Attributes
    ----------
    lna
        Uniform ``ln a`` grid for the background and growth, ending at ``a = 1``.
    """

    lna: npt.NDArray

    @classmethod
    def background_only(cls, n_lna: int = 2048, a_min: float = A_MIN) -> Grids:
        return cls(lna=np.linspace(np.log(a_min), 0.0, n_lna))

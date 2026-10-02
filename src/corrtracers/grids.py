"""Fixed quadrature grids."""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    chi
        Log-spaced comoving distances in Mpc on which windows are evaluated.
    k
        Log-spaced wavenumbers in 1/Mpc for integrators with a fixed k grid
        (``None`` for FFTLog, whose k grid depends on :math:`\ell`).
    """

    lna: npt.NDArray
    chi: npt.NDArray | None = None
    k: npt.NDArray | None = None

    @classmethod
    def background_only(cls, n_lna: int = 2048, a_min: float = A_MIN) -> Grids:
        return cls(lna=np.linspace(np.log(a_min), 0.0, n_lna))

    def with_chi(self, chi_min: float, chi_max: float, n_chi: int) -> Grids:
        return replace(self, chi=np.geomspace(chi_min, chi_max, n_chi))

    def with_k(self, k: npt.NDArray | None) -> Grids:
        return replace(self, k=k)

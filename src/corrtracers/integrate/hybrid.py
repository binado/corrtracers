r"""Hybrid integrator: exact :class:`FFTLog` at low :math:`\ell` and :class:`Limber` above."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array

from corrtracers.integrate.base import Integrator, TransferFn, WindowFn


@dataclass(frozen=True, kw_only=True)
class Hybrid:
    r"""Split multipoles at ``ell_split`` between ``low`` and ``high`` integrators.

    Multipoles with :math:`\ell < \ell_{\mathrm{split}}` are evaluated with
    ``low`` (typically :class:`~corrtracers.integrate.FFTLog`), and multipoles
    with :math:`\ell \ge \ell_{\mathrm{split}}` are evaluated with ``high``
    (typically :class:`~corrtracers.integrate.Limber`).

    Parameters
    ----------
    low
        Integrator used for :math:`\ell < \ell_{\mathrm{split}}`.
    high
        Integrator used for :math:`\ell \ge \ell_{\mathrm{split}}`.
    ell_split
        Positive multipole threshold separating the two regimes.
    """

    low: Integrator
    high: Integrator
    ell_split: float

    def __post_init__(self) -> None:
        if self.ell_split <= 0:
            raise ValueError(f"ell_split must be positive, got {self.ell_split}")
        if self.low.zmin != self.high.zmin or self.low.zmax != self.high.zmax:
            raise ValueError(
                "low and high integrators must share [zmin, zmax]; got "
                f"[{self.low.zmin}, {self.low.zmax}] and [{self.high.zmin}, {self.high.zmax}]"
            )

    @property
    def zmin(self) -> float:
        r"""Lower redshift edge of the :math:`\chi` grid."""
        return self.low.zmin

    @property
    def zmax(self) -> float:
        r"""Upper redshift edge of the :math:`\chi` grid."""
        return self.low.zmax

    def spectra(
        self,
        terms: Sequence[Sequence[str]],
        windows: WindowFn,
        transfers: TransferFn,
        pref: npt.ArrayLike,
        ells: npt.NDArray,
        chi_range: tuple[float, float],
        cosmology: Perturbations,
    ) -> Array:
        r"""Signal spectra combining ``low`` and ``high`` across ``ell_split``."""
        ells_arr = np.asarray(ells, dtype=float)
        pref_arr = jnp.asarray(pref)
        low_mask = ells_arr < self.ell_split
        high_mask = ~low_mask

        if not np.any(low_mask):
            return self.high.spectra(
                terms, windows, transfers, pref_arr, ells_arr, chi_range, cosmology
            )
        if not np.any(high_mask):
            return self.low.spectra(
                terms, windows, transfers, pref_arr, ells_arr, chi_range, cosmology
            )

        low_idx = np.flatnonzero(low_mask)
        high_idx = np.flatnonzero(high_mask)
        cl_low = self.low.spectra(
            terms,
            windows,
            transfers,
            pref_arr[low_idx],
            ells_arr[low_idx],
            chi_range,
            cosmology,
        )
        cl_high = self.high.spectra(
            terms,
            windows,
            transfers,
            pref_arr[high_idx],
            ells_arr[high_idx],
            chi_range,
            cosmology,
        )
        combined = jnp.concatenate([cl_low, cl_high], axis=0)
        if np.array_equal(low_idx, np.arange(low_idx.size)):
            return combined
        order = np.argsort(np.concatenate([low_idx, high_idx]))
        return combined[order]

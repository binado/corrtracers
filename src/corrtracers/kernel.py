from dataclasses import dataclass, field
from typing import Optional, Dict, List

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline


@dataclass
class Kernel:
    """
    Container for tracer kernel computation results with 1D interpolation along k.

    Attributes
    ----------
    k : np.ndarray
        Wavenumber array, shape (n_ell, n_k). Each multipole ℓ has its own k grid.
    kernel : np.ndarray
        Kernel values Δ_ℓ(k), shape (n_ell, n_k).
    ells : np.ndarray
        Multipole moments, shape (n_ell,).
    """

    k: np.ndarray
    kernel: np.ndarray
    ells: np.ndarray
    _interpolators: List[CubicSpline] = field(default_factory=list, init=False)
    _ell_map: Dict[float, int] = field(default_factory=dict, init=False)

    def __post_init__(self):
        """Create 1D interpolators for each ell."""
        self._interpolators = []
        self._ell_map = {}

        for i, ell in enumerate(self.ells):
            self._ell_map[ell] = i

            # Ensure k is sorted for CubicSpline
            k_row = self.k[i]
            kernel_row = self.kernel[i]

            if not np.all(k_row[:-1] <= k_row[1:]):
                sort_idx = np.argsort(k_row)
                k_row = k_row[sort_idx]
                kernel_row = kernel_row[sort_idx]

            self._interpolators.append(
                CubicSpline(k_row, kernel_row, extrapolate=False)
            )

    def __call__(
        self, k: npt.ArrayLike, ell: Optional[npt.ArrayLike] = None
    ) -> np.ndarray:
        """
        Interpolate kernel to arbitrary k points for specified ells.

        Parameters
        ----------
        k : array_like
            Wavenumber values for interpolation.
        ell : array_like, optional
            Multipole values for interpolation. Must be a subset of self.ells.
            If None, returns kernels for all stored ells.

        Returns
        -------
        np.ndarray
            Interpolated kernel values Δ_ℓ(k) with shape (n_ell_requested, n_k_requested).
        """
        k = np.atleast_1d(k)

        if ell is None:
            target_ells = self.ells
        else:
            target_ells = np.atleast_1d(ell)

        results = []
        for ell_val in target_ells:
            if ell_val not in self._ell_map:
                raise ValueError(f"Multipole ell={ell_val} not found in kernel data.")

            idx = self._ell_map[ell_val]
            interp = self._interpolators[idx]
            results.append(interp(k))

        return np.nan_to_num(np.array(results))

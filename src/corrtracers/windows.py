"""
Redshift window functions for tomographic binning.

This module provides window function classes that can be applied to
number density distributions n(z) for tomographic binning in angular
power spectrum calculations.

Examples
--------
Create a top-hat binned kernel:

>>> from corrtracers.windows import TopHatWindow
>>> from corrtracers.kernel import DensityKernel
>>> window = TopHatWindow(z_center=0.1, z_width=0.05)
>>> kernel = DensityKernel.from_survey(cosmology, survey, bias=1.5)
>>> binned_kernel = kernel.apply_window(window)

Create Gaussian-smoothed tomographic bins:

>>> from corrtracers.windows import GaussianWindow
>>> bins = [GaussianWindow(z_center=z, sigma=0.02) for z in [0.05, 0.10, 0.15]]
>>> binned_kernels = [kernel.apply_window(w) for w in bins]
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
import warnings

import numpy as np
import numpy.typing as npt


@dataclass
class WindowFunction(ABC):
    """
    Abstract base class for redshift window functions.

    Window functions are used to select or weight galaxies in redshift
    space for tomographic binning. They are applied multiplicatively
    to the number density distribution n(z).

    Attributes
    ----------
    z_center : float
        Central redshift of the window.
    """

    z_center: float

    @abstractmethod
    def __call__(self, z: npt.NDArray) -> npt.NDArray:
        """
        Evaluate window function at given redshifts.

        Parameters
        ----------
        z : npt.NDArray
            Redshift array.

        Returns
        -------
        npt.NDArray
            Window function values, same shape as z.
        """
        pass

    def convolve(
        self, nz: npt.NDArray, z: npt.NDArray, normalize: bool = True
    ) -> npt.NDArray:
        """
        Convolve window function with number density n(z).

        Parameters
        ----------
        nz : npt.NDArray
            Number density array corresponding to redshifts z.
        z : npt.NDArray
            Redshift array.
        normalize : bool, optional
            If True, normalize the convolved distribution so that its integral
            over z is 1. Default is True.

        Returns
        -------
        npt.NDArray
            Convolved number density: n(z) * window(z).

        Warns
        -----
        UserWarning
            If normalization is requested but integral is zero, normalization
            is skipped and a warning is issued.

        Raises
        ------
        ValueError
            If integral is non-finite (NaN or inf) or negative when normalize=True.
        """
        pdf = nz * self(z)
        if normalize:
            integral = np.trapezoid(pdf, z)
            # Handle both scalar and array integrals
            integral_scalar = np.asarray(integral)
            
            if not np.all(np.isfinite(integral_scalar)):
                raise ValueError(
                    "Cannot normalize windowed n(z): integral is non-finite (NaN or inf)."
                )
            if np.any(integral_scalar < 0):
                raise ValueError(
                    "Cannot normalize windowed n(z): integral is negative."
                )
            
            # Check for zero integrals
            near_zero = np.abs(integral_scalar) < np.finfo(float).eps * 10
            if np.any(near_zero):
                warnings.warn(
                    "Cannot normalize windowed n(z): integral is zero. Returning unnormalized result.",
                    UserWarning,
                    stacklevel=2,
                )
            else:
                # Normalize using the integral (broadcasting if needed)
                # For multidimensional arrays, we need to reshape integral for broadcasting
                if integral_scalar.ndim > 0:
                    # Add dimensions to match pdf shape for broadcasting
                    integral_broadcast = integral_scalar.reshape(
                        integral_scalar.shape + (1,) * (pdf.ndim - integral_scalar.ndim)
                    )
                    np.divide(pdf, integral_broadcast, out=pdf)
                else:
                    np.divide(pdf, integral, out=pdf)
        return pdf

    @property
    def name(self) -> str:
        """Return descriptive name for the window."""
        return f"{self.__class__.__name__}(z={self.z_center:.3f})"


@dataclass
class TopHatWindow(WindowFunction):
    """
    Top-hat (rectangular) window function.

    Selects galaxies within a redshift bin [z_center - z_width/2, z_center + z_width/2].
    Returns 1.0 inside the bin and 0.0 outside.

    Parameters
    ----------
    z_center : float
        Central redshift of the bin.
    z_width : float
        Total width of the bin.

    Attributes
    ----------
    z_min : float
        Lower edge of the bin (z_center - z_width/2).
    z_max : float
        Upper edge of the bin (z_center + z_width/2).

    Examples
    --------
    >>> window = TopHatWindow(z_center=0.1, z_width=0.05)
    >>> z = np.linspace(0, 0.2, 100)
    >>> w = window(z)  # 1.0 for 0.075 <= z <= 0.125, else 0.0
    """

    z_width: float

    def __post_init__(self) -> None:
        """Validate that the bin width is positive."""
        if self.z_width <= 0.0:
            raise ValueError(f"z_width must be positive, got {self.z_width}")

    @property
    def z_min(self) -> float:
        """Lower edge of the bin."""
        return self.z_center - self.z_width / 2

    @property
    def z_max(self) -> float:
        """Upper edge of the bin."""
        return self.z_center + self.z_width / 2

    def __call__(self, z: npt.NDArray) -> npt.NDArray:
        """
        Evaluate top-hat window.

        Parameters
        ----------
        z : npt.NDArray
            Redshift array.

        Returns
        -------
        npt.NDArray
            1.0 where z_min <= z <= z_max, 0.0 elsewhere.
        """
        z = np.asarray(z)
        return np.where((z >= self.z_min) & (z <= self.z_max), 1.0, 0.0)

    @property
    def name(self) -> str:
        """Return descriptive name for the window."""
        return f"TopHat(z=[{self.z_min:.3f}, {self.z_max:.3f}])"


@dataclass
class GaussianWindow(WindowFunction):
    """
    Gaussian window function with normalized PDF.

    Applies Gaussian weighting centered at z_center with standard deviation sigma.
    Useful for smooth tomographic bins that reduce edge effects.

    Parameters
    ----------
    z_center : float
        Central redshift (mean of Gaussian).
    sigma : float
        Standard deviation of the Gaussian. Must be positive.

    Notes
    -----
    The window returns a normalized Gaussian probability density function (PDF).
    This is relevant when applying Gaussian windows manually to custom number
    densities.

    Examples
    --------
    >>> window = GaussianWindow(z_center=0.1, sigma=0.02)
    >>> z = np.linspace(0, 0.2, 100)
    >>> w = window(z)  # Normalized Gaussian PDF peaked at z=0.1
    """

    sigma: float

    def __post_init__(self):
        if self.sigma <= 0:
            raise ValueError("Gaussian window `sigma` must be positive.")

    def __call__(self, z: npt.NDArray) -> npt.NDArray:
        """
        Evaluate normalized Gaussian window (PDF).

        Parameters
        ----------
        z : npt.NDArray
            Redshift array.

        Returns
        -------
        npt.NDArray
            Normalized Gaussian PDF: (1 / (sigma * sqrt(2*pi))) * exp(-0.5 * ((z - z_center) / sigma)^2).
        """
        z = np.asarray(z)
        normalization = 1.0 / (self.sigma * np.sqrt(2.0 * np.pi))
        return normalization * np.exp(-0.5 * ((z - self.z_center) / self.sigma) ** 2)

    @property
    def name(self) -> str:
        """Return descriptive name for the window."""
        return f"Gaussian(z={self.z_center:.3f}, σ={self.sigma:.3f})"

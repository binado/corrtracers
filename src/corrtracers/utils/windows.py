"""
Host-side (NumPy) helpers for redshift binning.

Window functions select or weight sources in redshift space for tomographic
binning; ``get_distribution_bins`` builds equal-probability bins,
``photoz_bin_probability`` the photo-z bin selection and
``lognormal_bin_probability`` a relative-error (e.g. distance) bin selection. They run
before a :class:`~corrtracers.Model` is constructed and are not traced by JAX.

Examples
--------
>>> import numpy as np
>>> from corrtracers.utils.windows import TopHatWindow
>>> z = np.linspace(0, 0.2, 100)
>>> window = TopHatWindow(z_center=0.1, z_width=0.05)
>>> nz_bin = window(z)
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.special import erf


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

    def __post_init__(self) -> None:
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


def get_distribution_bins(
    z: npt.NDArray,
    pdf: npt.NDArray,
    n_bins: int,
    *,
    z_min: float = 0.0,
    z_max: float | None = None,
) -> npt.NDArray:
    """Return bin edges that split a tabulated PDF into equal probability mass.

    Given an un-normalized probability density function ``pdf`` sampled on grid ``z``,
    compute ``n_bins + 1`` edges such that each bin ``[edges[i], edges[i+1]]`` contains
    the same fraction of the total probability.

    The CDF is constructed via trapezoidal integration so non-uniform ``z`` grids are
    handled correctly. The inverse CDF is evaluated at evenly spaced probability levels
    via linear interpolation, giving sub-grid accuracy at each edge.

    Parameters
    ----------
    z : npt.NDArray
        Monotonically increasing redshift (or coordinate) grid.
    pdf : npt.NDArray
        Un-normalized probability density sampled on ``z``.  Must have the same
        length as ``z`` and a strictly positive integral over ``[z_min, z_max]``.
    n_bins : int
        Number of equal-probability bins to create.  Must be positive.
    z_min : float, optional
        Lower edge of the domain to consider.  Defaults to ``0.0``.
    z_max : float or None, optional
        Upper edge of the domain to consider.  Defaults to ``z[-1]``.

    Returns
    -------
    npt.NDArray
        Array of ``n_bins + 1`` monotonically increasing edge positions spanning
        ``[z_min, z_max]``.

    Raises
    ------
    ValueError
        If ``n_bins < 1``, ``z_min >= z_max``, or the PDF integrates to zero over
        the requested domain.

    Examples
    --------
    >>> import numpy as np
    >>> z = np.linspace(0.0, 3.0, 1000)
    >>> pdf = np.ones_like(z)          # uniform — equal bins are evenly spaced
    >>> edges = get_distribution_bins(z, pdf, n_bins=5)
    >>> np.allclose(edges, np.linspace(0.0, 3.0, 6), atol=1e-3)
    True
    """
    if n_bins < 1:
        raise ValueError("n_bins must be positive.")
    z_max = float(z[-1]) if z_max is None else z_max
    if z_min >= z_max:
        raise ValueError("z_min must be smaller than z_max.")

    # Restrict to [z_min, z_max], injecting the boundary points if not on the grid.
    z_block = np.unique(
        np.concatenate([[z_min], z[(z > z_min) & (z < z_max)], [z_max]])
    )
    pdf_block = np.interp(z_block, z, pdf)

    # Trapezoidal CDF (consistent with np.trapezoid used elsewhere in the package).
    area = 0.5 * (pdf_block[1:] + pdf_block[:-1]) * np.diff(z_block)
    cdf = np.concatenate([[0.0], np.cumsum(area)])
    if cdf[-1] <= 0:
        raise ValueError(
            "Cannot infer equal-probability bins from a zero-integral PDF."
        )
    cdf /= cdf[-1]

    # Invert the CDF at evenly spaced probability levels via linear interpolation.
    return np.interp(np.linspace(0.0, 1.0, n_bins + 1), cdf, z_block)


def lognormal_bin_probability(
    x: npt.ArrayLike, xmin: float, xmax: float, sigma_relative: float
) -> npt.NDArray:
    """Probability that a source at true ``x`` is measured inside ``[xmin, xmax]``.

    Log-normal measurement error with relative width ``sigma_relative``
    (Eq. 2.17 of Giani et al. 2023), i.e. the erf bin-selection used for
    photometric-redshift or luminosity-distance bins.
    """
    x = np.asarray(x, dtype=float)
    scale = sigma_relative * np.sqrt(2.0)
    u_hi = (np.log(xmax) - np.log(x)) / scale
    u_lo = (np.log(xmin) - np.log(x)) / scale
    return 0.5 * (erf(u_hi) - erf(u_lo))


def photoz_bin_probability(
    z: npt.ArrayLike, z_min: float, z_max: float, sigma_0: float
) -> npt.NDArray:
    r"""Probability that a source at true ``z`` has its photo-z inside ``[z_min, z_max]``.

    Gaussian photo-z error of width :math:`\sigma_z = \sigma_0 (1 + z)`, the
    Euclid convention (:math:`\sigma_0 = 0.05`), so

    .. math::

        p(z) = \frac{1}{2}\left[
            \mathrm{erf}\left(\frac{z_{\max} - z}{\sqrt{2}\,\sigma_z}\right)
            - \mathrm{erf}\left(\frac{z_{\min} - z}{\sqrt{2}\,\sigma_z}\right)
        \right].

    Unlike :func:`lognormal_bin_probability` (:math:`\sigma_z = \sigma\, z`), the
    scatter stays finite as :math:`z \to 0`.

    Parameters
    ----------
    z
        True redshifts.
    z_min, z_max
        Photo-z bin edges.
    sigma_0
        Photo-z scatter at :math:`z = 0`.

    Returns
    -------
    numpy.ndarray
        Selection probability at each ``z``.
    """
    z = np.asarray(z, dtype=float)
    scale = sigma_0 * (1.0 + z) * np.sqrt(2.0)
    return 0.5 * (erf((z_max - z) / scale) - erf((z_min - z) / scale))

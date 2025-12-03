from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline

from corrtracers.camb import N_POINTS_DEFAULT_CAMB, CAMBQuantities
from corrtracers.cosmology import BaseCosmology, CAMBCosmology, TransferFunction
from corrtracers.fftlog import create_fftlog_and_grid, radial_integral
from corrtracers.surveys import NumberCountsSurvey
from corrtracers.utils import decompose_separable_projection, safe_interpolate

SPHERICAL_COLLAPSE_THRESHOLD = 1.686  # Critical density for collapse


@dataclass
class KernelInterpolator:
    """
    Container for tracer kernel computation results with 1D interpolation along k.

    Attributes
    ----------
    k : np.ndarray
        Wavenumber array, shape (n_ell, n_k). Each multipole has its own k grid.
    kernel : np.ndarray
        Kernel values, shape (n_ell, n_k).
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
            Interpolated kernel values with shape (n_ell_requested, n_k_requested).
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


class Kernel(ABC):
    """
    Abstract base for individual physics contributions to observable kernels.

    Each kernel contribution independently computes its own window function,
    transfer function, and kernel via FFTLog integration. Contributions can be
    combined by summing their kernels to form a total observable kernel.

    The kernel is computed as:

    .. math::

        \\Delta_\\ell(k) = T(k) \\int d\\chi \\, W(\\chi) \\, D(z(\\chi)) \\, j_\\ell^{(n)}(k\\chi)

    where:
        - W(chi) is the window function (tracer-specific)
        - D(z) is the growth factor
        - j_ell^{(n)} is the n-th derivative of spherical Bessel function
        - T(k) is an optional k-dependent transfer function

    Attributes
    ----------
    derivative_order : int
        Order of Bessel derivative (0 for standard, 1 for first derivative).
        Set as class attribute in subclasses.
    transfer_function_type : TransferFunction
        Type of transfer function this kernel represents.
        Set as class attribute in subclasses.
    cosmology : BaseCosmology
        Cosmology instance for computing distances and growth
    z : np.ndarray
        Redshift array
    _kernel : Optional[KernelInterpolator]
        Cached kernel after compute_kernel() is called

    Examples
    --------
    >>> from corrtracers.cosmology import CCLCosmology
    >>> cosmology = CCLCosmology(...)
    >>> z = np.linspace(0.0, 2.0, 100)
    >>> nz = np.exp(-((z - 0.5) / 0.2) ** 2)  # Gaussian n(z)
    >>> density = DensityKernel(cosmology, z, nz, bias=1.5)
    >>> ells = np.arange(2, 1001)
    >>> kernel = density.compute_kernel(ells)
    """

    # Subclasses must set these class attributes
    derivative_order: int = 0
    transfer_function_type: TransferFunction

    def __init__(
        self,
        cosmology: BaseCosmology,
        z: npt.ArrayLike,
    ):
        """
        Initialize kernel contribution.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        z : array_like
            Redshift array
        """
        self.cosmology = cosmology
        self.z = np.asarray(z)
        self._kernel: Optional[KernelInterpolator] = None

    @property
    def chi(self) -> np.ndarray:
        """Comoving distance array corresponding to redshifts."""
        return self.cosmology.comoving_radial_distance(self.z)

    @abstractmethod
    def window_function(self, chi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute radial window function W(chi).

        Each contribution defines its own window function that encodes
        the physics of how that contribution traces the matter field.

        Parameters
        ----------
        chi : np.ndarray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        np.ndarray
            Window function values W(chi)
        """
        pass

    def transfer_function(
        self, k: np.ndarray, z: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Compute k-dependent transfer function T(k).

        Default implementation returns T(k) = 1.0 for all k. Override this
        method in subclasses that need k-dependent factors (e.g., peculiar
        velocity uses T(k) = 1/k).

        Parameters
        ----------
        k : np.ndarray
            Wavenumber array in 1/Mpc

        Returns
        -------
        np.ndarray
            Transfer function values, same shape as k
        """
        if z is None:
            z = self.z
        return self.cosmology.transfer_function(k, z, self.transfer_function_type)

    def compute_kernel(
        self,
        ells: npt.ArrayLike,
        nfftlog: int = 1024,
        bias: float = 0.1,
        lowring: bool = True,
        padding_nfolds: int = 2,
    ) -> KernelInterpolator:
        """
        Compute kernel using FFTLog integration.

        The kernel integrates the window function and growth factor against
        spherical Bessel functions:

        .. math::

            \\Delta_\\ell(k) = T(k) \\int d\\chi \\, W(\\chi) \\, D(z(\\chi)) \\, j_\\ell^{(n)}(k\\chi)

        Parameters
        ----------
        ells : array_like
            Multipole moments to compute
        nfftlog : int, default=1024
            FFTLog grid size for integration
        bias : float, default=0.1
            FFTLog bias parameter for optimal sampling
        lowring : bool, default=True
            Whether to use low-ringing condition in FFTLog
        padding_nfolds : int, default=2
            Number of padding folds to reduce aliasing artifacts

        Returns
        -------
        KernelInterpolator
            Kernel object with k, kernel arrays and 2D interpolation capability

        See Also
        --------
        corrtracers.fftlog.create_fftlog_and_grid : FFTLog setup
        corrtracers.fftlog.radial_integral : Radial integration implementation
        """

        ells = np.asarray(ells)
        chi = self.chi
        z = self.z

        # Create FFTLog instance for this contribution's derivative order
        fftlog, grid, mask = create_fftlog_and_grid(
            chi,
            ells,
            nfftlog,
            bias,
            lowring,
            derivative_order=self.derivative_order,
            padding_nfolds=padding_nfolds,
        )

        window = self.window_function(chi)
        # Get growth function
        # growth_function = self.cosmology.normalized_growth_factor(z)

        # Get transfer_function
        transfer_function = self.transfer_function(grid.k, z)
        tk, tz = decompose_separable_projection(transfer_function)
        # Compute integrand: W(chi) * D(z)
        # tz_of_chi = safe_interpolate(chi, tz, grid.r, fill_value=0.0)
        integrand = window * tz

        # should_swap_axes = grid.k.ndim == 2
        # if should_swap_axes:
        #     # k has shape (n_ell, n_k)
        #     # need to change to (n_k, n_ell)
        #     integrand = np.swapaxes(integrand, 0, 1)
        #
        # Perform FFTLog integration
        integrand_interp, kernel_result = radial_integral(fftlog, grid, chi, integrand)

        # if should_swap_axes:
        #     # the result now has shape (n_k, n_ell, n_k)
        #     # need to take the diagonal!
        #     kernel_result = np.einsum("iki->ki", kernel_result)

        # Apply k-dependent transfer function
        kernel_result *= tk
        # transfer = self.transfer_function(grid.k)
        # kernel_result = kernel_result * transfer

        # Mask to valid region (exclude artifacts from padding)
        k_masked = grid.k[..., mask]
        kernel_masked = kernel_result[..., mask]

        result = KernelInterpolator(k=k_masked, kernel=kernel_masked, ells=ells)
        self._kernel = result
        return result

    @property
    def kernel(self) -> KernelInterpolator:
        """
        Access cached kernel.

        Returns
        -------
        KernelInterpolator
            Cached kernel computed by compute_kernel()

        Raises
        ------
        ValueError
            If compute_kernel() has not been called yet

        Examples
        --------
        >>> density = DensityContribution(cosmology, survey, bias=1.5)
        >>> ells = np.arange(2, 101)
        >>> density.compute_kernel(ells)
        >>> # Access cached kernel
        >>> k_interp = density.kernel
        >>> kernel_vals = k_interp(k_array, ell_array)
        """
        if self._kernel is None:
            raise ValueError(
                f"Kernel not computed for {self.__class__.__name__}. "
                "Call compute_kernel() first."
            )
        return self._kernel


class DensityKernel(Kernel):
    """
    Density contrast kernel with galaxy bias b(z).

    This is the dominant contribution to galaxy clustering, representing
    the correlation between galaxies and the underlying matter density field,
    modulated by a bias parameter.

    Window function:

    .. math::

        W(\\chi) = b(z) \\times \\frac{dn}{d\\chi}

    Transfer function: T(k) = 1.0

    Derivative order: 0 (standard spherical Bessel functions)

    Transfer function type: DENSITY_CONTRAST

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)
    bias : float or array_like, default=1.0
        Galaxy bias b(z). Can be:
            - Scalar float: constant bias at all redshifts
            - Array matching z shape: redshift-dependent bias

    Attributes
    ----------
    nz : np.ndarray
        Normalized number density, shape matching z
    bias : np.ndarray
        Galaxy bias as function of redshift, shape matching z

    Examples
    --------
    >>> # Constant bias with arbitrary (unnormalized) n(z)
    >>> z = np.linspace(0.0, 2.0, 100)
    >>> nz = np.exp(-((z - 0.5) / 0.2) ** 2)  # Gaussian n(z) - doesn't need to be normalized
    >>> density = DensityKernel(cosmology, z, nz, bias=1.5)

    >>> # Redshift-dependent bias: b(z) = 1.5 * (1 + z)^0.5
    >>> bias_z = 1.5 * (1 + z)**0.5
    >>> density = DensityKernel(cosmology, z, nz, bias=bias_z)

    >>> # Compute kernel
    >>> ells = np.arange(2, 1001)
    >>> kernel = density.compute_kernel(ells)

    >>> # Create from Survey object
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    """

    derivative_order = 0  # Standard Bessel functions
    transfer_function_type = TransferFunction.DENSITY_CONTRAST

    def __init__(
        self,
        cosmology: BaseCosmology,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: npt.ArrayLike = 1.0,
    ):
        super().__init__(cosmology, z)
        self.nz = np.asarray(nz)
        self.bias = np.asarray(bias)

        # Validate nz array shape
        if self.nz.shape != self.z.shape:
            raise ValueError(
                f"Number density array shape {self.nz.shape} does not match "
                f"redshift shape {self.z.shape}"
            )

        # Normalize nz
        nz_norm = np.trapezoid(self.nz, self.z)
        if nz_norm > 0:
            self.nz = self.nz / nz_norm

        # Expand scalar bias to z-dependent array
        if self.bias.ndim == 0:
            self.bias = self.bias * np.ones_like(self.z)

        # Validate bias array shape
        if self.bias.shape != self.z.shape:
            raise ValueError(
                f"Bias array shape {self.bias.shape} does not match "
                f"redshift shape {self.z.shape}"
            )

    @classmethod
    def from_survey(
        cls,
        cosmology: BaseCosmology,
        survey: NumberCountsSurvey,
        bias: npt.ArrayLike = 1.0,
        z: Optional[npt.ArrayLike] = None,
    ) -> "DensityKernel":
        """
        Create DensityKernel from a Survey instance.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with redshift distribution
        bias : float or array_like, default=1.0
            Galaxy bias b(z)
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        DensityKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(cosmology, z_new, nz_new, bias)
        return cls(cosmology, survey.z, survey.normalized_nz, bias)

    def _normalized_dn_dchi(self, chi: np.ndarray) -> np.ndarray:
        """
        Compute normalized comoving number density dn/dchi.

        Parameters
        ----------
        chi : np.ndarray
            Comoving distance array in Mpc

        Returns
        -------
        np.ndarray
            Normalized dn/dchi values at input chi
        """
        z = safe_interpolate(self.chi, self.z, chi, fill_value=0.0)

        # Interpolate normalized n(z) to chi grid
        nz_chi = safe_interpolate(self.z, self.nz, z, fill_value=0.0)

        # Get Hubble parameter for dn/dz -> dn/dchi conversion
        hubble_parameter = self.cosmology.hubble_parameter(z, units="inverse_Mpc")

        # Convert dn/dz to dn/dchi: dn/dchi = dn/dz * dz/dchi = dn/dz * H(z)
        dn_dchi = nz_chi * hubble_parameter

        return dn_dchi

    def window_function(self, chi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute density window function.

        .. math::

            W^{\\mathrm{density}}(\\chi) = b(z) \\times \\frac{dn}{d\\chi}

        The window function combines the galaxy bias with the comoving
        number density. The factor dn/dchi is obtained by converting the
        survey's dn/dz using dn/dchi = dn/dz * H(z).

        Parameters
        ----------
        chi : np.ndarray, optional
            Comoving distance array in Mpc. If None, uses survey's chi grid.


        Returns
        -------
        np.ndarray
            Window function values, same shape as input chi (or self.chi)
        """
        if chi is None:
            # Use survey's native grid
            chi = self.chi
            bias = self.bias
        else:
            bias = safe_interpolate(self.chi, self.bias, chi, fill_value=1.0)

        dn_dchi = self._normalized_dn_dchi(chi)

        # W^density(chi) = b(z) * dn/dchi
        return bias * dn_dchi


class DensityPNGKernel(DensityKernel):
    """
    Density kernel with primordial non-Gaussianity (PNG) correction.

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)
    bias : float or array_like, default=1.0
        Galaxy bias b(z)
    f_NL : float, default=0.0
        Local-type primordial non-Gaussianity parameter
    p : float, default=1.0
        Universal relation parameter for PNG bias
    """

    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        cosmology: BaseCosmology,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: npt.ArrayLike = 1.0,
        f_NL: float = 0.0,
        p: float = 1.0,
    ):
        super().__init__(cosmology, z, nz, bias)
        self.f_NL = f_NL
        self.p = p

    @classmethod
    def from_survey(
        cls,
        cosmology: BaseCosmology,
        survey: NumberCountsSurvey,
        bias: npt.ArrayLike = 1.0,
        f_NL: float = 0.0,
        p: float = 1.0,
        z: Optional[npt.ArrayLike] = None,
    ) -> "DensityPNGKernel":
        """
        Create DensityPNGKernel from a Survey instance.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with redshift distribution
        bias : float or array_like, default=1.0
            Galaxy bias b(z)
        f_NL : float, default=0.0
            Local-type primordial non-Gaussianity parameter
        p : float, default=1.0
            Universal relation parameter for PNG bias
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        DensityPNGKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(cosmology, z_new, nz_new, bias, f_NL, p)
        return cls(cosmology, survey.z, survey.normalized_nz, bias, f_NL, p)

    def window_function(self, chi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute density window function with PNG correction.
        Assumes the universal relation for the local PNG bias coefficient.

        .. math::

            W^{\\mathrm{density}}(\\chi) = \\left[b(z) + \\Delta b_{\\mathrm{PNG}}(k, z)\\right] \\times \\frac{dn}{d\\chi}

        where the PNG bias correction is:

        .. math::

            \\Delta b_{\\mathrm{PNG}}(k, z) = 3 f_{\\mathrm{NL}} (b(z) - p) \\delta_c \\frac{\\Omega_m H_0^2}{k^2 T(k) D(z)}

        Parameters
        ----------
        chi : np.ndarray, optional
            Comoving distance array in Mpc. If None, uses survey's chi grid.

        Returns
        -------
        np.ndarray
            Window function values, same shape as input chi (or self.chi)
        """
        if chi is None:
            # Use survey's native grid
            chi = self.chi
            bias = self.bias
        else:
            bias = safe_interpolate(self.chi, self.bias, chi, fill_value=1.0)

        dn_dchi = self._normalized_dn_dchi(chi)
        b_phi = 2 * (bias - self.p) * SPHERICAL_COLLAPSE_THRESHOLD
        return b_phi * self.f_NL * dn_dchi


class CMBLensingKernel(Kernel):
    """
    CMB lensing kernel contribution.

    This kernel describes the lensing of the Cosmic Microwave Background (CMB)
    by large-scale structure. It traces the integrated mass distribution
    between us and the surface of last scattering.

    Window function:

    .. math::

        W^{\\mathrm{CMB\\ lensing}}(\\chi) = \\frac{\\chi_* - \\chi}{\\chi_* \\chi}

    where :math:`\\chi_*` is the comoving distance to the CMB last scattering surface.

    Transfer function: T(k) = 1.0

    Derivative order: 0 (standard spherical Bessel functions)

    Transfer function type: WEYL_POTENTIAL

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance
    z : array_like
        Redshift array (from z_min to z_star)
    z_star : float, optional
        Redshift of last scattering surface. If None, try to get from cosmology.

    Examples
    --------
    >>> z = np.geomspace(0.01, 1100, 100)
    >>> cmb_lensing = CMBLensingKernel(cosmology, z, z_star=1100)
    >>> ells = np.arange(2, 1001)
    >>> kernel = cmb_lensing.compute_kernel(ells)
    """

    derivative_order = 0  # Standard Bessel functions
    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        cosmology: CAMBCosmology,
        z: npt.ArrayLike,
        z_star: Optional[float] = None,
    ):
        """
        Initialize CMB lensing kernel.

        Parameters
        ----------
        cosmology : CAMBCosmology
            Cosmology instance.
        z : array_like
            Redshift array (from z_min to z_star).
        z_star : float, optional
            Redshift of last scattering surface. If None, try to get from cosmology.
        """
        # Get redshift of last scattering
        if z_star is None:
            z_star = cosmology.quantities.z_star

        self.z_star = z_star
        self.chi_star = cosmology.comoving_radial_distance(z_star)

        # Resample redshift arrays to geometric grid up to z_star
        z = np.asarray(z)
        z_cmb = np.geomspace(z[0], self.z_star, z.shape[0])
        params = cosmology.quantities.params.copy()
        z_resampled_cmb = np.geomspace(z[0], self.z_star, N_POINTS_DEFAULT_CAMB)
        params.Transfer.PK_redshifts = z_resampled_cmb[::-1]
        cosmology_cmb_quantities = CAMBQuantities(params, z_cmb)
        cosmology_cmb = CAMBCosmology(cosmology_cmb_quantities)

        super().__init__(cosmology_cmb, z_cmb)

    def window_function(self, chi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute CMB lensing window function.

        .. math::

            W^{\\mathrm{CMB\\ lensing}}(\\chi) = \\frac{3 \\Omega_m H_0^2}{2 c^2} \\frac{\\chi}{a(\\chi)} \\frac{\\chi_* - \\chi}{\\chi_*}

        Parameters
        ----------
        chi : np.ndarray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        np.ndarray
            Window function values W(chi)
        """
        if chi is None:
            chi = self.chi

        chi_star = self.cosmology.chi_star
        return (chi_star - chi) / (chi_star * chi)


class PeculiarVelocityKernel(Kernel):
    """
    Peculiar velocity kernel contribution.

    This kernel describes the radial peculiar velocity field, which traces
    the velocity potential and appears in redshift-space distortions and
    direct velocity measurements.

    Window function:

    .. math::

        W^{\\mathrm{peculiar\\ velocity}}(\\chi) = H(z) \\times f(z) \\times (1+z)^{-1} \\times \\frac{dn}{d\\chi}

    where:
        - H(z) is the Hubble parameter
        - f(z) is the growth rate
        - (1+z)^{-1} is the redshift evolution factor
        - dn/dchi is the comoving number density

    Transfer function: T(k) = 1/k (velocity transfer function)

    Derivative order: 1 (first derivative of spherical Bessel functions)

    Transfer function type: DENSITY_CONTRAST

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)
    """

    derivative_order = 1  # First derivative of Bessel functions for velocity
    transfer_function_type = TransferFunction.DENSITY_CONTRAST

    def __init__(
        self,
        cosmology: BaseCosmology,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
    ):
        """
        Initialize peculiar velocity kernel.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        z : array_like
            Redshift array
        nz : array_like
            Number density dn/dz (will be normalized internally)
        """
        super().__init__(cosmology, z)
        self.nz = np.asarray(nz)

        # Validate nz array shape
        if self.nz.shape != self.z.shape:
            raise ValueError(
                f"Number density array shape {self.nz.shape} does not match "
                f"redshift shape {self.z.shape}"
            )

        # Normalize nz
        nz_norm = np.trapezoid(self.nz, self.z)
        if nz_norm > 0:
            self.nz = self.nz / nz_norm

    @classmethod
    def from_survey(
        cls,
        cosmology: BaseCosmology,
        survey: NumberCountsSurvey,
        z: Optional[npt.ArrayLike] = None,
    ) -> "PeculiarVelocityKernel":
        """
        Create PeculiarVelocityKernel from a Survey instance.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with redshift distribution
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        PeculiarVelocityKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(cosmology, z_new, nz_new)
        return cls(cosmology, survey.z, survey.normalized_nz)

    def _normalized_dn_dchi(self, chi: np.ndarray) -> np.ndarray:
        """
        Compute normalized comoving number density dn/dchi.

        Parameters
        ----------
        chi : np.ndarray
            Comoving distance array in Mpc

        Returns
        -------
        np.ndarray
            Normalized dn/dchi values at input chi
        """
        z = safe_interpolate(self.chi, self.z, chi, fill_value=0.0)

        # Interpolate normalized n(z) to chi grid
        nz_chi = safe_interpolate(self.z, self.nz, z, fill_value=0.0)

        # Get Hubble parameter for dn/dz -> dn/dchi conversion
        hubble_parameter = self.cosmology.hubble_parameter(z, units="inverse_Mpc")

        # Convert dn/dz to dn/dchi: dn/dchi = dn/dz * dz/dchi = dn/dz * H(z)
        dn_dchi = nz_chi * hubble_parameter

        return dn_dchi

    def window_function(self, chi: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Compute peculiar velocity window function.

        .. math::

            W^{\\mathrm{u}}(\\chi) = H(z) \\times f(z) \\times (1+z)^{-1} \\times \\frac{dn}{d\\chi}

        The window function combines:
            - Hubble parameter H(z)
            - Growth rate f(z)
            - Redshift evolution factor (1+z)^{-1}
            - Comoving number density dn/dchi

        Parameters
        ----------
        chi : np.ndarray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        np.ndarray
            Window function values W(chi)
        """
        if chi is None:
            # Use survey's native grid
            chi = self.chi
            z = self.z
        else:
            # Interpolate z from chi
            z = safe_interpolate(self.chi, self.z, chi, fill_value=0.0)

        # Get cosmological quantities
        hubble_parameter = self.cosmology.hubble_parameter(z, units="inverse_Mpc")
        growth_rate = self.cosmology.growth_rate(z)

        # Get dn/dchi
        dn_dchi = self._normalized_dn_dchi(chi)

        # W^u(chi) = H * f / a * dn/dchi = H * f * (1+z)^{-1} * dn/dchi
        return hubble_parameter * growth_rate * dn_dchi / (1 + z)

    def transfer_function(
        self, k: np.ndarray, z: np.ndarray | None = None
    ) -> np.ndarray:
        """
        Compute k-dependent transfer function T(k) = 1/k for peculiar velocity.

        The 1/k factor accounts for the velocity transfer function.

        Parameters
        ----------
        k : np.ndarray
            Wavenumber array in 1/Mpc
        z : np.ndarray, optional
            Redshift array

        Returns
        -------
        np.ndarray
            Transfer function values, same shape as base transfer function
        """
        if z is None:
            z = self.z
        # For peculiar velocity, we need to override the base transfer function
        # to include the 1/k factor
        base_transfer = super().transfer_function(k, z)
        return base_transfer / k[..., None]

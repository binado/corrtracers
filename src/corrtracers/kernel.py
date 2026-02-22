from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Self

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.fftlog import create_fftlog_and_grid, radial_integral
from corrtracers.params import BiasBinding, Parameter
from corrtracers.surveys import NumberCountsSurvey
from corrtracers.utils import safe_interpolate

if TYPE_CHECKING:
    from corrtracers.windows import WindowFunction

SPHERICAL_COLLAPSE_THRESHOLD: Final[float] = 1.686  # Critical density for collapse


@dataclass(frozen=True)
class KernelEvalContext:
    """Context object that controls kernel evaluation mode.

    When ``derivative_param`` is set, ``window_function`` dispatches to
    ``window_function_derivative`` instead of the normal computation.
    """

    derivative_param: str | None = None


@njit(parallel=True)
def batch_interp(
    x_grid: npt.NDArray, y_grid: npt.NDArray, x_new: npt.NDArray
) -> npt.NDArray:
    """
    Numba optimized batch linear interpolation.

    Parameters
    ----------
    x_grid : ndarray
        Grid x values, shape (n_batch, n_grid)
    y_grid : ndarray
        Grid y values, shape (n_batch, n_grid)
    x_new : ndarray
        Target x values, shape (n_batch, n_target)

    Returns
    -------
    out : ndarray
        Interpolated values, shape (n_batch, n_target)
    """
    n_batch = x_grid.shape[0]
    n_out = x_new.shape[1]
    out = np.empty((n_batch, n_out), dtype=y_grid.dtype)

    for i in prange(n_batch):  # type: ignore[misc]
        # np.interp is supported natively in Numba
        out[i, :] = np.interp(x_new[i], x_grid[i], y_grid[i])

    return out


@dataclass
class KernelInterpolator:
    """
    Container for tracer kernel computation results with 1D interpolation along k.

    Attributes
    ----------
    k : npt.NDArray
        Wavenumber array, shape (n_ell, n_k). Each multipole has its own k grid.
    kernel : npt.NDArray
        Kernel values, shape (n_ell, n_k).
    ells : npt.NDArray
        Multipole moments, shape (n_ell,).
    """

    k: npt.NDArray
    kernel: npt.NDArray
    ells: npt.NDArray
    _ell_map: dict[float, int] = field(default_factory=dict, init=False)

    def __post_init__(self):
        """Create ell map for indexing."""
        self._ell_map = {ell: i for i, ell in enumerate(self.ells)}

    def __call__(
        self, k: npt.ArrayLike, ell: npt.ArrayLike | None = None
    ) -> npt.NDArray:
        """
        Interpolate kernel to arbitrary k points for specified ells.

        Uses Numba-optimized parallel batch interpolation.

        Parameters
        ----------
        k : array_like
            Wavenumber values for interpolation.
        ell : array_like, optional
            Multipole values for interpolation. Must be a subset of self.ells.
            If None, returns kernels for all stored ells.

        Returns
        -------
        npt.NDArray
            Interpolated kernel values with shape (n_ell_requested, n_k_requested).
        """
        k_target = np.atleast_1d(k)

        if ell is None:
            target_ells = self.ells
        else:
            target_ells = np.atleast_1d(ell)

        # Get row indices for requested ells
        try:
            row_indices = np.array([self._ell_map[ell_val] for ell_val in target_ells])
        except KeyError as e:
            raise ValueError(f"Multipole ell={e.args[0]} not found in kernel data.")

        # Select sub-arrays for the batch
        # shape: (n_rows, n_grid)
        batch_k_grid = self.k[row_indices]
        batch_kernel = self.kernel[row_indices]

        # Prepare target k for batch interpolation
        # batch_interp expects x_new to be (n_batch, n_target)
        # We broadcast k_target to match the number of rows
        n_rows = len(row_indices)
        batch_k_target = np.broadcast_to(k_target, (n_rows, len(k_target)))

        # Perform parallel interpolation
        return batch_interp(batch_k_grid, batch_kernel, batch_k_target)  # type: ignore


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
    z : npt.NDArray
        Redshift array
    _kernel : KernelInterpolator | None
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
        z: npt.ArrayLike,
    ):
        """
        Initialize kernel contribution.

        Parameters
        ----------
        z : array_like
            Redshift array
        """
        self.z = np.asarray(z)
        self._kernel: KernelInterpolator | None = None

    def chi(self, cosmology: BaseCosmology) -> npt.NDArray:
        """Comoving distance array corresponding to redshifts."""
        return cosmology.comoving_radial_distance(self.z)

    @abstractmethod
    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute radial window function W(chi).

        Each contribution defines its own window function that encodes
        the physics of how that contribution traces the matter field.

        Parameters
        ----------
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        pass

    def transfer_function(
        self,
        cosmology: BaseCosmology,
        k: npt.NDArray,
        z: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """
        Compute k-dependent transfer function T(k).

        Parameters
        ----------
        k : npt.NDArray
            Wavenumber array in 1/Mpc

        Returns
        -------
        npt.NDArray
            Transfer function values, same shape as k
        """
        if z is None:
            z = self.z
        return cosmology.transfer_function(k, z, self.transfer_function_type)

    def get_transfer_k(self, cosmology: BaseCosmology, k: npt.NDArray) -> npt.NDArray:
        """
        Compute k-dependent part of transfer function T(k).
        """
        return cosmology.get_transfer_k(k, self.transfer_function_type)

    def get_transfer_z(self, cosmology: BaseCosmology, z: npt.NDArray) -> npt.NDArray:
        """
        Compute z-dependent part of transfer function T(z).
        """
        return cosmology.get_transfer_z(z, self.transfer_function_type)

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        """
        Compute ell-dependent prefactor for kernel.
        """
        return np.ones_like(ells)

    def limber_integrand(
        self,
        cosmology: BaseCosmology,
        z: npt.NDArray,
        ells: npt.NDArray,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute the integrand for Limber approximation.
        """
        chi = cosmology.comoving_radial_distance(z)
        ells_batched_shape = ells.shape + (1,) * chi.ndim
        k = (ells + 0.5).reshape(ells_batched_shape) / chi
        return (
            self.window_function(cosmology, chi, context)
            * self.transfer_function(cosmology, k, z)
            * self.ell_prefactor(ells).reshape(ells_batched_shape)
        )

    def compute_kernel(
        self,
        ells: npt.ArrayLike,
        cosmology: BaseCosmology,
        nfftlog: int = 1024,
        bias: float = 0.1,
        lowring: bool = True,
        padding_nfolds: int = 2,
        zmin: float = 1e-3,
        context: KernelEvalContext | None = None,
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
        zmin : float, default=1e-3
            Minimum redshift for FFTLog integration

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
        # Clip redshift array to avoid numerical issues
        z = np.clip(self.z, zmin, None)
        chi = cosmology.comoving_radial_distance(z)

        # 1. Create FFTLog grid for all ells
        # This generates grid.k with shape (N_ell, N_fftlog)
        fftlog, grid, mask = create_fftlog_and_grid(
            chi,
            ells,
            nfftlog,
            bias,
            lowring,
            derivative_order=self.derivative_order,
            padding_nfolds=padding_nfolds,
        )

        # 2. Get separable transfer functions directly
        # T(z) - depends only on z
        tz = self.get_transfer_z(cosmology, z)

        # T(k) - evaluate on FFTLog grid.k
        # We evaluate on the flattened array for efficiency
        tk = self.get_transfer_k(cosmology, grid.k.flatten()).reshape(grid.k.shape)

        # 3. Compute radial integral
        # Integrand is W(chi) * T(z)
        window = self.window_function(cosmology, chi, context)
        integrand = window * tz

        # radial_integral broadcasts the 1D integrand to the 2D grid
        _, kernel_result = radial_integral(fftlog, grid, chi, integrand)

        # Apply k-dependent transfer function
        kernel_result *= tk

        # Apply ell prefactor
        kernel_result *= self.ell_prefactor(ells)[:, np.newaxis]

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


class NumberCountsKernel(Kernel):
    """
    Base class for kernels that use a number density distribution n(z).

    This class provides common functionality for kernels that depend on
    a galaxy/source redshift distribution, including normalization and
    conversion from dn/dz to dn/dchi.

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)

    Attributes
    ----------
    nz : npt.NDArray
        Normalized number density, shape matching z
    """

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
    ):
        super().__init__(z)
        self.nz = np.asarray(nz)

        if self.nz.shape != self.z.shape:
            raise ValueError(
                f"Number density array shape {self.nz.shape} does not match "
                f"redshift shape {self.z.shape}"
            )

        nz_norm = np.trapezoid(self.nz, self.z)
        if nz_norm > 0:
            self.nz = self.nz / nz_norm

    def _normalized_dn_dchi(
        self, cosmology: BaseCosmology, chi: npt.NDArray
    ) -> npt.NDArray:
        """
        Compute normalized comoving number density dn/dchi.

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array in Mpc

        Returns
        -------
        npt.NDArray
            Normalized dn/dchi values at input chi
        """
        z = safe_interpolate(self.chi(cosmology), self.z, chi, fill_value=0.0)
        nz_chi = safe_interpolate(self.z, self.nz, z, fill_value=0.0)
        hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
        return nz_chi * hubble_parameter

    def apply_window(self, window: "WindowFunction") -> Self:
        """
        Apply a redshift window function to create a binned kernel.

        Returns a new kernel instance with the number density n(z) multiplied
        by the window function. The resulting n(z) is NOT renormalized, preserving
        the relative amplitude information needed for proper cross-correlations.

        Uses shallow copy to preserve all subclass attributes automatically.

        Parameters
        ----------
        window : WindowFunction
            Window function to apply (e.g., TopHatWindow, GaussianWindow).

        Returns
        -------
        Self
            New kernel instance with windowed n(z). Returns the same type as the
            instance (e.g., DensityKernel if called on DensityKernel instance).

        Examples
        --------
        >>> from corrtracers.windows import TopHatWindow
        >>> window = TopHatWindow(z_center=0.1, z_width=0.05)
        >>> binned_kernel = kernel.apply_window(window)
        """
        new_kernel = copy.copy(self)
        new_kernel.nz = self.nz * window(self.z)
        new_kernel._kernel = None
        return new_kernel


class DensityKernel(NumberCountsKernel):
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
    bias : float or Parameter or BiasBinding, default=1.0
        Scalar galaxy bias amplitude for this observable/bin.

    Attributes
    ----------
    nz : npt.NDArray
        Normalized number density, shape matching z
    bias : float
        Scalar galaxy bias amplitude

    Examples
    --------
    >>> # Constant bias with arbitrary (unnormalized) n(z)
    >>> z = np.linspace(0.0, 2.0, 100)
    >>> nz = np.exp(-((z - 0.5) / 0.2) ** 2)  # Gaussian n(z) - doesn't need to be normalized
    >>> density = DensityKernel(cosmology, z, nz, bias=1.5)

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
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: float | Parameter | BiasBinding = 1.0,
    ):
        super().__init__(z, nz)
        if isinstance(bias, BiasBinding):
            self.bias = bias.value
            self.bias_binding = bias
        elif isinstance(bias, Parameter):
            self.bias_binding = BiasBinding.from_parameter(bias)
            self.bias = self.bias_binding.value
        else:
            self.bias = float(bias)
            self.bias_binding = None

    def bias_derivative_params(self) -> tuple[str, ...]:
        """Return supported derivative labels for bias amplitude."""
        if self.bias_binding is None:
            return ("b1",)
        if self.bias_binding.name == "b1":
            return ("b1",)
        return ("b1", self.bias_binding.name)

    def supports_bias_derivative_param(self, param: str) -> bool:
        """Check whether ``param`` matches this kernel's bias derivative label."""
        return param in self.bias_derivative_params()

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        bias: float | Parameter | BiasBinding = 1.0,
        z: npt.ArrayLike | None = None,
    ) -> "DensityKernel":
        """
        Create DensityKernel from a Survey instance.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with redshift distribution
        bias : float or Parameter or BiasBinding, default=1.0
            Scalar galaxy bias amplitude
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
            return cls(z_new, nz_new, bias)
        return cls(survey.z, survey.normalized_nz, bias)

    def _base_window(
        self, cosmology: BaseCosmology, chi: npt.NDArray | None = None
    ) -> npt.NDArray:
        """Bias-free window: dn/dchi."""
        if chi is None:
            chi = self.chi(cosmology)
        return self._normalized_dn_dchi(cosmology, chi)

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute density window function.

        .. math::

            W^{\\mathrm{density}}(\\chi) = b(z) \\times \\frac{dn}{d\\chi}

        The window function combines the galaxy bias with the comoving
        number density. The factor dn/dchi is obtained by converting the
        survey's dn/dz using dn/dchi = dn/dz * H(z).

        Parameters
        ----------
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses survey's chi grid.
        context : KernelEvalContext, optional
            If provided with a ``derivative_param``, dispatches to
            ``window_function_derivative`` instead.

        Returns
        -------
        npt.NDArray
            Window function values, same shape as input chi (or self.chi)
        """
        if context and context.derivative_param:
            return self.window_function_derivative(
                cosmology, context.derivative_param, chi
            )

        if chi is None:
            chi = self.chi(cosmology)
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)

        # W^density(chi) = b(z) * dn/dchi
        return self.bias * dn_dchi

    def window_function_derivative(
        self, cosmology: BaseCosmology, param: str, chi: npt.NDArray | None = None
    ) -> npt.NDArray:
        """Compute dW/dparam analytically.

        Parameters
        ----------
        param : str
            Parameter name (``"b1"`` for galaxy bias).
        chi : npt.NDArray, optional
            Comoving distance array.

        Returns
        -------
        npt.NDArray
        """
        if self.supports_bias_derivative_param(param):
            return self._base_window(cosmology, chi)
        raise ValueError(
            f"Unknown derivative param '{param}' for {type(self).__name__}"
        )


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
    bias : float or Parameter or BiasBinding, default=1.0
        Scalar galaxy bias amplitude
    f_NL : float, default=0.0
        Local-type primordial non-Gaussianity parameter
    p : float, default=1.0
        Universal relation parameter for PNG bias
    bphi : float or Parameter or BiasBinding, optional
        PNG bias coefficient b_phi(z). If provided, bypasses the universal
        relation b_phi = 2(b-p)delta_c.
    """

    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: float | Parameter | BiasBinding = 1.0,
        f_NL: float = 0.0,
        p: float = 1.0,
        bphi: float | Parameter | BiasBinding | None = None,
    ):
        super().__init__(z, nz, bias)
        self.f_NL = f_NL
        self.p = p

        bphi_value: float | None
        if isinstance(bphi, BiasBinding):
            self.bphi_binding = bphi
            bphi_value = bphi.value
        elif isinstance(bphi, Parameter):
            self.bphi_binding = BiasBinding.from_parameter(bphi)
            bphi_value = self.bphi_binding.value
        else:
            self.bphi_binding = None
            bphi_value = bphi

        # Store scalar bphi. None uses universality relation.
        if bphi_value is None:
            self.bphi = None
            return

        self.bphi = bphi_value

    def bphi_derivative_params(self) -> tuple[str, ...]:
        """Return supported derivative labels for PNG bias amplitude."""
        if self.bphi is None:
            return ()
        if self.bphi_binding is None:
            return ("bphi",)
        if self.bphi_binding.name == "bphi":
            return ("bphi",)
        return ("bphi", self.bphi_binding.name)

    def supports_bphi_derivative_param(self, param: str) -> bool:
        """Check whether ``param`` matches this kernel's bphi derivative label."""
        return param in self.bphi_derivative_params()

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        bias: float | Parameter | BiasBinding = 1.0,
        z: npt.ArrayLike | None = None,
        f_NL: float = 0.0,
        p: float = 1.0,
        bphi: float | Parameter | BiasBinding | None = None,
    ) -> "DensityPNGKernel":
        """
        Create DensityPNGKernel from a Survey instance.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with redshift distribution
        bias : float or Parameter or BiasBinding, default=1.0
            Scalar galaxy bias amplitude
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.
        f_NL : float, default=0.0
            Local-type primordial non-Gaussianity parameter
        p : float, default=1.0
            Universal relation parameter for PNG bias
        bphi : float or Parameter or BiasBinding, optional
            PNG bias coefficient b_phi(z). If provided, bypasses the
            universal relation b_phi = 2(b-p)delta_c.

        Returns
        -------
        DensityPNGKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(z_new, nz_new, bias, f_NL, p, bphi)
        return cls(survey.z, survey.normalized_nz, bias, f_NL, p, bphi)

    @classmethod
    def from_density_kernel(
        cls,
        density_kernel: DensityKernel,
        f_NL: float = 0.0,
        p: float = 1.0,
        bphi: float | Parameter | BiasBinding | None = None,
    ) -> "DensityPNGKernel":
        """
        Create DensityPNGKernel from an existing DensityKernel.

        This factory method is useful when you already have a DensityKernel
        instance and want to add PNG corrections with the same cosmology,
        redshift grid, number density, and bias.

        Parameters
        ----------
        density_kernel : DensityKernel
            Existing density kernel to copy parameters from
        f_NL : float, default=0.0
            Local-type primordial non-Gaussianity parameter
        p : float, default=1.0
            Universal relation parameter for PNG bias
        bphi : float or Parameter or BiasBinding, optional
            PNG bias coefficient b_phi(z). If provided, bypasses the
            universal relation b_phi = 2(b-p)delta_c.

        Returns
        -------
        DensityPNGKernel
            PNG kernel with parameters copied from density_kernel

        Examples
        --------
        >>> # Create standard density kernel
        >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
        >>>
        >>> # Create companion PNG kernel with same setup
        >>> png = DensityPNGKernel.from_density_kernel(
        ...     density, f_NL=10.0, p=1.0
        ... )
        >>>
        >>> # Or with explicit b_phi
        >>> png_custom = DensityPNGKernel.from_density_kernel(
        ...     density, f_NL=10.0, bphi=2.5
        ... )
        """
        return cls(
            z=density_kernel.z,
            nz=density_kernel.nz,
            bias=density_kernel.bias_binding
            if density_kernel.bias_binding is not None
            else density_kernel.bias,
            f_NL=f_NL,
            p=p,
            bphi=bphi,
        )

    def _get_bphi(
        self, cosmology: BaseCosmology, chi: npt.NDArray | None = None
    ) -> npt.NDArray:
        """Resolve bphi from explicit value or universal relation."""
        if chi is None:
            chi = self.chi(cosmology)

        if self.bphi is None:
            bphi = 2 * (self.bias - self.p) * SPHERICAL_COLLAPSE_THRESHOLD
        else:
            bphi = self.bphi
        return bphi * np.ones_like(chi)

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute density window function with PNG correction.

        If bphi is provided, uses that directly. Otherwise, assumes the
        universal relation for the local PNG bias coefficient:

            b_phi = 2(b - p) * delta_c

        where delta_c approx. 1.686 is the spherical collapse threshold.

        .. math::

            W^{\\mathrm{PNG}}(\\chi) = b_\\phi f_{\\mathrm{NL}} \\frac{dn}{d\\chi}

        The full PNG bias correction in Fourier space is:

        .. math::

            \\Delta b_{\\mathrm{PNG}}(k, z) = 3 b_\\phi f_{\\mathrm{NL}} \\frac{\\Omega_m H_0^2}{k^2 T(k) D(z)}

        Parameters
        ----------
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses survey's chi grid.
        context : KernelEvalContext, optional
            If provided with a ``derivative_param``, dispatches to
            ``window_function_derivative`` instead.

        Returns
        -------
        npt.NDArray
            Window function values, same shape as input chi (or self.chi)
        """
        if context and context.derivative_param:
            return self.window_function_derivative(
                cosmology, context.derivative_param, chi
            )

        # Early exit if no PNG signal
        if self.f_NL == 0.0:
            return np.zeros_like(chi if chi is not None else self.chi(cosmology))

        bphi = self._get_bphi(cosmology, chi)
        dn_dchi = self._base_window(cosmology, chi)

        return bphi * self.f_NL * dn_dchi

    def window_function_derivative(
        self, cosmology: BaseCosmology, param: str, chi: npt.NDArray | None = None
    ) -> npt.NDArray:
        """Compute dW/dparam analytically for PNG kernel.

        Supported parameters:

        - ``"f_NL"``: dW/df_NL = bphi * dn/dchi
        - ``"bphi"``: dW/dbphi = f_NL * dn/dchi  (requires explicit bphi)

        Falls back to ``DensityKernel.window_function_derivative`` for ``"b1"``.
        """
        base = self._base_window(cosmology, chi)
        if param == "f_NL":
            bphi = self._get_bphi(cosmology, chi)
            return bphi * base
        if self.supports_bphi_derivative_param(param):
            return self.f_NL * base
        return super().window_function_derivative(cosmology, param, chi)

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        """
        Compute ell prefactor for PNG kernel.

        Parameters
        ----------
        ells : npt.NDArray
            Multipole moments

        Returns
        -------
        npt.NDArray
            Ell prefactor values
        """
        return -1 * np.ones_like(ells)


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

    Notes
    -----
    See Eq.(31) of [1]_

    References
    ----------
    .. [1] https://arxiv.org/pdf/1812.05995
    """

    derivative_order = 0  # Standard Bessel functions
    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        z: npt.ArrayLike | None = None,
        z_star: float = 1100.0,
        zmin: float = 1e-3,
        npoints: int = 1024,
    ):
        """
        Initialize CMB lensing kernel.

        Parameters
        ----------
        z : array_like
            Redshift array (from z_min to z_star).
        z_star : float, optional
            Redshift of the last-scattering surface.
        zmin : float, optional
            Minimum redshift to consider. Default is 1e-3.
        npoints : int, optional
            Number of points to use for the redshift grid. Default is 1024.
        """
        # Resample redshift arrays to geometric grid up to z_star
        if z is not None:
            z = np.asarray(z)
            zmin = z[0]
            npoints = z.shape[0]
            if z_star < z[-1]:
                raise ValueError(
                    f"z_star={z_star} must be >= max(z)={z[-1]} for CMBLensingKernel."
                )
            self.z_star = float(z_star)
            z_cmb = z
        else:
            self.z_star = float(z_star)
            z_cmb = np.geomspace(zmin, self.z_star, npoints)

        super().__init__(z_cmb)

    def _validate_cosmology_support(self, cosmology: BaseCosmology) -> None:
        z_required = np.array([self.z[-1], self.z_star], dtype=np.float64)
        try:
            cosmology.comoving_radial_distance(z_required)
            cosmology.get_transfer_z(z_required, self.transfer_function_type)
        except Exception as exc:  # pragma: no cover - backend-specific failures
            raise ValueError(
                "CMBLensingKernel requires cosmology background and transfer support "
                f"up to z={self.z_star}. Configure cosmology accordingly."
            ) from exc

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute CMB lensing window function.

        .. math::

            W^{\\mathrm{CMB\\ lensing}}(\\chi) = \\frac{\\chi_* - \\chi}{\\chi_* \\chi}

        Parameters
        ----------
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        self._validate_cosmology_support(cosmology)
        if chi is None:
            chi = self.chi(cosmology)

        chi_star = cosmology.comoving_radial_distance(self.z_star)
        heaviside = (chi <= chi_star).astype(chi.dtype)
        return (chi_star - chi) / (chi_star * chi) * heaviside

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        return -ells * (ells + 1)


class WeakLensingKernel(NumberCountsKernel):
    """
    Weak gravitational lensing kernel contribution.

    This kernel describes cosmic shear from background source galaxies,
    which traces the Weyl potential integrated along the line of sight.

    Window function:

    .. math::

        W^{\\mathrm{weak\\ lensing}}(\\chi) = \\frac{dn}{d\\chi} \\frac{\\chi_* - \\chi}{\\chi_* \\chi}

    where:
        - dn/dchi is the normalized source galaxy distribution
        - chi_* is the comoving distance to the maximum source redshift

    Kernel:

    .. math::

        \\Delta_\\ell(k) = \\sqrt{\\frac{(\\ell+2)!}{(\\ell-2)!}} \\int d\\chi\\, W(\\chi)\\, \\mathcal{T}_{\\phi+\\psi}(k,\\chi)\\, j_\\ell(k\\chi)

    Note: CAMB's Weyl transfer function already includes the factor of -1/2.

    Transfer function type: WEYL_POTENTIAL

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance (must be CAMBCosmology for Weyl potential access)
    z : array_like
        Redshift array of source galaxies
    nz : array_like
        Source galaxy distribution dn/dz (will be normalized internally)

    References
    ----------
    .. [1] https://arxiv.org/pdf/1812.05995 Eqs. (28), (29)
    """

    derivative_order = 0  # Standard Bessel functions
    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
    ):
        """
        Initialize weak lensing kernel.

        Parameters
        ----------
        z : array_like
            Redshift array of source galaxies
        nz : array_like
            Source galaxy distribution dn/dz (will be normalized internally)
        """
        super().__init__(z, nz)

        # chi_star is the maximum source distance (from survey's zmax)
        self.z_star = float(self.z[-1])

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        z: npt.ArrayLike | None = None,
    ) -> "WeakLensingKernel":
        """
        Create WeakLensingKernel from a Survey instance.

        Parameters
        ----------
        cosmology : CAMBCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with source galaxy redshift distribution
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        WeakLensingKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(z_new, nz_new)
        return cls(survey.z, survey.normalized_nz)

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
        """
        Compute weak lensing window function with proper source integration.

        For an extended source distribution n(chi), the lensing efficiency at
        each lens distance chi requires integrating over all sources behind it:

        .. math::

            W^{\\mathrm{weak\\ lensing}}(\\chi) = \\frac{\\chi}{a(\\chi)}
            \\int_{\\chi}^{\\chi_*} d\\chi' \\, n(\\chi') \\frac{\\chi' - \\chi}{\\chi'}

        where n(chi') is the normalized source distribution (dn/dchi).

        Parameters
        ----------
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        if chi is None:
            chi = self.chi(cosmology)

        dn_dchi = self._normalized_dn_dchi(cosmology, chi)

        chi_lens = chi[:, np.newaxis]
        chi_source = chi[np.newaxis, :]

        with np.errstate(divide="ignore", invalid="ignore"):
            integrand = dn_dchi * (chi_source - chi_lens) / (chi_source * chi_lens)
            integrand = np.where(chi_source > chi_lens, integrand, 0.0)

        lensing_efficiency = np.trapezoid(integrand, chi, axis=1)

        return lensing_efficiency  # type: ignore

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        """
        Compute ell-dependent prefactor for weak lensing.

        .. math::

            \\sqrt{\\frac{(\\ell+2)!}{(\\ell-2)!}} = \\sqrt{(\\ell+2)(\\ell+1)\\ell(\\ell-1)}

        Parameters
        ----------
        ells : npt.NDArray
            Multipole moments

        Returns
        -------
        npt.NDArray
            Prefactor values
        """
        # sqrt((ell+2)! / (ell-2)!) = sqrt((ell+2)(ell+1)*ell*(ell-1))
        return -np.sqrt((ells + 2) * (ells + 1) * ells * (ells - 1))


class PeculiarVelocityKernel(NumberCountsKernel):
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

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        z: npt.ArrayLike | None = None,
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
            return cls(z_new, nz_new)
        return cls(survey.z, survey.normalized_nz)

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray | None = None,
        context: KernelEvalContext | None = None,
    ) -> npt.NDArray:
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
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.
        context : KernelEvalContext, optional
            Unused for this kernel (no analytic derivatives).

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        if chi is None:
            # Use survey's native grid
            chi = self.chi(cosmology)
            z = self.z
        else:
            # Interpolate z from chi
            z = safe_interpolate(self.chi(cosmology), self.z, chi, fill_value=0.0)

        # Get cosmological quantities
        hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
        growth_rate = cosmology.growth_rate(z)

        # Get dn/dchi
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)

        # W^u(chi) = H * f / a * dn/dchi = H * f * (1+z)^{-1} * dn/dchi
        return hubble_parameter * growth_rate * dn_dchi / (1 + z)

    def get_transfer_k(self, cosmology: BaseCosmology, k: npt.NDArray) -> npt.NDArray:
        """
        Compute k-dependent part of transfer function T(k) = 1/k.
        """
        base = super().get_transfer_k(cosmology, k)
        return base / k

    def transfer_function(
        self,
        cosmology: BaseCosmology,
        k: npt.NDArray,
        z: npt.NDArray | None = None,
    ) -> npt.NDArray:
        """
        Compute k-dependent transfer function T(k) = 1/k for peculiar velocity.

        The 1/k factor accounts for the velocity transfer function.

        Parameters
        ----------
        k : npt.NDArray
            Wavenumber array in 1/Mpc
        z : npt.NDArray, optional
            Redshift array

        Returns
        -------
        npt.NDArray
            Transfer function values, same shape as base transfer function
        """
        if z is None:
            z = self.z
        # For peculiar velocity, we need to override the base transfer function
        # to include the 1/k factor
        base_transfer = super().transfer_function(cosmology, k, z)
        return base_transfer / k

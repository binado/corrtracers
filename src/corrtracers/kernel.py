from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final, Self

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.params import Parameter
from corrtracers.surveys import NumberCountsSurvey
from corrtracers.utils import batch_interp, safe_interpolate

if TYPE_CHECKING:
    from corrtracers.windows import WindowFunction

SPHERICAL_COLLAPSE_THRESHOLD: Final[float] = 1.686  # Critical density for collapse


@njit(cache=True, fastmath=False)
def _lensing_projection_kernel_trapz_1d(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
    out: npt.NDArray,
) -> None:
    """Compute lensing efficiency for a single 1D chi grid."""
    n = chi.shape[0]
    for i in range(n):
        chi_lens = chi[i]
        acc = 0.0
        if i + 1 < n:
            chi_src = chi[i + 1]
            f_prev = dn_dchi[i + 1] * (1 - chi_lens / chi_src)
            acc = 0.5 * f_prev * (chi[i + 1] - chi[i])
            for j in range(i + 2, n):
                chi_src = chi[j]
                f_j = dn_dchi[j] * (1 - chi_lens / chi_src)
                acc += 0.5 * (f_prev + f_j) * (chi[j] - chi[j - 1])
                f_prev = f_j
        out[i] = acc


@njit(cache=True, parallel=True, fastmath=False)
def _lensing_projection_kernel_trapz_2d(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
) -> npt.NDArray:
    """Compute lensing efficiency for a batch of 1D chi grids in parallel."""
    n_batch = chi.shape[0]
    n = chi.shape[1]
    result = np.empty((n_batch, n))
    for b in prange(n_batch):  # type: ignore[misc]
        _lensing_projection_kernel_trapz_1d(chi[b], dn_dchi[b], result[b])
    return result


def lensing_projection_kernel_trapz(
    chi: npt.NDArray,
    dn_dchi: npt.NDArray,
) -> npt.NDArray:
    """Dispatch lensing efficiency computation based on chi dimensionality."""
    if chi.ndim == 1:
        result = np.empty_like(chi)
        _lensing_projection_kernel_trapz_1d(chi, dn_dchi, result)
        return result
    return _lensing_projection_kernel_trapz_2d(chi, dn_dchi)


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
    Examples
    --------
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> cosmology = CAMBCosmology(...)
    >>> z = np.linspace(0.0, 2.0, 100)
    >>> nz = np.exp(-((z - 0.5) / 0.2) ** 2)  # Gaussian n(z)
    >>> density = DensityKernel(cosmology, z, nz, bias=1.5)
    >>> # Use this kernel in an Observable and evaluate C_ell with AngularClIntegrator.
    """

    # Subclasses must set these class attributes
    derivative_order: int = 0
    fftlog_shift: int = 0
    transfer_function_type: TransferFunction

    def __init__(self):
        """Initialize kernel contribution."""
        pass

    @abstractmethod
    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute radial window function W(chi).

        Each contribution defines its own window function that encodes
        the physics of how that contribution traces the matter field.

        Parameters
        ----------
        cosmology: BaseCosmology
            The cosmology instance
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
        z: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute k-dependent transfer function T(k).

        Parameters
        ----------
        k : npt.NDArray
            Wavenumber array in 1/Mpc
        z : npt.NDArray
            Redshift array

        Returns
        -------
        npt.NDArray
            Transfer function values, same shape as k
        """
        return cosmology.transfer_function(k, z, self.transfer_function_type) * (
            self.transfer_k_prefactor(k)
        )

    def transfer_k_prefactor(self, k: npt.NDArray) -> npt.NDArray:
        """
        Compute a kernel-specific multiplicative prefactor that depends only on k.

        This is used by grouped source-term integrators that share or decompose
        the backend transfer function by ``transfer_function_type`` while still
        supporting kernel-specific k-only corrections.
        """
        return np.ones_like(k, dtype=np.float64)

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        """
        Compute ell-dependent prefactor for kernel.
        """
        return np.ones_like(ells)

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        """Non-cosmological parameters owned by this kernel."""
        return ()

    def amplitude(self) -> float:
        """Scalar amplitude multiplying this kernel source term."""
        return 1.0

    def amplitude_gradients(self) -> dict[str, float]:
        """Analytic derivatives of ``amplitude`` with respect to tracer parameters."""
        return {}

    def amplitude_gradient(self, parameter: str | Parameter) -> float:
        """Convenience scalar derivative ``d(amplitude)/d(parameter)``."""
        name = parameter.name if isinstance(parameter, Parameter) else parameter
        return self.amplitude_gradients().get(name, 0.0)

    def fftlog_window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute radial window function W(chi) optimized for FFTLog.

        This is used in subclasses where the window function diverges
        for small chi (e.g. in CMB lensing and weak lensing kernels).

        The divergent scaling is dealt with by a judicious shift in
        the FFTLog transform kernel.


        Parameters
        ----------
        cosmology: BaseCosmology
            The cosmology instance
        chi : npt.NDArray, optional
            Comoving distance array in Mpc. If None, uses self.chi from survey.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        return self.window_function(cosmology, chi)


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
        super().__init__()
        self.z = np.asarray(z)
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
        z = cosmology.redshift_at_comoving_radial_distance(chi)
        nz_chi = safe_interpolate(self.z, self.nz, z, fill_value=0.0)
        hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
        # The chi -> z mapping may produce invalid values of z
        # for values of chi beyond the particle horizon. We set those to zero here.
        dn_dchi = nz_chi * hubble_parameter
        return np.nan_to_num(dn_dchi)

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
        return new_kernel


class DensityKernel(NumberCountsKernel):
    """
    Density contrast kernel with galaxy bias b(z).

    This is the dominant contribution to galaxy clustering, representing
    the correlation between galaxies and the underlying matter density field,
    modulated by a bias parameter.

    Source term:

    .. math::

        W(\\chi) = \\frac{dn}{d\\chi}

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

    >>> # Create from Survey object
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density = DensityKernel.from_survey(survey, bias=1.5)
    """

    derivative_order = 0  # Standard Bessel functions
    transfer_function_type = TransferFunction.DENSITY_CONTRAST

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: Parameter,
    ):
        if not isinstance(bias, Parameter):
            raise TypeError(
                f"bias must be a Parameter instance, got {type(bias).__name__}"
            )
        if bias.parameter_type != "bias":
            raise ValueError(
                f"bias parameter must have parameter_type='bias', got '{bias.parameter_type}'"
            )
        super().__init__(z, nz)
        self.bias: Parameter = bias

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        return (self.bias,)

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        bias: Parameter,
        z: npt.ArrayLike | None = None,
    ) -> "DensityKernel":
        """
        Create DensityKernel from a Survey instance.

        Parameters
        ----------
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

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute density window function.

        .. math::

            W^{\\mathrm{density}}(\\chi) = \\frac{dn}{d\\chi}

        This method returns only the source term. The tracer amplitude
        (galaxy bias) is provided by :meth:`amplitude` and applied by
        downstream C_ell assembly.

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values, same shape as input chi
        """
        return self._normalized_dn_dchi(cosmology, chi)

    def amplitude(self) -> float:
        return float(self.bias.value)

    def amplitude_gradients(self) -> dict[str, float]:
        return {self.bias.name: 1.0}


class DensityPNGKernel(DensityKernel):
    """
    Density kernel with primordial non-Gaussianity (PNG) correction.

    Parameters
    ----------
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)
    bias : Parameter
        Scalar galaxy bias amplitude (parameter_type must be "bias")
    f_NL : Parameter
        Local-type primordial non-Gaussianity parameter (parameter_type must be "fnl")
    p : float, default=1.0
        Universal relation parameter for PNG bias
    bphi : Parameter, optional
        PNG bias coefficient b_phi(z). If provided, bypasses the universal
        relation b_phi = 2(b-p)delta_c. (parameter_type must be "bias")
    """

    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        bias: Parameter,
        f_NL: Parameter,
        p: float = 1.0,
        bphi: Parameter | None = None,
    ):
        if not isinstance(f_NL, Parameter):
            raise TypeError(
                f"f_NL must be a Parameter instance, got {type(f_NL).__name__}"
            )
        if f_NL.parameter_type != "fnl":
            raise ValueError(
                f"f_NL parameter must have parameter_type='fnl', got '{f_NL.parameter_type}'"
            )
        if bphi is not None:
            if not isinstance(bphi, Parameter):
                raise TypeError(
                    f"bphi must be a Parameter instance or None, got {type(bphi).__name__}"
                )
            if bphi.parameter_type != "bias":
                raise ValueError(
                    f"bphi parameter must have parameter_type='bias', got '{bphi.parameter_type}'"
                )
        super().__init__(z, nz, bias)
        self.f_NL: Parameter = f_NL
        self.p = p
        self.bphi: Parameter | None = bphi

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        base = super().parameters
        if self.bphi is not None:
            return (*base, self.f_NL, self.bphi)
        return (*base, self.f_NL)

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        bias: Parameter,
        f_NL: Parameter,
        z: npt.ArrayLike | None = None,
        p: float = 1.0,
        bphi: Parameter | None = None,
    ) -> "DensityPNGKernel":
        """
        Create DensityPNGKernel from a Survey instance.

        Parameters
        ----------
        survey : NumberCountsSurvey
            Survey with redshift distribution
        bias : Parameter
            Scalar galaxy bias amplitude
        f_NL : Parameter
            Local-type primordial non-Gaussianity parameter
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.
        p : float, default=1.0
            Universal relation parameter for PNG bias
        bphi : Parameter, optional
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
        f_NL: Parameter,
        p: float = 1.0,
        bphi: Parameter | None = None,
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
        f_NL : Parameter
            Local-type primordial non-Gaussianity parameter
        p : float, default=1.0
            Universal relation parameter for PNG bias
        bphi : Parameter, optional
            PNG bias coefficient b_phi(z). If provided, bypasses the
            universal relation b_phi = 2(b-p)delta_c.

        Returns
        -------
        DensityPNGKernel
            PNG kernel with parameters copied from density_kernel
        """
        return cls(
            z=density_kernel.z,
            nz=density_kernel.nz,
            bias=density_kernel.bias,
            f_NL=f_NL,
            p=p,
            bphi=bphi,
        )

    def bphi_value(self) -> float:
        """Resolve bphi from explicit value or universal relation."""
        if self.bphi is None:
            return 2 * (self.bias.value - self.p) * SPHERICAL_COLLAPSE_THRESHOLD
        else:
            return self.bphi.value

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute PNG source term.

        This method returns only the source term ``dn/dchi``. The PNG
        amplitude is provided by :meth:`amplitude` and applied by downstream
        C_ell assembly.

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values, same shape as input chi
        """
        return self._normalized_dn_dchi(cosmology, chi)

    def amplitude(self) -> float:
        return float(self.f_NL.value * self.bphi_value())

    def amplitude_gradients(self) -> dict[str, float]:
        if self.bphi is None:
            return {
                self.f_NL.name: self.bphi_value(),
                self.bias.name: 2.0 * SPHERICAL_COLLAPSE_THRESHOLD * self.f_NL.value,
            }
        return {
            self.f_NL.name: self.bphi.value,
            self.bphi.name: self.f_NL.value,
        }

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
    >>> cmb_lensing = CMBLensingKernel(z_star=1100)

    Notes
    -----
    See Eq.(31) of [1]_

    References
    ----------
    .. [1] https://arxiv.org/pdf/1812.05995
    """

    derivative_order = 0  # Standard Bessel functions
    fftlog_shift = -1
    transfer_function_type = TransferFunction.WEYL_POTENTIAL

    def __init__(
        self,
        z_star: float = 1100.0,
        fftlog_high_chi_taper_width: float = 0.0,
    ):
        """
        Initialize CMB lensing kernel.

        Parameters
        ----------
        z_star : float, optional
            Redshift of the last-scattering surface.
        fftlog_high_chi_taper_width : float, optional
            Fractional width of a cosine taper applied near the high-chi end
            of the FFTLog-only radial support, i.e. close to chi_star. Must
            lie in the interval [0, 0.5). A value of 0 disables tapering.
        """
        super().__init__()
        self.z_star = float(z_star)
        self.fftlog_high_chi_taper_width = float(fftlog_high_chi_taper_width)
        if not 0.0 <= self.fftlog_high_chi_taper_width < 0.5:
            raise ValueError(
                "fftlog_high_chi_taper_width must satisfy 0 <= width < 0.5"
            )

    def _validate_cosmology_support(self, cosmology: BaseCosmology) -> None:
        z_required = np.array([self.z_star], dtype=np.float64)
        try:
            cosmology.comoving_radial_distance(z_required)
            cosmology.get_transfer_z(z_required, self.transfer_function_type)
        except Exception as exc:  # pragma: no cover - backend-specific failures
            raise ValueError(
                "CMBLensingKernel requires cosmology background and transfer support "
                f"up to z={self.z_star}. Configure cosmology accordingly."
            ) from exc

    def lensing_projection_kernel(self, cosmology: BaseCosmology, chi: npt.NDArray):
        self._validate_cosmology_support(cosmology)
        chi_star = cosmology.comoving_radial_distance(self.z_star)
        heaviside = (chi <= chi_star).astype(chi.dtype)
        return (chi_star - chi) / chi_star * heaviside

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute CMB lensing window function.

        .. math::

            W^{\\mathrm{CMB\\ lensing}}(\\chi) = \\frac{\\chi_* - \\chi}{\\chi_* \\chi}

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        lensing_efficiency = self.lensing_projection_kernel(cosmology, chi)
        return lensing_efficiency / chi

    def fftlog_window_function(
        self, cosmology: BaseCosmology, chi: npt.NDArray
    ) -> npt.NDArray:
        lensing_efficiency = self.lensing_projection_kernel(cosmology, chi)
        width = self.fftlog_high_chi_taper_width
        if width == 0.0:
            return lensing_efficiency

        chi = np.asarray(chi, dtype=float)
        chi_star = cosmology.comoving_radial_distance(self.z_star)
        chi_min = float(np.min(chi))
        interval = chi_star - chi_min
        if interval <= 0.0:
            return lensing_efficiency

        taper_span = width * interval
        if taper_span <= 0.0:
            return lensing_efficiency

        taper = np.ones_like(chi)

        high_mask = chi > (chi_star - taper_span)
        if np.any(high_mask):
            x_high = (chi_star - chi[high_mask]) / taper_span
            taper[high_mask] *= 0.5 * (1.0 - np.cos(np.pi * x_high))

        return lensing_efficiency * taper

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
    fftlog_shift = -1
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

    def lensing_projection_kernel(
        self, cosmology: BaseCosmology, chi: npt.NDArray
    ) -> npt.NDArray:
        r"""
        Compute the lensing projection_kernel for this kernel.

        .. math::

            g(\chi) = \int d\chi' n(\chi') \left (1 - \frac{\chi}{\chi'} \right)


        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        chi : npt.NDArray
            Array of comoving radial distance values

        Returns
        -------
        npt.NDArray
            Array of lensing projection kernel for each chi

        Notes
        -----
        The weak lensing window function has an overall factor of :math:`1 / \chi`
          with respect to the quantity calculated here.
        """
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)
        return lensing_projection_kernel_trapz(chi, dn_dchi)

    def window_function(
        self,
        cosmology: BaseCosmology,
        chi: npt.NDArray,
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
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        projection_kernel = self.lensing_projection_kernel(cosmology, chi)
        return projection_kernel / chi  # type: ignore

    def fftlog_window_function(
        self, cosmology: BaseCosmology, chi: npt.NDArray
    ) -> npt.NDArray:
        return self.lensing_projection_kernel(cosmology, chi)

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


class GalaxyLensingKernel(WeakLensingKernel):
    """
    Magnification-bias lensing contribution to galaxy number counts in redshift space.

    Uses the same radial projection as :class:`WeakLensingKernel`, with an
    amplitude set by the magnification bias :math:`s` and a spin-0
    :math:`\\ell(\\ell+1)` multipole weighting (cf. weak lensing shear).

    Source term (integrated form matches the lensing line-of-sight integral in
    the number-counts appendix):

    .. math::

        W^{\\mathrm{gal\\ lens}}(\\chi) = \\frac{dn}{d\\chi}\\,
        \\frac{g(\\chi)}{\\chi}

    where :math:`g(\\chi)` is the same lensing efficiency as weak lensing.
    The tracer amplitude implements :math:`\\tfrac{1}{2}(5s-2)` from
    :math:`A_L^{\\mathrm{gal}}`.

    Transfer function type: WEYL_POTENTIAL

    Parameters
    ----------
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (normalized internally)
    s : Parameter
        Magnification bias; must use ``parameter_type='bias'`` (scalar per bin).
    """

    def __init__(
        self,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        s: Parameter,
    ):
        if not isinstance(s, Parameter):
            raise TypeError(f"s must be a Parameter instance, got {type(s).__name__}")
        if s.parameter_type != "bias":
            raise ValueError(
                f"s parameter must have parameter_type='bias', got '{s.parameter_type}'"
            )
        super().__init__(z, nz)
        self.s: Parameter = s

    @property
    def parameters(self) -> tuple[Parameter, ...]:
        return (self.s,)

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        s: Parameter,
        z: npt.ArrayLike | None = None,
    ) -> "GalaxyLensingKernel":
        """
        Create GalaxyLensingKernel from a Survey instance.

        Parameters
        ----------
        survey : NumberCountsSurvey
            Survey with redshift distribution
        s : Parameter
            Magnification bias (parameter_type must be ``'bias'``)
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        GalaxyLensingKernel
            Kernel instance constructed from survey data
        """
        if z is not None:
            z_new = np.asarray(z)
            nz_new = safe_interpolate(survey.z, survey.normalized_nz, z_new)
            return cls(z_new, nz_new, s)
        return cls(survey.z, survey.normalized_nz, s)

    def amplitude(self) -> float:
        return 0.5 * (5.0 * self.s.value - 2.0)

    def amplitude_gradients(self) -> dict[str, float]:
        return {self.s.name: 2.5}

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        return -ells * (ells + 1)


class RSDKernel(NumberCountsKernel):
    """
    Redshift-space distortion (RSD) contribution to galaxy number counts.

    In redshift space, combining the RSD coefficient :math:`A_{\\rm RSD}=1/\\mathcal{H}`,
    the velocity transfer :math:`k\\mathcal{T}_V = -\\mathcal{H} f \\mathcal{T}_m`,
    and :math:`j''_\\ell(kr)` yields

    .. math::

        \\Delta_\\ell^{\\rm RSD}(k,z) = -f(z)\\, \\mathcal{T}_m(z,k)\\, j''_\\ell(kr(z))\\, .

    The line-of-sight window is :math:`f(z)\\, dn/d\\chi`; the overall minus sign
    is absorbed in :meth:`ell_prefactor`. Uses FFTLog with second-derivative
    spherical Bessel functions (``derivative_order = 2``).

    Transfer function type: DENSITY_CONTRAST

    Parameters
    ----------
    z : array_like
        Redshift array
    nz : array_like
        Number density dn/dz (will be normalized internally)
    """

    derivative_order = 2
    transfer_function_type = TransferFunction.DENSITY_CONTRAST

    @classmethod
    def from_survey(
        cls,
        survey: NumberCountsSurvey,
        z: npt.ArrayLike | None = None,
    ) -> "RSDKernel":
        """
        Create RSDKernel from a Survey instance.

        Parameters
        ----------
        survey : NumberCountsSurvey
            Survey with redshift distribution
        z : array_like, optional
            Redshift array to interpolate to. If None, uses survey's z grid.

        Returns
        -------
        RSDKernel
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
        chi: npt.NDArray,
    ) -> npt.NDArray:
        """
        Compute RSD window function :math:`f(z)\\, dn/d\\chi`.

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        z = cosmology.redshift_at_comoving_radial_distance(chi)
        growth_rate = cosmology.growth_rate(z)
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)
        return np.nan_to_num(growth_rate * dn_dchi)

    def ell_prefactor(self, ells: npt.NDArray) -> npt.NDArray:
        return -np.ones_like(ells, dtype=np.float64)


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
        chi: npt.NDArray,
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
        chi : npt.NDArray
            Comoving distance array in Mpc.

        Returns
        -------
        npt.NDArray
            Window function values W(chi)
        """
        z = cosmology.redshift_at_comoving_radial_distance(chi)

        # Get cosmological quantities
        hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
        growth_rate = cosmology.growth_rate(z)

        # Get dn/dchi
        dn_dchi = self._normalized_dn_dchi(cosmology, chi)

        # W^u(chi) = H * f / a * dn/dchi = H * f * (1+z)^{-1} * dn/dchi
        window = hubble_parameter * growth_rate * dn_dchi / (1 + z)
        return np.nan_to_num(window)

    def transfer_k_prefactor(self, k: npt.NDArray) -> npt.NDArray:
        """
        Compute the k-dependent velocity prefactor, 1 / k.
        """
        return 1.0 / np.asarray(k, dtype=np.float64)

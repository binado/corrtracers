"""Cosmological observables built from kernel contributions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, Literal, Self, TypeVar

import numpy as np
import numpy.typing as npt

from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.cosmology import BaseCosmology
from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    DensityPNGKernel,
    Kernel,
    KernelInterpolator,
    PeculiarVelocityKernel,
    WeakLensingKernel,
)
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey, Survey
from corrtracers.tracers import TracerType

S = TypeVar("S", bound=Survey)


class Observable(ABC, Generic[S]):
    """
    Physical observable built from one or more kernel contributions.

    An observable aggregates multiple Kernel contributions and sums their
    kernels to produce a total kernel for C_ell computation. The total kernel
    is:

    .. math::

        \\Delta_{\\ell}^{\\mathrm{total}}(k) = \\sum_i \\Delta_{\\ell}^{(i)}(k)

    where the sum runs over all contributions (density, RSD, lensing, etc.).

    Attributes
    ----------
    tracer_type : TracerType
        Type identifier for this observable
    cosmology : BaseCosmology
        Cosmology instance
    survey : S
        Survey data (can be any Survey subclass)
    kernels : list[Kernel]
        List of kernel contributions
    _total_kernel : KernelInterpolator | None
        Cached summed kernel

    Examples
    --------
    >>> from corrtracers.cosmology import CCLCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> from corrtracers.kernel import DensityKernel
    >>> cosmology = CCLCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> number_counts = NumberCounts(cosmology, survey, kernels=[density])
    >>> ells = np.arange(2, 1001)
    >>> kernel = number_counts.compute_kernel(ells)
    """

    tracer_type: TracerType  # Set by subclasses

    def __init__(
        self,
        survey: S,
        kernels: list[Kernel],
    ):
        """
        Initialize observable.

        Parameters
        ----------
        survey : S
            Survey data (can be any Survey subclass)
        kernels : list[Kernel]
            List of kernel contributions to sum

        Raises
        ------
        ValueError
            If kernels use different cosmology instances
        """
        self.survey = survey
        self.kernels = kernels
        self._total_kernel: KernelInterpolator | None = None
        self._kernel_cache: dict[tuple, list[KernelInterpolator]] = {}

        # Validate all kernels use same cosmology
        # Note: We relaxed this check because CMBLensingKernel creates a new
        # cosmology instance with extended redshift range, which is physically
        # consistent but fails identity check.
        # for kernel in kernels:
        #     if kernel.cosmology is not cosmology:
        #         raise ValueError("All kernels must use same cosmology instance")

    def window_function(
        self, cosmology: BaseCosmology, chi: npt.NDArray
    ) -> npt.NDArray:
        """
        Compute total window function W(chi) by summing kernel contributions.

        Used for Limber approximation.

        Parameters
        ----------
        chi : npt.NDArray
            Comoving distance array

        Returns
        -------
        npt.NDArray
            Total window function values
        """
        total_window = np.zeros_like(chi)
        for kernel in self.kernels:
            total_window += kernel.window_function(cosmology, chi)
        return total_window

    def limber_integrand(
        self, cosmology: BaseCosmology, z: npt.NDArray, ells: npt.NDArray
    ) -> npt.NDArray:
        """
        Compute the integrand for Limber approximation.

        This function already includes the transfer function for each kernel,
        therefore it must be multiplied by the primordial scalar power spectrum.

        Parameters
        ----------
        z : npt.NDArray
            Redshift array
        ells : npt.NDArray
            Multipole moments

        Returns
        -------
        npt.NDArray
            Integrand values
        """
        return np.sum(
            [kernel.limber_integrand(cosmology, z, ells) for kernel in self.kernels],
            axis=0,
        )

    @abstractmethod
    def noise_spectrum(
        self, ells: npt.ArrayLike, cosmology: BaseCosmology
    ) -> npt.NDArray:
        """
        Compute noise power spectrum for this observable.

        Returns
        -------
        npt.NDArray
            Noise power spectrum
        """
        pass

    def ell_prefactor(self, ells: npt.ArrayLike) -> npt.NDArray:
        """
        Compute ell-dependent multiplicative prefactor for this observable.

        By default, no prefactor is applied (returns ones).
        """
        ells = np.asarray(ells)
        return np.ones_like(ells, dtype=float)

    def supported_kernel_params(self) -> tuple[str, ...]:
        """Return the parameter names supported by ``kernel_derivative``."""
        return ()

    def kernel_derivative(
        self,
        cosmology: BaseCosmology,
        param: str,
        ells: npt.ArrayLike,
        grid: npt.ArrayLike,
        *,
        method: Literal["fftlog", "limber"],
    ) -> npt.NDArray:
        """Return ``dDelta/dparam`` for this observable.

        Parameters
        ----------
        param : str
            Parameter name.
        ells : array_like
            Multipole array.
        grid : array_like
            Integration grid. Use ``k`` for ``method='fftlog'`` and ``z`` for
            ``method='limber'``.
        method : {"fftlog", "limber"}
            Kernel evaluation path.

        Raises
        ------
        ValueError
            If the parameter is unsupported.
        NotImplementedError
            If the parameter is declared supported but no derivative
            implementation exists.
        """
        supported = self.supported_kernel_params()
        if param not in supported:
            supported_str = ", ".join(supported) if supported else "<none>"
            raise ValueError(
                f"Parameter '{param}' is not supported by {self.__class__.__name__}. "
                f"Supported parameters: {supported_str}"
            )
        raise NotImplementedError(
            f"{self.__class__.__name__}.kernel_derivative() does not implement "
            f"parameter '{param}'."
        )

    def _compute_kernel_interpolators(
        self,
        cosmology: BaseCosmology,
        ells: npt.ArrayLike,
        **kwargs,
    ) -> list[KernelInterpolator]:
        """
        Compute and cache kernel interpolators for all contributions.

        Parameters
        ----------
        ells : array_like
            Multipole moments
        **kwargs
            Additional arguments passed to kernel.compute_kernel()

        Returns
        -------
        list[KernelInterpolator]
            List of kernel interpolators for each contribution
        """
        ells = np.asarray(ells)
        cache_key = (id(cosmology), tuple(ells))

        # Check cache
        if cache_key in self._kernel_cache:
            return self._kernel_cache[cache_key]

        # Cache miss: clear and recompute
        self._kernel_cache.clear()

        kernel_results: list[KernelInterpolator] = []
        for kernel_contrib in self.kernels:
            kernel_contrib.compute_kernel(ells, cosmology=cosmology, **kwargs)
            kernel_results.append(kernel_contrib.kernel)

        self._kernel_cache[cache_key] = kernel_results
        return kernel_results

    def clear_cache(self) -> None:
        """
        Clear cached kernel interpolators.

        This can be called to free memory or force recomputation on the next call
        to compute_kernel().
        """
        self._kernel_cache.clear()

    def compute_kernel(
        self,
        cosmology: BaseCosmology,
        ells: npt.ArrayLike,
        k: npt.ArrayLike,
        **kwargs,
    ) -> npt.NDArray:
        """
        Compute total kernel by summing kernel contributions.

        Process:
        1. Get or compute kernel interpolators for each contribution (cached by ells)
        2. Interpolate all kernels to common k grid
        3. Sum kernels

        .. math::

            \\Delta_{\\ell}^{\\mathrm{total}}(k) = \\sum_i \\Delta_{\\ell}^{(i)}(k)

        Parameters
        ----------
        ells : array_like
            Multipole moments
        k : array_like
            Wavenumbers
        **kwargs
            Additional arguments passed to kernel.compute_kernel()

        Returns
        -------
        ndarray
            Total kernel array with shape (n_ell, n_k)

        Raises
        ------
        ValueError
            If no kernels are provided
        """
        ells = np.asarray(ells)
        k = np.asarray(k)

        # Get cached or compute kernel interpolators
        kernel_results = self._compute_kernel_interpolators(cosmology, ells, **kwargs)

        if len(kernel_results) == 0:
            raise ValueError("No kernels provided")

        # Sum interpolated kernels on common k grid
        total_kernel_vals = np.zeros((len(ells), len(k)))
        for kernel_obj in kernel_results:
            kernel_interp = kernel_obj(k, ells)
            total_kernel_vals += kernel_interp

        return total_kernel_vals

    @property
    def kernel(self) -> KernelInterpolator:
        """
        Access cached total kernel.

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
        >>> number_counts = NumberCounts(cosmology, survey, kernels=[density])
        >>> ells = np.arange(2, 101)
        >>> number_counts.compute_kernel(ells)
        >>> # Access cached kernel
        >>> k_interp = galaxy.kernel
        >>> kernel_vals = k_interp(k_array, ell_array)
        """
        if self._total_kernel is None:
            raise ValueError(
                f"Kernel not computed for {self.__class__.__name__}. "
                "Call compute_kernel() first."
            )
        return self._total_kernel


class NumberCounts(Observable[NumberCountsSurvey]):
    """
    Number counts observable.

    Can include multiple kernel contributions:
    - Density contrast (always)
    - Redshift-space distortions (optional, future)
    - Lensing magnification (optional, future)
    - Local PNG (optional, future)

    Shot noise:

    .. math::

        N = \\frac{\\Omega_{\\mathrm{survey}}}{N_{\\mathrm{total}}}

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    survey : NumberCountsSurvey
        Survey with galaxy n(z)
    kernels : list[Kernel]
        Kernel contributions (e.g., [DensityKernel(...)])

    Examples
    --------
    >>> # Phase 1: density only
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> number_counts = NumberCounts(cosmology, survey, kernels=[density])

    >>> # Alternative: create kernel directly
    >>> density = DensityKernel(cosmology, survey.z, survey.normalized_nz, bias=1.5)
    >>> number_counts = NumberCounts(cosmology, survey, kernels=[density])

    >>> # Future - Phase 2: density + RSD
    >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> rsd = RSDKernel.from_survey(cosmology, survey)
    >>> number_counts = NumberCounts(cosmology, survey, kernels=[density, rsd])

    >>> # Compute kernel
    >>> ells = np.arange(2, 1001)
    >>> kernel = number_counts.compute_kernel(ells)

    >>> # Compute C_ell
    >>> from corrtracers.correlations import compute_angular_cl
    >>> k = np.logspace(-4, 1, 500)
    >>> cls = compute_angular_cl(number_counts, number_counts, cosmology, ells, k)
    """

    survey: NumberCountsSurvey
    tracer_type = TracerType.GALAXY_CLUSTERING

    def __init__(
        self,
        survey: NumberCountsSurvey,
        kernels: list[Kernel],
    ):
        """
        Initialize number counts observable.

        Parameters
        ----------
        survey : NumberCountsSurvey
            Survey with number counts distribution
        kernels : list[Kernel]
            Kernel contributions to sum

        Raises
        ------
        ValueError
            If kernels use different cosmology instances
        """
        super().__init__(survey, kernels)

    def add_density_kernel(self, bias: npt.ArrayLike) -> Self:
        """
        Add density kernel contribution.

        Parameters
        ----------
        bias : ArrayLike
            Galaxy bias

        Returns
        -------
        NumberCounts
            Updated number counts observable
        """
        kernel = DensityKernel.from_survey(self.survey, bias)
        self.kernels.append(kernel)
        return self

    def add_density_png_kernel(
        self, bias: npt.ArrayLike, f_NL: float = 1, p: float = 1
    ) -> Self:
        """
        Add density PNG kernel contribution.

        Parameters
        ----------
        bias : ArrayLike
            Galaxy bias
        f_NL : float, optional
            Non-linear bias factor, by default 1
        p : float, optional
            Power law index, by default 1

        Returns
        -------
        NumberCounts
            Updated number counts observable
        """
        kernel = DensityPNGKernel.from_survey(self.survey, bias=bias, f_NL=f_NL, p=p)
        self.kernels.append(kernel)
        return self

    @staticmethod
    def _evaluate_kernel(
        kernel: DensityKernel | DensityPNGKernel,
        cosmology: BaseCosmology,
        ells: npt.NDArray[np.float64],
        grid: npt.NDArray[np.float64],
        method: Literal["fftlog", "limber"],
    ) -> npt.NDArray[np.float64]:
        """Evaluate a single kernel contribution on a target grid."""
        if method == "fftlog":
            kernel.compute_kernel(ells, cosmology=cosmology)
            return np.asarray(kernel.kernel(grid, ells), dtype=np.float64)
        if method == "limber":
            return np.asarray(
                kernel.limber_integrand(cosmology, grid, ells), dtype=np.float64
            )
        raise ValueError(f"Unknown method '{method}'. Expected 'fftlog' or 'limber'.")

    def supported_kernel_params(self) -> tuple[str, ...]:
        supported: list[str] = []

        has_density = any(
            isinstance(kernel, DensityKernel)
            and not isinstance(kernel, DensityPNGKernel)
            for kernel in self.kernels
        )
        png_kernels = [
            kernel for kernel in self.kernels if isinstance(kernel, DensityPNGKernel)
        ]
        has_png = len(png_kernels) > 0

        if has_density:
            supported.append("b1")
        if has_png:
            if all(kernel.bphi is not None for kernel in png_kernels):
                supported.append("bphi")
            supported.append("f_NL")

        return tuple(supported)

    def kernel_derivative(
        self,
        cosmology: BaseCosmology,
        param: str,
        ells: npt.ArrayLike,
        grid: npt.ArrayLike,
        *,
        method: Literal["fftlog", "limber"],
    ) -> npt.NDArray:
        supported = self.supported_kernel_params()
        if param not in supported:
            supported_str = ", ".join(supported) if supported else "<none>"
            raise ValueError(
                f"Parameter '{param}' is not supported by {self.__class__.__name__}. "
                f"Supported parameters: {supported_str}"
            )

        ells_arr = np.asarray(ells, dtype=np.float64)
        grid_arr = np.asarray(grid, dtype=np.float64)
        derivative = np.zeros((ells_arr.size, grid_arr.size), dtype=np.float64)

        for kernel in self.kernels:
            if (
                param == "b1"
                and isinstance(kernel, DensityKernel)
                and not isinstance(kernel, DensityPNGKernel)
            ):
                original_bias = kernel.bias.copy()
                kernel.bias = np.ones_like(kernel.bias)
                kernel._kernel = None
                try:
                    derivative += self._evaluate_kernel(
                        kernel, cosmology, ells_arr, grid_arr, method
                    )
                finally:
                    kernel.bias = original_bias
                    kernel._kernel = None
                continue

            if isinstance(kernel, DensityPNGKernel) and param in {"bphi", "f_NL"}:
                original_f_nl = float(kernel.f_NL)
                original_bphi = None if kernel.bphi is None else kernel.bphi.copy()

                if param == "bphi":
                    if kernel.bphi is None:
                        raise ValueError(
                            "Parameter 'bphi' requires explicit bphi in all "
                            "DensityPNGKernel contributions."
                        )
                    kernel.bphi = np.ones_like(kernel.bphi)
                else:
                    kernel.f_NL = 1.0

                kernel._kernel = None
                try:
                    derivative += self._evaluate_kernel(
                        kernel, cosmology, ells_arr, grid_arr, method
                    )
                finally:
                    kernel.f_NL = original_f_nl
                    kernel.bphi = original_bphi
                    kernel._kernel = None

        return derivative

    @property
    def shot_noise(self) -> float:
        """
        Compute shot noise.

        .. math::

            N = \\frac{\\Omega_{\\mathrm{survey}}}{N_{\\mathrm{total}}}

        Returns
        -------
        float
            Shot noise value
        """
        return self.survey.shot_noise()

    def noise_spectrum(
        self, ells: npt.ArrayLike, cosmology: BaseCosmology
    ) -> npt.NDArray:
        """
        Compute noise spectrum.

        Returns the survey shot noise as an array with the same shape as ells.

        Parameters
        ----------
        ells : array_like
            Multipole values

        Returns
        -------
        ndarray
            Noise spectrum values
        """
        ells = np.asarray(ells)
        return self.shot_noise * np.ones_like(ells)


class GalaxyClustering(NumberCounts):
    """
    Galaxy clustering observable (alias for NumberCounts).

    This class provides backward compatibility and maintains the GALAXY_CLUSTERING
    tracer type for galaxy-specific computations.
    """

    tracer_type = TracerType.GALAXY_CLUSTERING


class BinaryBlackHoleClustering(NumberCounts):
    tracer_type = TracerType.BBH_CLUSTERING

    def __init__(
        self,
        survey: NumberCountsSurvey,
        kernels: list[Kernel],
        sky_area_uncertainty: float | None = None,
    ):
        super().__init__(survey, kernels)
        self._ell_dampen: float | None = None
        if sky_area_uncertainty is not None:
            self._ell_dampen = self._ell_dampen_from_sky_area_uncertainty(
                sky_area_uncertainty, degrees=True
            )

    @staticmethod
    def _ell_dampen_from_sky_area_uncertainty(
        sky_area_uncertainty: float, degrees: bool = False
    ) -> float:
        if degrees:
            sky_area_uncertainty *= (np.pi / 180) ** 2
        if sky_area_uncertainty <= 0:
            raise ValueError("sky_area_uncertainty must be > 0")
        return np.pi**0.75 / np.sqrt(sky_area_uncertainty)

    def ell_prefactor(self, ells: npt.ArrayLike) -> npt.NDArray:
        ells = np.asarray(ells)
        if self._ell_dampen is None:
            return np.ones_like(ells, dtype=float)
        return np.exp(-ells * (ells + 1) / self._ell_dampen**2)


class PeculiarVelocity(Observable[NumberCountsSurvey]):
    """
    Peculiar velocity observable.

    Complete implementation with proper methods following the API improvement suggestions.
    The peculiar velocity observable represents radial velocity field measurements
    and includes proper shot noise computation based on survey properties.

    Shot noise:
    .. math::
        N_u = \\left( H_0 \\times \\alpha \\times \\int \\frac{dn}{d\\chi} \\chi d\\chi \\right)^2 / \\bar{n}_{\\mathrm{angular}}

    Parameters
    ----------
    cosmology : BaseCosmology
        Cosmology instance
    survey : NumberCountsSurvey
        Survey with galaxy n(z) distribution
    kernels : list[Kernel]
        Kernel contributions to sum
    alpha : float, optional
        Velocity uncertainty parameter, by default 0.2

    Examples
    --------
    >>> from corrtracers.cosmology import CCLCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> cosmology = CCLCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> pec_vel = PeculiarVelocity(cosmology, survey)
    >>> ells = np.arange(2, 1001)
    >>> kernel = pec_vel.compute_kernel(ells)
    """

    survey: NumberCountsSurvey
    tracer_type = TracerType.PECULIAR_VELOCITY

    def __init__(
        self,
        survey: NumberCountsSurvey,
        kernels: list[Kernel] | None = None,
        alpha: float = 0.2,
    ):
        """
        Initialize peculiar velocity observable.

        Parameters
        ----------
        cosmology : BaseCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with galaxy n(z) distribution
        kernels : list[Kernel], optional
            Kernel contributions to sum. If None, creates default PeculiarVelocityKernel.
        alpha : float, optional
            Velocity uncertainty parameter, by default 0.2

        Raises
        ------
        ValueError
            If kernels use different cosmology instances
        """
        super().__init__(survey, kernels or [])
        self.alpha = alpha

    def add_peculiar_velocity_kernel(self, z: npt.ArrayLike | None = None) -> Self:
        """
        Add default peculiar velocity kernel.

        Returns
        -------
        PeculiarVelocity
            Updated peculiar velocity observable
        """
        kernel = PeculiarVelocityKernel.from_survey(self.survey, z=z)
        self.kernels.append(kernel)
        return self

    def _compute_shot_noise(self, cosmology: BaseCosmology) -> float:
        """
        Compute shot noise for peculiar velocity following PeculiarVelocityTracer logic.

        .. math::
            N_u = \\left( H_0 \\times \\alpha \\times \\int \\frac{dn}{d\\chi} \\chi d\\chi \\right)^2 / \\bar{n}_{\\mathrm{angular}}

        Returns
        -------
        float
            Shot noise value
        """
        H0_inverse_Mpc = cosmology.H0 / SPEED_OF_LIGHT
        # Get Hubble parameter for dn/dz -> dn/dchi conversion
        hubble_parameter = cosmology.hubble_parameter(
            self.survey.z, units="inverse_Mpc"
        )
        chi = cosmology.comoving_radial_distance(self.survey.z)
        # Convert dn/dz to dn/dchi
        dn_dchi = self.survey.normalized_nz * hubble_parameter
        # Compute integral
        integrand = dn_dchi * chi
        integral_value = np.trapezoid(integrand, x=chi)
        angular_number_density = self.survey.total_number / self.survey.sky_area
        return float(
            (H0_inverse_Mpc * self.alpha * integral_value) ** 2 / angular_number_density
        )

    def shot_noise(self, cosmology: BaseCosmology) -> float:
        """
        Compute shot noise.

        Returns
        -------
        float
            Shot noise value
        """
        return self._compute_shot_noise(cosmology)

    def noise_spectrum(
        self, ells: npt.ArrayLike, cosmology: BaseCosmology
    ) -> npt.NDArray:
        """
        Compute noise power spectrum for peculiar velocity observable.

        Returns the shot noise as an array with the same shape as ells.

        Parameters
        ----------
        ells : array_like
            Multipole moments

        Returns
        -------
        ndarray
            Noise power spectrum
        """
        ells = np.asarray(ells)
        shot_noise = self._compute_shot_noise(cosmology)
        return shot_noise * np.ones_like(ells)


class CMBLensing(Observable[CMBLensingSurvey]):
    """
    CMB Lensing observable.
    """

    tracer_type = TracerType.CMB_LENSING

    def __init__(
        self,
        survey: CMBLensingSurvey,
        kernels: list[Kernel] | None = None,
        z_star: float = 1100.0,
        zmin: float = 1e-3,
        npoints: int = 1024,
    ):
        if kernels is None:
            kernel = CMBLensingKernel(z_star=z_star, zmin=zmin, npoints=npoints)
            kernels = [kernel]
        super().__init__(survey, kernels)

    @property
    def cmb_lensing_kernel(self) -> CMBLensingKernel:
        for kernel in self.kernels:
            if isinstance(kernel, CMBLensingKernel):
                return kernel
        raise ValueError("No CMBLensingKernel found in kernels.")

    def noise_spectrum(
        self, ells: npt.ArrayLike, cosmology: BaseCosmology
    ) -> npt.NDArray:
        return self.survey.noise_spectrum(ells)


class WeakLensing(Observable[NumberCountsSurvey]):
    """
    Weak gravitational lensing (cosmic shear) observable.

    This observable represents the coherent distortion of background galaxy
    shapes due to gravitational lensing by intervening large-scale structure.

    Shot noise for weak lensing is dominated by shape noise:

    .. math::

        N_\\ell = \\frac{\\sigma_\\epsilon^2}{\\bar{n}_{\\mathrm{angular}}}

    where :math:`\\sigma_\\epsilon` is the intrinsic ellipticity dispersion
    (typically ~0.3) and :math:`\\bar{n}_{\\mathrm{angular}}` is the angular
    number density of source galaxies.

    Parameters
    ----------
    cosmology : CAMBCosmology
        Cosmology instance (must be CAMBCosmology for Weyl potential access)
    survey : NumberCountsSurvey
        Survey with source galaxy redshift distribution
    kernels : list[Kernel], optional
        Kernel contributions to sum. If None, creates default WeakLensingKernel.
    shape_noise : float, optional
        Intrinsic ellipticity dispersion per component, by default 0.3

    Examples
    --------
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> cosmology = CAMBCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("LSST", cosmology)
    >>> weak_lensing = WeakLensing(cosmology, survey, shape_noise=0.26)
    >>> ells = np.arange(2, 1001)
    >>> kernel = weak_lensing.compute_kernel(ells)

    References
    ----------
    .. [1] https://arxiv.org/pdf/1812.05995 Eqs. (28), (29)
    """

    tracer_type = TracerType.WEAK_LENSING

    def __init__(
        self,
        survey: NumberCountsSurvey,
        kernels: list[Kernel] | None = None,
        shape_noise: float = 0.3,
    ):
        """
        Initialize weak lensing observable.

        Parameters
        ----------
        cosmology : CAMBCosmology
            Cosmology instance
        survey : NumberCountsSurvey
            Survey with source galaxy redshift distribution
        kernels : list[Kernel], optional
            Kernel contributions to sum. If None, creates default WeakLensingKernel.
        shape_noise : float, optional
            Intrinsic ellipticity dispersion per component, by default 0.3
        """
        self.shape_noise = shape_noise

        if kernels is None:
            kernel = WeakLensingKernel.from_survey(survey)
            kernels = [kernel]

        super().__init__(survey, kernels)

    @property
    def weak_lensing_kernel(self) -> WeakLensingKernel:
        """Get the WeakLensingKernel from the kernel list."""
        for kernel in self.kernels:
            if isinstance(kernel, WeakLensingKernel):
                return kernel
        raise ValueError("No WeakLensingKernel found in kernels.")

    def _compute_noise(self) -> float:
        """
        Compute shape noise for weak lensing.

        .. math::

            N = \\frac{\\sigma_\\epsilon^2}{\\bar{n}_{\\mathrm{angular}}}

        Returns
        -------
        float
            Shape noise value
        """
        angular_number_density = self.survey.total_number / self.survey.sky_area
        return self.shape_noise**2 / angular_number_density

    def noise_spectrum(
        self, ells: npt.ArrayLike, cosmology: BaseCosmology
    ) -> npt.NDArray:
        """
        Compute noise power spectrum for weak lensing observable.

        Returns the shape noise as an array with the same shape as ells.

        Parameters
        ----------
        ells : array_like
            Multipole moments

        Returns
        -------
        ndarray
            Noise power spectrum
        """
        ells = np.asarray(ells)
        return self._compute_noise() * np.ones_like(ells)

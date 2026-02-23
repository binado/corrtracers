"""Angular power spectra computation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Sequence, cast

import numpy as np
import numpy.typing as npt

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.tracers import TracerType
from corrtracers.core import (
    add_noise_to_cl_matrix,
    angular_cl_matrix as core_angular_cl_matrix,
    integrate_source_term_pairs,
    assemble_cl_matrix_from_kernel_pairs,
)

if TYPE_CHECKING:
    from corrtracers.observables import Observable
    from corrtracers.kernel import Kernel

TWO_OVER_PI: Final[float] = 2 / np.pi
FOUR_PI: Final[float] = 4 * np.pi


@dataclass
class AngularPowerSpectrum:
    """Container for a single angular power spectrum C_ell result.

    This dataclass encapsulates a computed C_ell along with all relevant metadata,
    providing a clean alternative to nested dictionaries for organizing results.

    Attributes
    ----------
    cl : npt.NDArray
        Angular power spectrum values C_ell, shape (n_ell,)
    ells: npt.NDArray
        Multipole moments corresponding to C_ell, shape (n_ell,)
    tracer_type_i : TracerType
        Type of first tracer (e.g., TracerType.PECULIAR_VELOCITY, TracerType.CMB_LENSING)
    tracer_type_j : TracerType
        Type of second tracer
    method : {"fftlog", "limber"}
        Integration method used to compute C_ell
    survey : str, optional
        Survey name (e.g., "DESI", "LSST") for survey-dependent tracers,
        or None for survey-independent tracers (CMB, BBH)

    Properties
    ----------
    label : str
        Canonical tracer pair label with alphabetically sorted tracer types.
        Examples: "gg" (galaxy x galaxy), "ku" (CMB x peculiar velocity),
        "bb" (BBH x BBH)
    is_survey_dependent : bool
        True if either tracer is survey-dependent ('u' or 'g')
    is_auto_correlation : bool
        True if both tracers are the same type

    Methods
    -------
    filename(ells)
        Generate output filename following the naming convention

    Examples
    --------
    >>> from corrtracers.observables import GalaxyClustering, PeculiarVelocity
    >>> from corrtracers.kernel import DensityKernel, PeculiarVelocityKernel
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>>
    >>> # Create observables
    >>> cosmology = CAMBCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density_kernel = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> obs_g = GalaxyClustering(cosmology, survey, kernels=[density_kernel])
    >>> vel_kernel = PeculiarVelocityKernel.from_survey(cosmology, survey, alpha=0.2)
    >>> obs_u = PeculiarVelocity(cosmology, survey, kernels=[vel_kernel])
    >>>
    >>> # Compute C_ell
    >>> cl_ug = compute_angular_cl(obs_u, obs_g, cosmology, ells, k_arr)
    >>>
    >>> # Store in dataclass using tracer types
    >>> spectrum = AngularPowerSpectrum(
    ...     cl=cl_ug,
    ...     ells=ells,
    ...     tracer_type_i=tracer_u.tracer_type,
    ...     tracer_type_j=tracer_g.tracer_type,
    ...     method="fftlog",
    ...     survey="DESI"
    ... )
    >>>
    >>> # Access metadata
    >>> print(spectrum.label)  # "gu" (alphabetically sorted)
    >>> print(spectrum.filename(ells))  # "cls_gu_fftlog_survey=DESI.npy"
    >>> print(spectrum.is_auto_correlation)  # False
    """

    cl: npt.NDArray
    ells: npt.NDArray
    tracer_type_i: TracerType
    tracer_type_j: TracerType
    method: Literal["fftlog", "limber"]
    survey: str | None = None
    covariance: npt.NDArray | dict[str, npt.NDArray] | None = field(
        default=None, repr=False
    )

    @property
    def label(self) -> str:
        """Canonical tracer pair label (alphabetically sorted).

        Returns
        -------
        str
            Two-character string with tracer types in alphabetical order.
            Examples: "bb", "gg", "ku", "ug"

        Notes
        -----
        Alphabetical sorting ensures a canonical representation regardless of
        the order in which tracers were passed to the constructor. This prevents
        duplicate entries like both "ug" and "gu" for the same physical quantity.
        """
        label_i = self.tracer_type_i.value
        label_j = self.tracer_type_j.value
        return "".join(sorted([label_i, label_j]))

    @property
    def is_survey_dependent(self) -> bool:
        """Check if spectrum involves survey-specific tracers.

        Returns
        -------
        bool
            True if either tracer is peculiar velocity ('u') or galaxy clustering ('g'),
            which depend on survey-specific redshift distributions.
        """
        label_i = self.tracer_type_i.value
        label_j = self.tracer_type_j.value
        return "u" in (label_i, label_j) or "g" in (label_i, label_j)

    @property
    def is_auto_correlation(self) -> bool:
        """Check if this is an auto-correlation spectrum.

        Returns
        -------
        bool
            True if both tracers have the same type (e.g., uxu, gxg, kxk)
        """
        return self.tracer_type_i == self.tracer_type_j

    def to_file(self, base_path: Path | None = None) -> None:
        """Save the angular power spectrum to a .npz file.

        Parameters
        ----------
        base_path : Path, optional
            Base directory to save the file. If None, saves in the current directory.

        Returns
        -------
        None
        """
        import os

        filename = self.filename
        if base_path is not None:
            os.makedirs(base_path, exist_ok=True)
            filepath = base_path / filename
        else:
            filepath = Path(filename)

        save_dict: dict[str, npt.NDArray] = {"cl": self.cl, "ells": self.ells}

        if self.covariance is not None:
            if isinstance(self.covariance, dict):
                for key, cov in self.covariance.items():
                    save_dict[f"covariance_{key}"] = cov
            else:
                save_dict["covariance"] = self.covariance

        np.savez(filepath.with_suffix(".npz"), **save_dict)

    @classmethod
    def from_file(cls, filepath: Path) -> "AngularPowerSpectrum":
        """Load an AngularPowerSpectrum from a .npz file.

        Parameters
        ----------
        filepath : Path
            Path to the .npz file containing the saved spectrum.

        Returns
        -------
        AngularPowerSpectrum
            Loaded AngularPowerSpectrum instance.
        """
        data = np.load(filepath)
        parts = filepath.stem.split("_")
        # parts = ['cls', 'label', 'method', 'survey'] or ['cls', 'label', 'method']
        if len(parts) == 4:
            _, label, method, survey = parts
        else:
            _, label, method = parts
            survey = None
        cl = data["cl"]
        ells = data["ells"]
        label_i, label_j = sorted([label[0], label[1]])
        tracer_type_i = TracerType(label_i)
        tracer_type_j = TracerType(label_j)
        if method not in {"fftlog", "limber"}:
            raise ValueError(f"Unknown method '{method}' in filename.")

        # Type cast to satisfy the Literal type
        method_literal: Literal["fftlog", "limber"] = method  # type: ignore

        # Load covariance if present
        covariance: npt.NDArray | dict[str, npt.NDArray] | None = None
        if "covariance" in data:
            covariance = data["covariance"]
        else:
            cov_dict: dict[str, npt.NDArray] = {}
            for key in data.files:
                if key.startswith("covariance_"):
                    cov_key = key.replace("covariance_", "")
                    cov_dict[cov_key] = data[key]
            if cov_dict:
                covariance = cov_dict

        return cls(
            cl, ells, tracer_type_i, tracer_type_j, method_literal, survey, covariance
        )

    @property
    def filename(self) -> str:
        """Generate output filename following naming convention.

        Returns
        -------
        str
            Filename for saving C_ell as .npy file

        Examples
        --------
        Survey-dependent:
            cls_ug_fftlog_survey=DESI.npy
            cls_gg_limber_survey=LSST.npy

        Survey-independent:
            cls_bb_fftlog.npy
            cls_kk_limber.npy
        """
        if self.survey:
            return f"cls_{self.label}_{self.method}_{self.survey}.npz"
        else:
            return f"cls_{self.label}_{self.method}.npz"


# DEPRECATED
def compute_angular_cl(
    obs_i: Observable,
    obs_j: Observable,
    ells: npt.NDArray,
    k: npt.NDArray,
    **kwargs,
) -> npt.NDArray:
    r"""
    Compute angular power spectrum C_ell between two observables.

    The angular power spectrum is computed using FFTLog integration:

    .. math::

        C_\ell^{ij} = 4\pi \int d \log k \, \Delta_\ell^i(k)\, \Delta_\ell^j(k)\, \mathcal{P}(k)

    where the kernels are the total observable kernels (sum of all kernel
    contributions) and :math:`\mathcal{P}(k)` is the dimensionless primordial power spectrum.

    Parameters
    ----------
    obs_i : Observable
        First observable instance.
    obs_j : Observable
        Second observable instance.
    ells : npt.NDArray
        Array of multipole moments to compute.
    k : npt.NDArray
        Common k grid for integration in 1/Mpc.
    nonlinear : bool, default=False
        If True, use nonlinear matter power spectrum. If False, use linear.
    **kwargs
        Additional arguments passed to observable.compute_kernel().

    Returns
    -------
    npt.NDArray
        Angular power spectrum C_ell values, shape (len(ells),).

    Raises
    ------
    ValueError
        If observables use different cosmology instances.

    Examples
    --------
    >>> from corrtracers.observables import GalaxyClustering
    >>> from corrtracers.kernel import DensityKernel
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> from corrtracers.cosmology import CCLCosmology
    >>> # Setup observables
    >>> cosmology = CCLCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> galaxy = GalaxyClustering(cosmology, survey, kernels=[density])
    >>> # Compute C_ell
    >>> ells = np.arange(2, 1001)
    >>> k_grid = np.logspace(-4, 1, 500)
    >>> cls_gg = compute_angular_cl(galaxy, galaxy, ells, k_grid)
    """
    cosmology = obs_i.cosmology

    # Compute kernels for both observables (returns shape (n_ell, n_k))
    kernel_i = obs_i.compute_kernel(ells, k, **kwargs)
    kernel_j = obs_j.compute_kernel(ells, k, **kwargs)

    # Compute dimensionless primordial power spectrum
    pk = cosmology.primordial_power_spectrum(k)  # / (k**3) / (2 * np.pi**2))

    integrand = kernel_i * kernel_j * pk[None, :]
    logk = np.log(k)

    # Integrate over logk for each ell
    c_ells = FOUR_PI * np.trapezoid(integrand, x=logk, axis=-1)

    prefactor = obs_i.ell_prefactor(ells) * obs_j.ell_prefactor(ells)
    return c_ells * prefactor


# DEPRECATED
def compute_angular_cl_limber(
    tracer_i: Observable,
    tracer_j: Observable,
    cosmology: BaseCosmology,
    ells: npt.NDArray,
    z_arr: npt.NDArray,
    nonlinear: bool = False,
) -> npt.NDArray:
    r"""
    Compute angular power spectrum C_ell using the Limber approximation.

    The Limber approximation gives:
    .. math::

        C^{ij}_\ell = \int d\chi  W^i(\chi) W^j(\chi)  P_m(z(\chi), k=(\ell+0.5)/\chi) / \chi^2

    This is valid for high multipoles where the Bessel function is strongly peaked.
    The approximation simplifies the full 3D integration to a 1D radial integral.

    Parameters
    ----------
    tracer_i : Observable
        First observable instance with defined window function.
    tracer_j : Observable
        Second observable instance with defined window function.
    cosmology : BaseCosmology
        Cosmology instance for computing matter power spectrum.
    ells : npt.NDArray
        Array of multipole moments to compute.
    z_arr : npt.NDArray
        Array of redshifts.
        Should span the range where both window functions are non-zero.
    nonlinear : bool, default=False
        If True, use nonlinear matter power spectrum. If False, use linear.

    Returns
    -------
    npt.NDArray
        Angular power spectrum C_ell values, shape (len(ells),).

    Notes
    -----
    The Limber approximation is typically accurate for ell > 10-100, depending
    on the specific tracers and redshift distributions. For low multipoles,
    use `compute_angular_cl` which performs fftlog integration.

    The window functions W^i(chi) and W^j(chi) are obtained directly from the
    tracer instances via their `window_function()` method.

    Examples
    --------
    >>> from corrtracers.observables import GalaxyClustering, CMBLensing
    >>> from corrtracers.kernel import DensityKernel, CMBLensingKernel
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey, CMBLensingSurvey
    >>> # Setup observables
    >>> cosmology = CAMBCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> obs_g = GalaxyClustering(cosmology, survey, kernels=[DensityKernel.from_survey(cosmology, survey, bias=1.5)])
    >>> cmb_survey = CMBLensingSurvey(z_source=1100)
    >>> obs_k = CMBLensing(cosmology, cmb_survey, kernels=[CMBLensingKernel(cosmology, z_source=1100)])
    >>> # Compute C_ell with Limber
    >>> ells = np.arange(10, 2001)
    >>> z_arr = np.linspace(1e-3, 1100, 1024)  # Mpc
    >>> cls_gk = compute_angular_cl_limber(
    ...     obs_g, obs_k, cosmology, ells, z_arr, nonlinear=False
    ... )
    """
    # Get window functions at chi_arr points
    chi_arr = cosmology.comoving_radial_distance(z_arr)
    w_i = tracer_i.limber_integrand(z_arr, ells)
    w_j = tracer_j.limber_integrand(z_arr, ells)

    # Handle any NaN values from extrapolation
    valid_mask = np.isfinite(z_arr)
    if not np.all(valid_mask):
        # Restrict to valid range
        chi_arr = chi_arr[valid_mask]
        z_arr = z_arr[valid_mask]
        w_i = w_i[:, valid_mask]
        w_j = w_j[:, valid_mask]

    k_limber = (ells + 0.5).reshape(-1, 1) / chi_arr  # (n_ell, n_chi)
    pk = cosmology.primordial_power_spectrum(k_limber) / (k_limber**3 / (2 * np.pi**2))
    integrand = w_i * w_j * pk / chi_arr**2
    res = np.trapezoid(integrand, x=chi_arr, axis=-1)
    prefactor = tracer_i.ell_prefactor(ells) * tracer_j.ell_prefactor(ells)
    return res * prefactor


def kernel_source_terms(
    kernels: Sequence[Kernel],
    cosmology: BaseCosmology,
    ells: npt.NDArray,
    k: npt.NDArray,
    method: Literal["fftlog", "limber"] = "limber",
) -> npt.NDArray:
    """
    Compute the source terms for each kernel on a common (ells, k) grid.

    Parameters
    ----------
    kernels : Sequence[Kernel]
        List of kernel instances for which to compute source terms
    cosmology : BaseCosmology
        Cosmology instance for computing transfer functions and distances
    ells : npt.NDArray
        Array of multipole moments to compute.
    k : npt.NDArray
        k grid to define source terms (used both for FFTLog and Limber methods)
    method : {"fftlog", "limber"}, optional
        Integration method to use. "fftlog" performs full integration, while "limber"
        uses the Limber approximation.
    Returns
    -------
    npt.NDArray
        Array of shape (n_ells, n_kernels, n_k) containing the source terms for each
        kernel on the (ells, k) grid. Kernel amplitudes are not applied here.

    Raises
    ------
    NotImplementedError
        fftlog method for per-kernel sources not implemented yet.
    """
    n_kernels = len(kernels)
    n_ells = ells.shape[0]
    n_k = k.shape[0]
    sources = np.empty((n_kernels, n_ells, n_k), dtype=np.float64)
    transfer_cache: dict[TransferFunction, npt.NDArray] = {}

    if method == "limber":
        chi = (ells[:, None] + 0.5) / k  # (n_ell, n_k)
        z = cosmology.comoving_radial_distance_to_redshift(chi)

        # pre-compute limber integrands for all observables and store in sources array
        for ik, kernel in enumerate(kernels):
            # Cache misses will happen at most once per unique transfer function type
            if kernel.transfer_function_type not in transfer_cache:
                transfer_cache[kernel.transfer_function_type] = (
                    cosmology.transfer_function(k, z, kernel.transfer_function_type)
                )
            sources[ik] = (
                kernel.ell_prefactor(ells)[:, None]
                * kernel.window_function(cosmology, chi)
                * transfer_cache[kernel.transfer_function_type]
            )

        # Reshape sources to (n_ells, n_kernels, n_k)
        sources = np.swapaxes(sources, 0, 1)  # (n_ells, n_kernels, n_k)
    else:
        raise NotImplementedError(
            "FFTLog method for per-kernel sources not implemented yet."
        )

    return sources


def kernel_amplitudes(kernels: Sequence[Kernel]) -> npt.NDArray:
    """
    Extract the amplitude factors for each kernel.

    Parameters
    ----------
    kernels : Sequence[Kernel]
        List of kernel instances for which to extract amplitudes

    Returns
    -------
    npt.NDArray
        Array of shape (n_kernels,) containing the amplitude factor for each kernel.
        This includes any bias factors or other multiplicative constants defined by
        the kernel, but does not include the k- and ell-dependent parts of the kernel.

    Examples
    --------
    >>> from corrtracers.kernel import DensityKernel, CMBLensingKernel
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> cosmology = CAMBCosmology(...)
    >>> density_kernel = DensityKernel.from_survey(cosmology, survey, bias=1.5)
    >>> lensing_kernel = CMBLensingKernel.from_survey(cosmology, survey, z_source=1100)
    >>> kernels = [density_kernel, lensing_kernel]
    >>> amplitudes = kernel_amplitudes(kernels)
    """
    return np.array([kernel.amplitude() for kernel in kernels], dtype=np.float64)


class AngularClIntegrator:
    def __init__(
        self,
        observables: Sequence[Observable],
        ells: npt.NDArray,
        k: npt.NDArray,
        cosmology: BaseCosmology,
        method: Literal["fftlog", "limber"] = "limber",
    ):
        self.observables = observables
        self.cosmology = cosmology
        self.method = method
        self.ells = ells
        self.k = k

    def clean(self) -> None:
        """Clear cached properties to free memory."""
        for attr in [
            "kernel_source_terms",
            "kernel_amplitudes",
            "kernel_source_term_pairs",
        ]:
            if attr in self.__dict__:
                del self.__dict__[attr]

    @property
    def kernels(self) -> Sequence[Kernel]:
        return [kernel for obs in self.observables for kernel in obs.kernels]

    def kernel_to_observable_mapping(self) -> list[int]:
        """Create a mapping from kernel index to observable index."""
        kernel_to_obs = []
        for iobs, obs in enumerate(self.observables):
            for _ in obs.kernels:
                kernel_to_obs.append(iobs)
        return kernel_to_obs

    @cached_property
    def kernel_source_terms(self) -> npt.NDArray:
        return kernel_source_terms(
            self.kernels,
            self.cosmology,
            self.ells,
            self.k,
            method=cast(Literal["fftlog", "limber"], self.method),
        )

    @cached_property
    def kernel_amplitudes(self) -> npt.NDArray:
        return kernel_amplitudes(self.kernels)

    @cached_property
    def kernel_source_term_pairs(self) -> npt.NDArray:
        n_kernels = len(self.kernels)
        n_ells = self.ells.shape[0]
        out = np.empty((n_ells, n_kernels, n_kernels), dtype=np.float64)
        pk = self.cosmology.primordial_power_spectrum(self.k)
        dlogk = np.log(self.k[1] / self.k[0])
        use_limber_approximation = self.method == "limber"
        integrate_source_term_pairs(
            self.kernel_source_terms,
            pk,
            self.k,
            self.ells,
            dlogk,
            out,
            use_limber_approximation=use_limber_approximation,
        )
        return out

    def observable_ell_prefactors(self) -> npt.NDArray:
        return np.stack(
            [obs.ell_prefactor(self.ells) for obs in self.observables], axis=-1
        )

    def observable_noise_spectra(self) -> npt.NDArray:
        return np.stack(
            [obs.noise_spectrum(self.ells, self.cosmology) for obs in self.observables],
            axis=-1,
        )

    def angular_cl_matrix(self) -> npt.NDArray:
        source_term_pairs = self.kernel_source_term_pairs
        kernel_to_observable_mapping = self.kernel_to_observable_mapping()
        kernel_to_observable_mapping = np.asarray(
            kernel_to_observable_mapping, dtype=int
        )
        amplitudes = self.kernel_amplitudes
        ell_prefactors = self.observable_ell_prefactors()
        n_ells = self.ells.shape[0]
        n_obs = len(self.observables)
        out = np.empty((n_ells, n_obs, n_obs), dtype=np.float64)
        assemble_cl_matrix_from_kernel_pairs(
            source_term_pairs,
            kernel_to_observable_mapping,
            ell_prefactors,
            amplitudes,
            out,
        )

        # Add noise
        noise = self.observable_noise_spectra()
        add_noise_to_cl_matrix(out, noise)
        return out


def angular_cl_matrix(
    observables: Sequence[Observable],
    cosmology: BaseCosmology,
    ells: npt.NDArray,
    k: npt.NDArray,
    method: Literal["fftlog", "limber"] = "fftlog",
) -> npt.NDArray:
    r"""
    Compute the full matrix of angular power spectra C_ell^{ij} for a list of observables.

    Parameters
    ----------
    observables : Sequence[Observable]
        List of observable instances to compute cross-correlations for.
    ells : npt.NDArray
        Array of multipole moments to compute.
    k : npt.NDArray
        Common k grid for integration in 1/Mpc (only used for "fftlog" method).
    method : {"fftlog", "limber"}, default="fftlog"
        Integration method to use. "fftlog" performs full integration, while "limber"
        uses the Limber approximation.

    Returns
    -------
    npt.NDArray
        3D array of shape (n_ells, n_observables, n_observables) containing C_ell^{ij}.

    Notes
    -----
    The resulting array is symmetric along the last two axes (C_ell^{ij} = C_ell^{ji}).
    The diagonal elements correspond to auto-correlations (C_ell^{ii}).

    Examples
    --------
    >>> from corrtracers.observables import GalaxyClustering, CMBLensing
    >>> from corrtracers.kernel import DensityKernel, CMBLensingKernel
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey, CMBLensingSurvey
    >>> # Setup observables
    >>> cosmology = CAMBCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> obs_g = GalaxyClustering(cosmology, survey, kernels=[DensityKernel.from_survey(cosmology, survey, bias=1.5)])
    >>> cmb_survey = CMBLensingSurvey(z_source=1100)
    >>> obs_k = CMBLensing(cosmology, cmb_survey, kernels=[CMBLensingKernel(cosmology, z_source=1100)])
    >>> # Compute full matrix of C_ell
    >>> observables = [obs_g, obs_k]
    >>> ells = np.arange(2, 2001)
    >>> k_grid = np.logspace(-4, 1, 500)
    >>> cl_matrix_fftlog = angular_cl_matrix(observables, ells, k_grid, method="fftlog")
    """
    n_obs = len(observables)
    n_ells = ells.shape[0]
    n_k = k.shape[0]
    dlogk = np.log(k[1] / k[0])
    cl_matrix = np.empty((n_ells, n_obs, n_obs), dtype=np.float64)
    sources = np.zeros((n_obs, n_ells, n_k), dtype=np.float64)
    pk = cosmology.primordial_power_spectrum(k)
    transfer_cache: dict[TransferFunction, npt.NDArray] = {}
    if method == "limber":
        chi = (ells[:, None] + 0.5) / k  # (n_ell, n_k)
        z = cosmology.comoving_radial_distance_to_redshift(chi)

        # pre-compute limber integrands for all observables and store in sources array
        for iobs, observable in enumerate(observables):
            for kernel in observable.kernels:
                # Cache misses will happen at most once per unique transfer function type
                if kernel.transfer_function_type not in transfer_cache:
                    transfer_cache[kernel.transfer_function_type] = (
                        kernel.transfer_function(cosmology, k, z)
                    )
                sources[iobs] += (
                    kernel.ell_prefactor(ells)[:, None]
                    * kernel.window_function(cosmology, chi)
                    * transfer_cache[kernel.transfer_function_type]
                    * kernel.amplitude()
                )

        # Reshape sources to (n_ells, n_obs, n_k)
        sources = np.swapaxes(sources, 0, 1)  # (n_ells, n_obs, n_k)

        ell_prefactor = np.stack(
            [observable.ell_prefactor(ells) for observable in observables], axis=-1
        )
        core_angular_cl_matrix(
            sources,
            pk,
            k,
            ells,
            ell_prefactor,
            dlogk,
            cl_matrix,
            use_limber_approximation=True,
        )

    elif method == "fftlog":
        raise NotImplementedError("FFTLog method for full matrix not implemented yet.")

    # Add noise
    noise = np.stack(
        [obs.noise_spectrum(ells, cosmology) for obs in observables], axis=-1
    )  # (n_ell, n_obs)

    add_noise_to_cl_matrix(cl_matrix, noise)
    return cl_matrix

"""Angular power spectra computation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, Sequence

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from corrtracers.cosmology import BaseCosmology
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
    SourceTermIntegrator,
)
from corrtracers.tracers import TracerType

if TYPE_CHECKING:
    from corrtracers.kernel import Kernel
    from corrtracers.observables import Observable

TWO_OVER_PI: Final[float] = 2 / np.pi
FOUR_PI: Final[float] = 4 * np.pi
TWO_PI_SQUARED: Final[float] = 2 * np.pi**2


@njit(cache=True, fastmath=True)
def angular_cl_limber(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    ell: int,
    dlogk: float,
) -> float:
    n = k.shape[0]
    ai = source_1[0] * source_2[0] * pk[0] / k[0] ** 2
    out = 0.0
    for i in range(n - 1):
        aip1 = source_1[i + 1] * source_2[i + 1] * pk[i + 1] / k[i + 1] ** 2
        out += 0.5 * dlogk * (ai + aip1)
        ai = aip1

    out *= TWO_PI_SQUARED / (ell + 0.5)
    return out


@njit(cache=True, fastmath=True)
def angular_cl_fftlog(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    dlogk: float,
) -> float:
    n = k.shape[0]
    ai = source_1[0] * source_2[0] * pk[0]
    out = 0.0
    for i in range(n - 1):
        aip1 = source_1[i + 1] * source_2[i + 1] * pk[i + 1]
        out += 0.5 * dlogk * (ai + aip1)
        ai = aip1

    out *= FOUR_PI
    return out


@njit(cache=True, fastmath=True)
def angular_cl(
    source_1: npt.NDArray,
    source_2: npt.NDArray,
    pk: npt.NDArray,
    k: npt.NDArray,
    ell: int,
    dlogk: float,
    use_limber_approximation: bool = True,
) -> float:
    if use_limber_approximation:
        return angular_cl_limber(source_1, source_2, pk, k, ell, dlogk)
    return angular_cl_fftlog(source_1, source_2, pk, k, dlogk)


@njit(cache=True, parallel=True, fastmath=True)
def integrate_source_term_pairs(
    sources: npt.NDArray[np.floating],
    pk: npt.NDArray[np.floating],
    k: npt.NDArray[np.floating],
    ells: npt.NDArray[np.integer],
    dlogk: float,
    out: npt.NDArray[np.floating],
    use_limber_approximation: bool = True,
) -> None:
    """Integrate all kernel source-term pairs into base spectra."""
    n_sources = sources.shape[1]
    n_ell = ells.shape[0]
    for iell in prange(n_ell):  # type: ignore[misc]
        ell = ells[iell]
        for i in range(n_sources):
            for j in range(i, n_sources):
                result = angular_cl(
                    sources[iell, i],
                    sources[iell, j],
                    pk,
                    k,
                    ell,
                    dlogk,
                    use_limber_approximation=use_limber_approximation,
                )
                out[iell, i, j] = result
                out[iell, j, i] = result


@njit(cache=True, parallel=True, fastmath=False)
def assemble_cl_matrix_from_kernel_pairs(
    source_term_pairs: npt.NDArray[np.floating],
    kernel_to_obs: npt.NDArray[np.integer],
    obs_prefactor: npt.NDArray[np.floating],
    kernel_amplitude: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    """Assemble observable C_ell matrix from kernel-pair base spectra."""
    n_kernel = kernel_to_obs.shape[0]
    n_ell = out.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        out[ell_idx] = 0.0

        for ka in range(n_kernel):
            oi = int(kernel_to_obs[ka])
            for kb in range(ka, n_kernel):
                oj = int(kernel_to_obs[kb])
                pref = obs_prefactor[ell_idx, oi] * obs_prefactor[ell_idx, oj]
                # Upper-triangle kernel iteration needs a factor of 2 for
                # off-diagonal kernel pairs that contribute to the same
                # observable auto-spectrum.
                symmetry = 2.0 if (oi == oj and ka != kb) else 1.0
                val = (
                    source_term_pairs[ell_idx, ka, kb]
                    * kernel_amplitude[ka]
                    * kernel_amplitude[kb]
                    * pref
                    * symmetry
                )
                out[ell_idx, oi, oj] += val
                if oi != oj:
                    out[ell_idx, oj, oi] += val


@njit(cache=True, parallel=True, fastmath=True)
def add_noise_to_cl_matrix(
    cl_matrix: npt.NDArray[np.floating], noise: npt.NDArray[np.floating]
) -> None:
    """Add noise to the diagonal of the C_ell matrix in-place."""
    n_ell = cl_matrix.shape[0]
    n_obs = cl_matrix.shape[1]
    for iell in prange(n_ell):
        for iobs in range(n_obs):
            cl_matrix[iell, iobs, iobs] += noise[iell, iobs]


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
        ells: npt.ArrayLike,
        k: npt.ArrayLike,
        cosmology: BaseCosmology,
        integrator: Literal["fftlog", "limber"] | SourceTermIntegrator = "limber",
    ):
        if isinstance(integrator, str):
            if integrator == "limber":
                self._integrator: SourceTermIntegrator = LimberSourceTermIntegrator()
            else:
                self._integrator = FFTLogSourceTermIntegrator()
            self.method: str = integrator
        else:
            self._integrator = integrator
            self.method = (
                "limber"
                if isinstance(integrator, LimberSourceTermIntegrator)
                else "fftlog"
            )

        self.observables = observables
        self.cosmology = cosmology
        self.ells = np.asarray(ells)
        self.k = np.asarray(k)

    def clear(self) -> None:
        """Clear cached properties to free memory."""
        for attr in [
            "kernels",
            "kernel_to_observable_mapping",
            "kernel_source_terms",
            "kernel_amplitudes",
            "kernel_source_term_pairs",
        ]:
            if attr in self.__dict__:
                del self.__dict__[attr]

    def set_cosmology(
        self, cosmology: BaseCosmology, *, clear_cache: bool = True
    ) -> None:
        self.cosmology = cosmology
        if clear_cache:
            self.clear()

    @cached_property
    def kernels(self) -> tuple[Kernel, ...]:
        return tuple(kernel for obs in self.observables for kernel in obs.kernels)

    @cached_property
    def kernel_to_observable_mapping(self) -> npt.NDArray[np.int32]:
        """Create a mapping from kernel index to observable index."""
        kernel_to_obs = []
        for iobs, obs in enumerate(self.observables):
            for _ in obs.kernels:
                kernel_to_obs.append(iobs)
        return np.asarray(kernel_to_obs, dtype=np.int32)

    @cached_property
    def kernel_source_terms(self) -> npt.NDArray:
        return self._integrator(self.kernels, self.cosmology, self.ells, self.k)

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

    def angular_cl_matrix(self, include_noise: bool = True) -> npt.NDArray:
        source_term_pairs = self.kernel_source_term_pairs
        amplitudes = self.kernel_amplitudes
        ell_prefactors = self.observable_ell_prefactors()
        n_ells = self.ells.shape[0]
        n_obs = len(self.observables)
        out = np.empty((n_ells, n_obs, n_obs), dtype=np.float64)
        assemble_cl_matrix_from_kernel_pairs(
            source_term_pairs,
            self.kernel_to_observable_mapping,
            ell_prefactors,
            amplitudes,
            out,
        )

        if include_noise:
            noise = self.observable_noise_spectra()
            add_noise_to_cl_matrix(out, noise)
        return out


def angular_cl_matrix(
    observables: Sequence[Observable],
    cosmology: BaseCosmology,
    ells: npt.ArrayLike,
    k: npt.ArrayLike,
    integrator: Literal["fftlog", "limber"] | SourceTermIntegrator = "fftlog",
) -> npt.NDArray:
    r"""
    Compute the full matrix of angular power spectra C_ell^{ij} for a list of observables.

    Parameters
    ----------
    observables : Sequence[Observable]
        List of observable instances to compute cross-correlations for.
    cosmology : BaseCosmology
        Cosmology instance used to evaluate power spectra and comoving distances.
    ells : npt.ArrayLike
        Array of multipole moments to compute.
    k : npt.ArrayLike
        Common k grid for integration in 1/Mpc (only used for the "fftlog" integrator).
    integrator : {"fftlog", "limber"} or SourceTermIntegrator, default="fftlog"
        Integration method to use. "fftlog" performs full integration via spherical
        Bessel transforms, while "limber" uses the Limber approximation. A custom
        :class:`SourceTermIntegrator` instance may also be provided.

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
    >>> from corrtracers.params import CosmologyParams
    >>> from corrtracers.surveys import NumberCountsSurvey, CMBLensingSurvey
    >>> from corrtracers.bias import Parameter
    >>> # Setup cosmology
    >>> cosmology = CAMBCosmology.from_params(CosmologyParams.defaults())
    >>> # Setup galaxy clustering observable
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> bias = Parameter(name="b1", value=1.5, parameter_type="bias", latex_label=r"$b_1$")
    >>> obs_g = GalaxyClustering(survey, kernels=[DensityKernel.from_survey(survey, bias=bias)])
    >>> # Setup CMB lensing observable
    >>> cmb_survey = CMBLensingSurvey()
    >>> obs_k = CMBLensing(cmb_survey, kernels=[CMBLensingKernel(z_star=1100)])
    >>> # Compute full matrix of C_ell
    >>> observables = [obs_g, obs_k]
    >>> ells = np.arange(2, 2001)
    >>> k_grid = np.logspace(-4, 1, 500)
    >>> cl_matrix_fftlog = angular_cl_matrix(observables, cosmology, ells, k_grid, integrator="fftlog")
    """
    cl_integrator = AngularClIntegrator(
        observables=observables,
        cosmology=cosmology,
        ells=ells,
        k=k,
        integrator=integrator,
    )
    return cl_integrator.angular_cl_matrix(include_noise=True)

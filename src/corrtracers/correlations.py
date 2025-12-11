"""Angular power spectra computation utilities."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Dict, Literal, Optional, Union

import numpy as np
import numpy.typing as npt

from corrtracers.cosmology import BaseCosmology
from corrtracers.tracers import TracerType

if TYPE_CHECKING:
    from corrtracers.observables import Observable

TWO_OVER_PI = 2 / np.pi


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
    survey: Optional[str] = None
    covariance: Optional[Union[npt.NDArray, Dict[str, npt.NDArray]]] = field(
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

    def to_file(self, base_path: Optional[Path] = None) -> None:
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

        save_dict: Dict[str, npt.NDArray] = {"cl": self.cl, "ells": self.ells}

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
        covariance: Optional[Union[npt.NDArray, Dict[str, npt.NDArray]]] = None
        if "covariance" in data:
            covariance = data["covariance"]
        else:
            cov_dict: Dict[str, npt.NDArray] = {}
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


def compute_angular_cl(
    tracer_i: "Observable",
    tracer_j: "Observable",
    cosmology: BaseCosmology,
    ells: np.ndarray,
    k: np.ndarray,
    nonlinear: bool = False,
) -> np.ndarray:
    r"""
    Compute angular power spectrum C_ell between two tracers.

    The angular power spectrum is computed using fftlog integration:

    .. math::

        C_\ell^{ij} = \frac{2}{\pi} \int dk  k^2  \Delta_\ell^i(k)  \Delta_\ell^j(k)  P(k, z)

    where the kernels are the tracer kernels and P(k, z) is the matter power spectrum.

    Parameters
    ----------
    tracer_i : Tracer
        First tracer instance with computed kernel (call compute_kernel() first).
    tracer_j : Tracer
        Second tracer instance with computed kernel (call compute_kernel() first).
    cosmology : BaseCosmology
        Cosmology instance for computing matter power spectrum.
    ells : np.ndarray
        Array of multipole moments to compute.
    k : np.ndarray
        Common k grid for integration in 1/Mpc.
    z : float, default=0.0
        Redshift at which to evaluate the power spectrum.
    nonlinear : bool, default=False
        If True, use nonlinear matter power spectrum. If False, use linear.

    Returns
    -------
    np.ndarray
        Angular power spectrum C_ell values, shape (len(ells),).

    Raises
    ------
    ValueError
        If either tracer's kernel has not been computed.

    Examples
    --------
    >>> from corrtracers.observables import GalaxyClustering, PeculiarVelocity
    >>> from corrtracers.kernel import DensityKernel, PeculiarVelocityKernel
    >>> from corrtracers.cosmology import CAMBCosmology
    >>> from corrtracers.surveys import NumberCountsSurvey
    >>> # Setup observables
    >>> cosmology = CAMBCosmology(...)
    >>> survey = NumberCountsSurvey.from_file("DESI")
    >>> obs_g = GalaxyClustering(cosmology, survey, kernels=[DensityKernel.from_survey(cosmology, survey, bias=1.5)])
    >>> obs_u = PeculiarVelocity(cosmology, survey, kernels=[PeculiarVelocityKernel.from_survey(cosmology, survey, alpha=0.2)])
    >>> # Compute C_ell
    >>> ells = np.arange(2, 1001)
    >>> k_grid = np.logspace(-4, 1, 500)
    >>> cls_gu = compute_angular_cl(obs_g, obs_u, cosmology, ells, k_grid)
    """
    # Get kernels from tracers (will raise ValueError if not computed)
    kernel_i = tracer_i.kernel
    kernel_j = tracer_j.kernel

    # Compute matter power spectrum at redshift z = 0
    pk = cosmology.matter_power_spectrum(k, z=0, nonlinear=nonlinear)

    # Evaluate kernels on the grid (both return shape (n_ell, n_k))
    kernel_i_grid = kernel_i(k, ells)
    kernel_j_grid = kernel_j(k, ells)

    # Compute integrand: k² Δ_i(k,ell) Δ_j(k,ell) P(k, z)
    # k**2 and pk[None, :] broadcast to (n_ell, n_k)
    integrand = k**2 * kernel_i_grid * kernel_j_grid * pk[None, :]

    # Integrate over k (axis 1) for each ell
    c_ells = TWO_OVER_PI * np.trapezoid(integrand, x=k, axis=-1)

    return c_ells


def compute_angular_cl_from_observables(
    obs_i: "Observable",
    obs_j: "Observable",
    ells: np.ndarray,
    k: np.ndarray,
    **kwargs,
) -> np.ndarray:
    r"""
    Compute angular power spectrum C_ell between two observables.

    The angular power spectrum is computed using FFTLog integration:

    .. math::

        C_\ell^{ij} = \frac{2}{\pi} \int dk\, k^2\, \Delta_\ell^i(k)\, \Delta_\ell^j(k)\, P(k, z)

    where the kernels are the total observable kernels (sum of all kernel
    contributions) and P(k, z) is the matter power spectrum.

    Parameters
    ----------
    obs_i : Observable
        First observable instance.
    obs_j : Observable
        Second observable instance.
    ells : np.ndarray
        Array of multipole moments to compute.
    k : np.ndarray
        Common k grid for integration in 1/Mpc.
    nonlinear : bool, default=False
        If True, use nonlinear matter power spectrum. If False, use linear.
    **kwargs
        Additional arguments passed to observable.compute_kernel().

    Returns
    -------
    np.ndarray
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
    >>> cls_gg = compute_angular_cl_from_observables(galaxy, galaxy, ells, k_grid)
    """
    cosmology = obs_i.cosmology

    # Compute kernels for both observables (returns shape (n_ell, n_k))
    kernel_i_grid = obs_i.compute_kernel(ells, k, **kwargs)
    kernel_j_grid = obs_j.compute_kernel(ells, k, **kwargs)

    # Compute matter power spectrum at redshift z = 0
    pk = cosmology.primordial_power_spectrum(k) / (k**3 / (2 * np.pi**2))

    # k**2 and pk[None, :] broadcast to (n_ell, n_k)
    integrand = k**2 * kernel_i_grid * kernel_j_grid * pk[None, :]

    # Integrate over k (axis 1) for each ell
    c_ells = TWO_OVER_PI * np.trapezoid(integrand, x=k, axis=-1)

    return c_ells


def compute_angular_cl_limber(
    tracer_i: "Observable",
    tracer_j: "Observable",
    cosmology: BaseCosmology,
    ells: np.ndarray,
    z_arr: np.ndarray,
    nonlinear: bool = False,
) -> np.ndarray:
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
    ells : np.ndarray
        Array of multipole moments to compute.
    z_arr : np.ndarray
        Array of redshifts.
        Should span the range where both window functions are non-zero.
    nonlinear : bool, default=False
        If True, use nonlinear matter power spectrum. If False, use linear.

    Returns
    -------
    np.ndarray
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
    return res

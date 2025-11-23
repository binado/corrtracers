"""Angular power spectra computation utilities."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import numpy as np
import numpy.typing as npt
import scipy.interpolate

from corrtracers.cosmology import BaseCosmology
from corrtracers.tracers import Tracer, TracerType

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
    >>> from corrtracers.tracers import GalaxyClusteringTracer, PeculiarVelocityTracer, TracerType
    >>> from corrtracers.cosmology import CAMBCosmology
    >>>
    >>> # Create tracers
    >>> cosmology = CAMBCosmology(...)
    >>> tracer_g = GalaxyClusteringTracer(cosmology, z, nz, ...)
    >>> tracer_u = PeculiarVelocityTracer(cosmology, z, nz, ...)
    >>>
    >>> # Compute C_ell
    >>> cl_ug = compute_angular_cl(tracer_u, tracer_g, cosmology, ells, k_arr)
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
        """Save the angular power spectrum to a .npy file.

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

        np.savez(filepath.with_suffix(".npz"), cl=self.cl, ells=self.ells)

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

        return cls(cl, ells, tracer_type_i, tracer_type_j, method_literal, survey)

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


def compute_cls_limber(
    source_functions: Dict[str, np.ndarray],
    ells: np.ndarray,
    chi_arr: np.ndarray,
    pk_interp: Any,
    results: Any,
) -> Dict[str, np.ndarray]:
    r"""
    Compute angular power spectra using the Limber approximation.

    The Limber approximation gives:
    .. math::

        C^{ij}_\ell = \int d\chi  W^i(\chi) W^j(\chi)  P_m(z(\chi), k=(\ell+0.5)/\chi)

    Parameters
    ----------
    source_functions : dict[str, np.ndarray]
        Dictionary mapping tracer labels to their source functions W(chi).
        Each source function should be sampled at chi_arr.
    ells : np.ndarray
        Array of multipole moments.
    chi_arr : np.ndarray
        Array of comoving distances in Mpc.
    pk_interp : callable
        Matter power spectrum interpolator. Should accept (z, k) and return P_m(z, k).
    results : camb.CAMBdata
        CAMB results object to convert comoving distance to redshift.

    Returns
    -------
    dict
        Dictionary mapping tracer pairs (e.g., "uu", "ug") to arrays of C_ell values.
    """
    cls_dict: Dict[str, List[float]] = {}

    # Get redshift array from chi array using CAMB results
    z_arr = np.array(
        [results.redshift_at_comoving_radial_distance(chi) for chi in chi_arr]
    )

    # Get list of tracer labels
    tracer_labels = list(source_functions.keys())

    # Loop over ells
    for i_ell, ell in enumerate(ells):
        computed_cls: Set[str] = set()

        # Compute k(chi) = (ell + 0.5) / chi for this ell
        k_limber = (ell + 0.5) / chi_arr

        # Get P_m(z, k) at each chi point
        pk_arr = np.array([pk_interp.P(z, k_limber[i]) for i, z in enumerate(z_arr)])

        # Loop over tracer pairs
        for i, tracer_label_i in enumerate(tracer_labels):
            w_i = source_functions[tracer_label_i]

            for j, tracer_label_j in enumerate(tracer_labels):
                if j < i:
                    # Avoid repeated combinations
                    continue

                w_j = source_functions[tracer_label_j]

                # Check if already computed
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue

                # Compute C_ell using Limber approximation
                integrand = w_i * w_j * pk_arr / chi_arr**2
                cls_ij = np.trapezoid(integrand, x=chi_arr)

                cls_dict.setdefault(cl_key, []).append(cls_ij)
                computed_cls.add(cl_key)

    return {k: np.asarray(v) for k, v in cls_dict.items()}


def compute_cls(
    tracers: List[Tuple[str, np.ndarray, np.ndarray]],
    ells: np.ndarray,
    k: np.ndarray,
    pk_lin: np.ndarray,
) -> Dict[str, np.ndarray]:
    """
    Compute angular power spectra using the fftlog integration.

    Parameters
    ----------
    tracers : list[tuple[str, np.ndarray, np.ndarray]]
        List of tracers. Each tracer is a tuple of (label, k, kernel).
    ells : np.ndarray
        Array of multipole moments.
    k : np.ndarray
        Array of wavenumbers k.
    pk_lin : np.ndarray
        Linear matter power spectrum P(k) at z=0.

    Returns
    -------
    dict
        Dictionary mapping tracer pairs (e.g., "uu", "ug") to arrays of C_ell values.
    """
    cls_dict: Dict[str, List[float]] = {}
    # We have to do some 1D interpolation, so we loop over ells. This is still quite fast
    for i_ell, _ in enumerate(ells):
        computed_cls: Set[str] = set()
        for i, tracer_i in enumerate(tracers):
            tracer_label_i, k_i, kernel_i = tracer_i
            # In FFTLog, each k array is different for a given ell, so we must interpolate separately
            interp_i = scipy.interpolate.CubicSpline(
                k_i[i_ell, ...], kernel_i[i_ell, ...], extrapolate=False
            )
            kernel_i_ell = interp_i(k)
            kernel_i_ell = np.nan_to_num(kernel_i_ell)
            for j, tracer_j in enumerate(tracers):
                if j < i:
                    # Avoid repeated combinations
                    continue

                tracer_label_j, k_j, kernel_j = tracer_j
                cl_key = f"{tracer_label_i}{tracer_label_j}"
                if cl_key in computed_cls or cl_key[::-1] in computed_cls:
                    continue
                interp_j = scipy.interpolate.CubicSpline(
                    k_j[i_ell, ...], kernel_j[i_ell, ...], extrapolate=False
                )
                kernel_j_ell = interp_j(k)
                kernel_j_ell = np.nan_to_num(kernel_j_ell)

                cls_ij = TWO_OVER_PI * np.trapezoid(
                    kernel_i_ell * kernel_j_ell * pk_lin * k**2, x=k, axis=-1
                )

                cls_dict.setdefault(f"{tracer_label_i}{tracer_label_j}", []).append(
                    cls_ij
                )
                computed_cls.add(cl_key)

    return {k: np.asarray(v) for k, v in cls_dict.items()}


def compute_angular_cl(
    tracer_i: Tracer,
    tracer_j: Tracer,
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

    where \Delta_\ell^i(k) and \Delta_\ell^j(k) are the tracer kernels and P(k, z) is
    the matter power spectrum.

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
    >>> from corrtracers.tracers import GalaxyClusteringTracer, PeculiarVelocityTracer
    >>> from corrtracers.cosmology import CCLCosmology
    >>> # Setup tracers
    >>> cosmology = CCLCosmology(...)
    >>> tracer_g = GalaxyClusteringTracer(cosmology, z, nz, ...)
    >>> tracer_u = PeculiarVelocityTracer(cosmology, z, nz, ...)
    >>> # Compute kernels
    >>> ells = np.arange(2, 1001)
    >>> tracer_g.compute_kernel(ells)
    >>> tracer_u.compute_kernel(ells)
    >>> # Compute C_ell
    >>> k_grid = np.logspace(-4, 1, 500)
    >>> cls_gu = compute_angular_cl(tracer_g, tracer_u, cosmology, ells, k_grid)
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


def _z_from_chi_interpolator(
    tracer: "Tracer",
) -> scipy.interpolate.CubicSpline:
    """
    Create interpolator to convert comoving distance to redshift.

    Uses the tracer's stored (z, chi) arrays to build an inverse interpolator.

    Parameters
    ----------
    tracer : Tracer
        Tracer instance with computed z and chi arrays.

    Returns
    -------
    scipy.interpolate.CubicSpline
        Interpolator that maps chi -> z.
    """
    return scipy.interpolate.CubicSpline(tracer.chi, tracer.z, extrapolate=False)


def compute_angular_cl_limber(
    tracer_i: Tracer,
    tracer_j: Tracer,
    cosmology: BaseCosmology,
    ells: np.ndarray,
    chi_arr: np.ndarray,
    nonlinear: bool = False,
) -> np.ndarray:
    r"""
    Compute angular power spectrum C_ell using the Limber approximation.

    The Limber approximation gives:
    .. math::

        C^{ij}_\ell = \int d\chi  W^i(\chi) W^j(\chi)  P_m(z(\chi), k=(\ell+0.5)/\chi) / \chi^2

    This is valid for high multipoles where the Bessel function j_ell(kchi)
    is strongly peaked. The approximation simplifies the full 3D integration
    to a 1D radial integral.

    Parameters
    ----------
    tracer_i : Tracer
        First tracer instance with defined window function.
    tracer_j : Tracer
        Second tracer instance with defined window function.
    cosmology : BaseCosmology
        Cosmology instance for computing matter power spectrum.
    ells : np.ndarray
        Array of multipole moments to compute.
    chi_arr : np.ndarray
        Comoving distance grid for integration in Mpc.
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
    >>> from corrtracers.tracers import GalaxyClusteringTracer, CMBLensingTracer
    >>> from corrtracers.cosmology import CCLCosmology
    >>> # Setup tracers
    >>> cosmology_ccl = CCLCosmology(ccl_cosmo)
    >>> tracer_g = GalaxyClusteringTracer(cosmology_ccl, z=z_arr, nz=nz_arr, ...)
    >>> tracer_k = CMBLensingTracer(cosmology_ccl, z_source=1100)
    >>> # Compute C_ell with Limber
    >>> ells = np.arange(10, 2001)
    >>> chi_arr = np.linspace(100, 5000, 500)  # Mpc
    >>> cls_gk = compute_angular_cl_limber(
    ...     tracer_g, tracer_k, cosmology_ccl, ells, chi_arr, nonlinear=False
    ... )
    """
    # Get window functions at chi_arr points
    w_i = tracer_i.window_function(chi_arr)
    w_j = tracer_j.window_function(chi_arr)

    # Convert chi to z using interpolation from tracer_i's stored arrays
    # (Both tracers should have same cosmology, so either works)
    chi_to_z = _z_from_chi_interpolator(tracer_i)
    z_arr = chi_to_z(chi_arr)

    # Handle any NaN values from extrapolation
    valid_mask = np.isfinite(z_arr)
    if not np.all(valid_mask):
        # Restrict to valid range
        chi_arr = chi_arr[valid_mask]
        z_arr = z_arr[valid_mask]
        w_i = w_i[valid_mask]
        w_j = w_j[valid_mask]

    # Initialize result array
    # c_ells = np.zeros_like(ells)
    # Make sure k is strictly increasing, otherwise interpolator complains
    k_limber = (ells + 0.5)[:, None] / chi_arr[None, :]  # (n_ell, n_chi)
    pk_arr = cosmology.matter_power_spectrum(k_limber, z=z_arr, nonlinear=nonlinear)
    # Reshape back to (n_chi, n_chi, n_ell, and reverse back k ordering)
    # pk_arr = pk_arr.reshape(z_arr.shape + k_limber.shape)[:, ::-1, :]
    # Note that we computed P(k) for each (chi, k) pair,
    # But we only need the diagonal term for the Limber approximation
    # pk_arr = np.diagonal(pk_arr, axis1=0, axis2=1)
    integrand = w_i * w_j * pk_arr / chi_arr**2
    return np.trapezoid(integrand, x=chi_arr, axis=-1)

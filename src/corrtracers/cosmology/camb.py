import numbers
import warnings
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence

import camb
import camb.model
import numpy as np
import numpy.typing as npt
import scipy.interpolate
from camb.sources import SplinedSourceWindow

from corrtracers.config import Config
from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.cosmology.base import BaseCosmology, TransferFunction
from corrtracers.utils import create_array, get_either, get_required

if TYPE_CHECKING:
    from corrtracers.params import CosmologyParams

N_POINTS_DEFAULT_CAMB = 256


def get_camb_cosmology_params(**kwargs):
    """
    Convert config cosmology parameters to CAMB format.

    .. deprecated::
        Use :meth:`CosmologyParams.to_camb_params()` instead for type-safe
        parameter handling.

    Parameters
    ----------
    **kwargs : dict
        Cosmology parameters. Required: h, n_s, A_s, Neff, and either
        Omega_c/Omega_c_h2 and Omega_b/Omega_b_h2.

    Returns
    -------
    dict
        Dictionary with CAMB-formatted parameters.
    """
    warnings.warn(
        "get_camb_cosmology_params is deprecated. "
        "Use CosmologyParams.to_camb_params() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    h = get_required(kwargs, "h")
    key, value = get_either(kwargs, "Omega_c", "Omega_c_h2")
    Omega_c_h2 = value if key == "Omega_c_h2" else value * h**2
    key, value = get_either(kwargs, "Omega_b", "Omega_b_h2")
    Omega_b_h2 = value if key == "Omega_b_h2" else value * h**2
    n_s = get_required(kwargs, "n_s")
    Neff = get_required(kwargs, "Neff")
    A_s = get_required(kwargs, "A_s")
    Omega_k = kwargs.get("Omega_k", 0)
    m_nu = kwargs.get("m_nu", 0)
    attrs = {
        "H0": 100 * h,
        "ombh2": Omega_b_h2,
        "omch2": Omega_c_h2,
        "omk": Omega_k,
        "ns": n_s,
        "As": A_s,
        "nnu": Neff,
        "mnu": m_nu,
    }
    return attrs


def _get_camb_cosmology_params_internal(**kwargs):
    """Internal version without deprecation warning for backward compatibility."""
    h = get_required(kwargs, "h")
    key, value = get_either(kwargs, "Omega_c", "Omega_c_h2")
    Omega_c_h2 = value if key == "Omega_c_h2" else value * h**2
    key, value = get_either(kwargs, "Omega_b", "Omega_b_h2")
    Omega_b_h2 = value if key == "Omega_b_h2" else value * h**2
    n_s = get_required(kwargs, "n_s")
    Neff = get_required(kwargs, "Neff")
    A_s = get_required(kwargs, "A_s")
    Omega_k = kwargs.get("Omega_k", 0)
    m_nu = kwargs.get("m_nu", 0)
    attrs = {
        "H0": 100 * h,
        "ombh2": Omega_b_h2,
        "omch2": Omega_c_h2,
        "omk": Omega_k,
        "ns": n_s,
        "As": A_s,
        "nnu": Neff,
        "mnu": m_nu,
    }
    return attrs


def get_camb_parameters(
    zmin: float,
    zmax: float,
    kmax: float,
    lmax: int,
    nsparse: int = N_POINTS_DEFAULT_CAMB,
    neutrino_hierarchy: str = "degenerate",
    matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
    redshift_spacing: Literal["linear", "geometric"] = "geometric",
    windows: Optional[Sequence[SplinedSourceWindow]] = None,
    accuracy_boost: int = 4,
    **kwargs,
) -> camb.CAMBparams:
    pars = camb.CAMBparams(
        WantCls=True,
        Want_CMB_lensing=True,
        DoLensing=True,
        want_zstar=True,
        max_l=lmax,
    )
    cosmology_params = _get_camb_cosmology_params_internal(**kwargs)
    pars.InitPower.set_params(
        As=cosmology_params.pop("As"), ns=cosmology_params.pop("ns")
    )
    nonlinear = matter_power_spectrum == "nonlinear"
    z_sparse_arr = create_array(zmin, zmax, nsparse, spacing=redshift_spacing)
    pars.set_matter_power(
        redshifts=z_sparse_arr, kmax=kmax, nonlinear=nonlinear, silent=True
    )
    pars.set_cosmology(neutrino_hierarchy=neutrino_hierarchy, **cosmology_params)
    pars.NonLinear = camb.model.NonLinear_both
    if windows is not None:
        pars.SourceWindows = list(windows)

    pars.SourceTerms.counts_density = True
    pars.SourceTerms.counts_redshift = True
    pars.SourceTerms.counts_lensing = False
    pars.SourceTerms.counts_velocity = True
    pars.SourceTerms.counts_radial = False
    pars.SourceTerms.counts_timedelay = True
    pars.SourceTerms.counts_ISW = True
    pars.SourceTerms.counts_potential = True
    pars.SourceTerms.counts_evolve = False
    pars.SourceTerms.line_phot_dipole = False
    pars.SourceTerms.line_phot_quadrupole = False
    pars.SourceTerms.line_basic = True
    pars.SourceTerms.line_distortions = True
    pars.SourceTerms.line_extra = False
    pars.SourceTerms.line_reionization = False
    pars.SourceTerms.use_21cm_mK = True

    pars.set_accuracy(AccuracyBoost=accuracy_boost)
    return pars


class CAMBQuantities:
    def __init__(self, params: camb.CAMBparams, z: np.ndarray) -> None:
        self.params: camb.CAMBparams = params
        self.redshift_array = z
        self.results = self.get_results()

    @classmethod
    def from_arguments(
        cls,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        nsparse: int = N_POINTS_DEFAULT_CAMB,
        *,
        params: Optional[camb.CAMBparams] = None,
        neutrino_hierarchy: str = "degenerate",
        matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
        redshift_spacing: Literal["linear", "geometric"] = "geometric",
        windows: Optional[Sequence[SplinedSourceWindow]] = None,
        accuracy_boost: int = 4,
        **kwargs,
    ) -> "CAMBQuantities":
        if params is None:
            params = get_camb_parameters(
                zmin,
                zmax,
                kmax,
                lmax,
                nsparse=nsparse,
                neutrino_hierarchy=neutrino_hierarchy,
                matter_power_spectrum=matter_power_spectrum,
                windows=windows,
                accuracy_boost=accuracy_boost,
                **kwargs,
            )
        z = create_array(zmin, zmax, npoints, spacing=redshift_spacing)
        return cls(params, z)

    @classmethod
    def from_config(cls, config: Config, **kwargs) -> "CAMBQuantities":
        cosmology_config = config["cosmology"]
        cosmology_kwargs = {
            k: v for k, v in cosmology_config.items() if isinstance(v, numbers.Number)
        }
        defaults = {
            "zmin": config["angular_power_spectra.zmin"],
            "zmax": config["angular_power_spectra.zmax"],
            "kmax": config["kernels.kmax"],
            "lmax": config["angular_power_spectra.lmax"],
            "npoints": config["angular_power_spectra.npoints"],
            "nsparse": config["angular_power_spectra.nsparse"],
            "neutrino_hierarchy": config["cosmology.camb.neutrino_hierarchy"],
            "matter_power_spectrum": config["cosmology.camb.matter_power_spectrum"],
            "redshift_spacing": config["angular_power_spectra.z_spacing"],
            "accuracy_boost": config["cosmology.camb.accuracy_boost"],
            **cosmology_kwargs,
        }
        merged = {**defaults, **kwargs}
        return cls.from_arguments(**merged)

    @classmethod
    def from_params(
        cls,
        params: CosmologyParams,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        nsparse: int = N_POINTS_DEFAULT_CAMB,
        *,
        neutrino_hierarchy: str = "degenerate",
        matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
        redshift_spacing: Literal["linear", "geometric"] = "geometric",
        windows: Optional[Sequence[SplinedSourceWindow]] = None,
        accuracy_boost: int = 4,
    ) -> "CAMBQuantities":
        """
        Create CAMBQuantities from a CosmologyParams dataclass.

        Parameters
        ----------
        params : CosmologyParams
            Cosmological parameters dataclass.
        zmin : float
            Minimum redshift.
        zmax : float
            Maximum redshift.
        kmax : float
            Maximum wavenumber in 1/Mpc.
        lmax : int
            Maximum multipole.
        npoints : int
            Number of redshift points.
        nsparse : int, optional
            Number of sparse redshift points for CAMB.
        neutrino_hierarchy : str, optional
            Neutrino mass hierarchy (default: 'degenerate').
        matter_power_spectrum : {'linear', 'nonlinear'}, optional
            Power spectrum type (default: 'nonlinear').
        redshift_spacing : {'linear', 'geometric'}, optional
            Redshift grid spacing (default: 'geometric').
        windows : sequence of SplinedSourceWindow, optional
            Source windows for CAMB.
        accuracy_boost : int, optional
            CAMB accuracy parameter (default: 4).

        Returns
        -------
        CAMBQuantities
            New instance with computed CAMB results.
        """
        camb_cosmo = params.to_camb_params()
        camb_cosmo["Neff"] = camb_cosmo.pop("nnu")
        camb_cosmo["h"] = camb_cosmo.pop("H0") / 100.0
        camb_cosmo["Omega_c_h2"] = camb_cosmo.pop("omch2")
        camb_cosmo["Omega_b_h2"] = camb_cosmo.pop("ombh2")
        camb_cosmo["Omega_k"] = camb_cosmo.pop("omk")
        camb_cosmo["n_s"] = camb_cosmo.pop("ns")
        camb_cosmo["A_s"] = camb_cosmo.pop("As")
        camb_cosmo["m_nu"] = camb_cosmo.pop("mnu")

        camb_params = get_camb_parameters(
            zmin,
            zmax,
            kmax,
            lmax,
            nsparse=nsparse,
            neutrino_hierarchy=neutrino_hierarchy,
            matter_power_spectrum=matter_power_spectrum,
            redshift_spacing=redshift_spacing,
            windows=windows,
            accuracy_boost=accuracy_boost,
            **camb_cosmo,
        )
        z = create_array(zmin, zmax, npoints, spacing=redshift_spacing)
        return cls(camb_params, z)

    @property
    def pk_linear_interpolator(self):
        return self._interpolators["linear"]

    @property
    def pk_nonlinear_interpolator(self):
        return self._interpolators["nonlinear"]

    @property
    def results(self):
        if self._results is None:
            self._results = self.get_results()
        return self._results

    @property
    def derived_params(self):
        if self._derived_params is None:
            self._derived_params = self._results.get_derived_params()
        return self._derived_params

    @property
    def z_star(self) -> float:
        return self.derived_params["zstar"]

    @results.setter
    def results(self, value: camb.CAMBdata):
        self._results = value
        self._derived_params = self._results.get_derived_params()
        self._set_background()
        self._set_interpolators()

    def _set_interpolators(self):
        self._interpolators = {}
        for key, nonlinear in [("linear", False), ("nonlinear", True)]:
            res = self.results.get_matter_power_interpolator(
                nonlinear=nonlinear,
                extrap_kmax=None,
                hubble_units=False,
                k_hunit=False,
                return_z_k=True,
            )
            if not isinstance(res, tuple):
                raise ValueError("Did not return interpolation grid")
            pk_interp, _, _ = res
            self._interpolators[key] = pk_interp

    def get_background_arrays(
        self, redshift_array: Optional[np.ndarray] = None
    ) -> dict[str, np.ndarray]:
        if redshift_array is None:
            redshift_array = self.redshift_array
        chi_array = self.results.comoving_radial_distance(redshift_array)
        hubble_parameter_array = self.results.hubble_parameter(redshift_array)
        hubble_parameter_inverse_Mpc_array = self.results.h_of_z(redshift_array)
        return {
            "chi": chi_array,
            "hubble_parameter": hubble_parameter_array,
            "hubble_parameter_inverse_Mpc": hubble_parameter_inverse_Mpc_array,
        }

    def _set_background(self):
        background_arrays = self.get_background_arrays()
        self.chi_array = background_arrays["chi"]
        self.hubble_parameter_array = background_arrays["hubble_parameter"]
        self.hubble_parameter_inverse_Mpc_array = background_arrays[
            "hubble_parameter_inverse_Mpc"
        ]

        f_sigma_8 = self.results.get_fsigma8()[::-1]
        sigma_8 = self.results.get_sigmaR(
            8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=False
        )[::-1]
        growth_function = sigma_8 / sigma_8[0]
        z_arr_internal = self.params.Transfer.PK_redshifts[::-1]
        growth_rate = f_sigma_8 / sigma_8
        self.growth_function_interpolator = scipy.interpolate.CubicSpline(
            z_arr_internal, growth_function, extrapolate=False
        )
        self.growth_rate_interpolator = scipy.interpolate.CubicSpline(
            z_arr_internal, growth_rate, extrapolate=False
        )

    def get_results(self, params: Optional[camb.CAMBparams] = None):
        if params is None:
            params = self.params
        return camb.get_results(params)

    def get_source_cls(self) -> dict[str, np.ndarray]:
        return self.results.get_source_cls_dict(self.params, raw_cl=True)

    def get_cmb_lensing_window_function(self) -> dict[str, np.ndarray]:
        z_star = self.derived_params["zstar"]
        chi_star = self.results.comoving_radial_distance(z_star)
        hubble_parameter_array = self.results.hubble_parameter(self.redshift_array)
        chi_min = self.chi_array[0]
        npoints = self.redshift_array.shape[0]
        z_arr_cmb_lensing = np.geomspace(self.redshift_array[0], z_star, npoints)
        chi_arr_cmb_lensing = np.geomspace(chi_min, chi_star, npoints)
        h = self.params.H0 / 100
        omega_m = (self.params.ombh2 + self.params.omch2) / h**2
        const = 1.5 * omega_m * self.params.H0**2 / SPEED_OF_LIGHT
        w_k = (
            const
            * (1 + z_arr_cmb_lensing)
            / hubble_parameter_array
            * chi_arr_cmb_lensing
            * (chi_star - chi_arr_cmb_lensing)
            / chi_star
        )
        return {
            "chi": chi_arr_cmb_lensing,
            "window_function": w_k,
        }


def get_camb_quantities_from_config(config: Config, **kwargs) -> CAMBQuantities:
    cosmology_config = config["cosmology"]
    cosmology_kwargs = {
        k: v for k, v in cosmology_config.items() if isinstance(v, numbers.Number)
    }
    defaults = {
        "zmin": config["angular_power_spectra.zmin"],
        "zmax": config["angular_power_spectra.zmax"],
        "kmax": config["kernels.kmax"],
        "lmax": config["angular_power_spectra.lmax"],
        "npoints": config["angular_power_spectra.npoints"],
        "nsparse": config["angular_power_spectra.nsparse"],
        "neutrino_hierarchy": config["cosmology.camb.neutrino_hierarchy"],
        "matter_power_spectrum": config["cosmology.camb.matter_power_spectrum"],
        "redshift_spacing": config["angular_power_spectra.z_spacing"],
        "accuracy_boost": config["cosmology.camb.accuracy_boost"],
        **cosmology_kwargs,
    }
    merged = {**defaults, **kwargs}
    return CAMBQuantities(**merged)


class CAMBCosmology(BaseCosmology):
    """
    Cosmology backend using CAMB Boltzmann solver.

    This class wraps CAMBQuantities and provides the BaseCosmology interface
    for computing cosmological quantities using CAMB.

    Parameters
    ----------
    quantities : CAMBQuantities
        Pre-computed CAMB quantities wrapper.
    cosmology_params : CosmologyParams, optional
        Cosmological parameters. If not provided, parameters will be
        reconstructed from CAMB results when accessed.
    """

    def __init__(
        self,
        quantities: CAMBQuantities,
        cosmology_params: Optional[CosmologyParams] = None,
    ):
        self.quantities = quantities
        self._cosmology_params = cosmology_params
        self._transfer_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_k_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_z_interpolators: dict[TransferFunction, Any] = {}

    @classmethod
    def from_params(
        cls,
        cosmology_params: CosmologyParams,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        **kwargs,
    ) -> "CAMBCosmology":
        """
        Create CAMBCosmology from a CosmologyParams dataclass.

        Parameters
        ----------
        cosmology_params : CosmologyParams
            Cosmological parameters.
        zmin : float
            Minimum redshift.
        zmax : float
            Maximum redshift.
        kmax : float
            Maximum wavenumber in 1/Mpc.
        lmax : int
            Maximum multipole.
        npoints : int
            Number of redshift points.
        **kwargs
            Additional arguments passed to CAMBQuantities.from_params().

        Returns
        -------
        CAMBCosmology
            New instance with computed CAMB results.
        """
        quantities = CAMBQuantities.from_params(
            cosmology_params,
            zmin=zmin,
            zmax=zmax,
            kmax=kmax,
            lmax=lmax,
            npoints=npoints,
            **kwargs,
        )
        return cls(quantities, cosmology_params=cosmology_params)

    @property
    def params(self) -> CosmologyParams:
        """Return the cosmological parameters as a CosmologyParams dataclass."""
        if self._cosmology_params is not None:
            return self._cosmology_params
        from corrtracers.params import CosmologyParams

        camb_params = self.results.Params
        h = camb_params.H0 / 100
        return CosmologyParams(
            h=h,
            Omega_b=camb_params.ombh2 / h**2,
            Omega_c=camb_params.omch2 / h**2,
            A_s=camb_params.InitPower.As,
            n_s=camb_params.InitPower.ns,
            N_eff=camb_params.N_eff,
            m_nu=camb_params.omnuh2 / h**2 if camb_params.omnuh2 > 0 else 0.0,
            Omega_k=camb_params.omk,
        )

    @property
    def results(self) -> camb.CAMBdata:
        return self.quantities.results

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter (H0 / 100 km/s/Mpc)."""
        return self.results.Params.h

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return self.results.Params.H0

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        params = self.results.Params
        h = params.H0 / 100
        return (params.ombh2 + params.omch2) / h**2

    @property
    def chi_star(self) -> float:
        """Comoving distance to the surface of last scattering in Mpc."""
        return self.results.conformal_time(0) - self.results.tau_maxvis

    @property
    def z_star(self) -> float:
        """Redshift of the surface of last scattering."""
        return self.results.redshift_at_conformal_time(self.results.tau_maxvis)

    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        return self.results.luminosity_distance(z)

    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        if z.ndim == 0:
            z = np.atleast_1d(z)
        res = self.results.comoving_radial_distance(z)
        return res.squeeze(0) if res.size == 1 else res

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        z = np.asarray(z)
        if units == "inverse_Mpc":
            return self.results.h_of_z(z)
        else:
            return self.results.hubble_parameter(z)

    def normalized_growth_factor(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute linear growth factor D(z) normalized to D(z=0)=1."""
        z = np.asarray(z)
        return self.quantities.growth_function_interpolator(z)

    def growth_rate(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute growth rate f(z) = d ln D / d ln a."""
        z = np.asarray(z)
        return self.quantities.growth_rate_interpolator(z)

    def matter_power_spectrum(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike = 0.0,
        nonlinear: bool = False,
    ) -> npt.NDArray:
        """Compute matter power spectrum P(k, z)."""
        z = np.asarray(z)
        k = np.asarray(k)
        if nonlinear:
            return self.quantities.pk_nonlinear_interpolator.P(z, k, grid=False)
        else:
            return self.quantities.pk_linear_interpolator.P(z, k, grid=False)

    def _ensure_separable_transfer(self, transfer_function: TransferFunction):
        """Ensure separable transfer functions are computed and cached."""
        if transfer_function not in self._transfer_k_interpolators:
            matter_transfer_data = self.results.get_matter_transfer_data()

            k_camb = matter_transfer_data.q
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            t_kz = matter_transfer_data.transfer_data[
                transfer_function.camb_model - 1, :, ::-1
            ]
            if transfer_function is not TransferFunction.WEYL_POTENTIAL:
                t_kz *= k_camb[:, np.newaxis] ** 2

            from corrtracers.utils import decompose_separable_projection

            tk_camb, tz_camb = decompose_separable_projection(t_kz)

            logk_camb = np.log(k_camb)
            self._transfer_k_interpolators[transfer_function] = (
                scipy.interpolate.CubicSpline(logk_camb, tk_camb, extrapolate=True)
            )
            self._transfer_z_interpolators[transfer_function] = (
                scipy.interpolate.CubicSpline(z_camb, tz_camb, extrapolate=True)
            )

    def get_transfer_k(
        self, k: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get k-dependent part of transfer function T(k)."""
        self._ensure_separable_transfer(transfer_function)
        logk = np.log(k)
        return self._transfer_k_interpolators[transfer_function](logk)

    def get_transfer_z(
        self, z: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get z-dependent part of transfer function T(z)."""
        self._ensure_separable_transfer(transfer_function)
        z = np.asarray(z)
        return self._transfer_z_interpolators[transfer_function](z)

    def transfer_function(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike,
        transfer_function: TransferFunction,
    ) -> npt.NDArray:
        """
        Compute the matter transfer function T(k, z) at wavenumber k and redshift z.

        Parameters
        ----------
        k : array_like
            Wavenumber in h/Mpc.
        z : array_like
            Redshift.
        transfer_function : TransferFunction
            Type of transfer function to compute (DENSITY_CONTRAST or WEYL_POTENTIAL).

        Returns
        -------
        T : np.ndarray
            Transfer function values at the given wavenumbers and redshifts.
        """
        k = np.asarray(k)
        z = np.asarray(z)

        if transfer_function not in self._transfer_interpolators:
            matter_transfer_data = self.results.get_matter_transfer_data()

            k_camb = matter_transfer_data.q
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            t_kz = matter_transfer_data.transfer_data[
                transfer_function.camb_model - 1, :, ::-1
            ]
            if transfer_function is not TransferFunction.WEYL_POTENTIAL:
                t_kz *= k_camb[:, np.newaxis] ** 2

            logk_camb = np.log(k_camb)
            interpolator = scipy.interpolate.RectBivariateSpline(
                logk_camb, z_camb, t_kz, kx=3, ky=3, s=0
            )

            self._transfer_interpolators[transfer_function] = interpolator

        interp = self._transfer_interpolators[transfer_function]
        logk_array = np.log(k)

        if logk_array.shape != z.shape:
            logk_array, z = np.broadcast_arrays(logk_array, z)

        result = interp(logk_array, z, grid=False)
        return result

    def primordial_power_spectrum(self, k: npt.ArrayLike) -> npt.NDArray:
        """ """
        k = np.asarray(k)
        shape = k.shape
        return self.quantities.params.scalar_power(k.ravel()).reshape(shape)

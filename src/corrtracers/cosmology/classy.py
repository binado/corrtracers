import numbers
import warnings
from typing import TYPE_CHECKING, Literal, Optional

import numpy as np
import numpy.typing as npt
import scipy.interpolate
from classy import Class

from corrtracers.config import Config
from corrtracers.constants import SPEED_OF_LIGHT
from corrtracers.cosmology.base import BaseCosmology
from corrtracers.utils import create_array, get_either, get_required

if TYPE_CHECKING:
    from corrtracers.params import CosmologyParams


def get_class_cosmology_params(**kwargs):
    """
    Convert config cosmology parameters to CLASS format.

    .. deprecated::
        Use :meth:`CosmologyParams.to_class_params()` instead for type-safe
        parameter handling.

    Parameters
    ----------
    **kwargs : dict
        Cosmology parameters from config

    Returns
    -------
    dict
        Parameters formatted for CLASS
    """
    warnings.warn(
        "get_class_cosmology_params is deprecated. "
        "Use CosmologyParams.to_class_params() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _get_class_cosmology_params_internal(**kwargs)


def _get_class_cosmology_params_internal(**kwargs):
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
        "h": h,
        "omega_b": Omega_b_h2,
        "omega_cdm": Omega_c_h2,
        "Omega_k": Omega_k,
        "n_s": n_s,
        "A_s": A_s,
        "N_eff": Neff,
        "m_ncdm": m_nu if m_nu > 0 else None,
    }

    return {k: v for k, v in attrs.items() if v is not None}


def get_class_parameters(
    zmax: float,
    kmax: float,
    lmax: int,
    npoints: int = 100,
    matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
    redshift_spacing: Literal["linear", "geometric"] = "geometric",
    accuracy_boost: float = 1.5,
    **kwargs,
) -> dict:
    """
    Build CLASS parameter dictionary.

    Parameters
    ----------
    zmax : float
        Maximum redshift
    kmax : float
        Maximum wavenumber in 1/Mpc
    lmax : int
        Maximum multipole
    npoints : int, optional
        Number of redshift points for output
    matter_power_spectrum : {'linear', 'nonlinear'}, optional
        Whether to compute nonlinear corrections
    redshift_spacing : {'linear', 'geometric'}, optional
        Spacing for output redshift array
    accuracy_boost : float, optional
        Accuracy parameter (>1 increases precision)
    **kwargs : dict
        Additional cosmology parameters

    Returns
    -------
    dict
        CLASS parameters dictionary
    """
    cosmology_params = _get_class_cosmology_params_internal(**kwargs)

    z_output = create_array(0, zmax, npoints, spacing=redshift_spacing)
    z_pk_list = ", ".join([f"{z:.6f}" for z in z_output])

    params = {
        **cosmology_params,
        "output": "mPk, tCl, lCl",
        "z_max_pk": zmax,
        "P_k_max_1/Mpc": kmax,
        "z_pk": z_pk_list,
        "l_max_scalars": lmax,
    }

    if matter_power_spectrum == "nonlinear":
        params["non linear"] = "halofit"

    if accuracy_boost > 1.0:
        params["perturb_sampling_stepsize"] = 0.01 / accuracy_boost
        params["l_switch_limber"] = int(100 * accuracy_boost)

    return params


class CLASSQuantities:
    """
    Wrapper class for CLASS computations, mirroring CAMBQuantities interface.

    This class initializes CLASS with cosmological parameters, computes
    background quantities and power spectra, and provides interpolators
    for matter power spectra similar to the CAMB interface.

    Parameters
    ----------
    zmin : float
        Minimum redshift (used for output arrays)
    zmax : float
        Maximum redshift
    kmax : float
        Maximum wavenumber in 1/Mpc
    lmax : int
        Maximum multipole
    npoints : int
        Number of points in output arrays
    params : dict, optional
        Pre-configured CLASS parameters dictionary
    matter_power_spectrum : {'linear', 'nonlinear'}, optional
        Whether to include nonlinear corrections
    redshift_spacing : {'linear', 'geometric'}, optional
        Spacing for redshift array
    accuracy_boost : float, optional
        Accuracy multiplier (>1 increases precision)
    **kwargs : dict
        Additional cosmology parameters

    Attributes
    ----------
    cosmo : Class
        CLASS instance
    redshift_array : np.ndarray
        Output redshift grid
    chi_array : np.ndarray
        Comoving distance array
    hubble_parameter_array : np.ndarray
        Hubble parameter in km/s/Mpc
    hubble_parameter_inverse_Mpc_array : np.ndarray
        H(z)/H0 array
    derived_params : dict
        Derived cosmological parameters from CLASS
    """

    def __init__(
        self,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        *,
        params: Optional[dict] = None,
        matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
        redshift_spacing: Literal["linear", "geometric"] = "geometric",
        accuracy_boost: float = 1.5,
        **kwargs,
    ) -> None:
        if params is None:
            params = get_class_parameters(
                zmax,
                kmax,
                lmax,
                npoints=npoints,
                matter_power_spectrum=matter_power_spectrum,
                redshift_spacing=redshift_spacing,
                accuracy_boost=accuracy_boost,
                **kwargs,
            )

        self.params = params
        self.zmin = zmin
        self.zmax = zmax
        self.redshift_array = create_array(
            zmin, zmax, npoints, spacing=redshift_spacing
        )

        self.cosmo = Class()
        self.cosmo.set(params)
        self.cosmo.compute()

        self._derived_params = None
        self._interpolators = {}
        self._set_background()
        self._set_interpolators()

    @classmethod
    def from_params(
        cls,
        params: CosmologyParams,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        *,
        matter_power_spectrum: Literal["linear", "nonlinear"] = "nonlinear",
        redshift_spacing: Literal["linear", "geometric"] = "geometric",
        accuracy_boost: float = 1.5,
    ) -> "CLASSQuantities":
        """
        Create CLASSQuantities from a CosmologyParams dataclass.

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
        matter_power_spectrum : {'linear', 'nonlinear'}, optional
            Power spectrum type (default: 'nonlinear').
        redshift_spacing : {'linear', 'geometric'}, optional
            Redshift grid spacing (default: 'geometric').
        accuracy_boost : float, optional
            CLASS accuracy parameter (default: 1.5).

        Returns
        -------
        CLASSQuantities
            New instance with computed CLASS results.
        """
        class_cosmo = params.to_class_params()
        class_cosmo["Omega_b_h2"] = class_cosmo.pop("omega_b")
        class_cosmo["Omega_c_h2"] = class_cosmo.pop("omega_cdm")
        class_cosmo["Neff"] = class_cosmo.pop("N_eff")

        return cls(
            zmin=zmin,
            zmax=zmax,
            kmax=kmax,
            lmax=lmax,
            npoints=npoints,
            matter_power_spectrum=matter_power_spectrum,
            redshift_spacing=redshift_spacing,
            accuracy_boost=accuracy_boost,
            **class_cosmo,
        )

    @property
    def pk_linear_interpolator(self):
        """Linear matter power spectrum interpolator."""
        return self._interpolators["linear"]

    @property
    def pk_nonlinear_interpolator(self):
        """Nonlinear matter power spectrum interpolator."""
        return self._interpolators.get("nonlinear", self._interpolators["linear"])

    @property
    def derived_params(self):
        """Derived cosmological parameters from CLASS."""
        if self._derived_params is None:
            self._derived_params = {
                "H0": self.cosmo.h() * 100,
                "h": self.cosmo.h(),
                "Omega_m": self.cosmo.Omega_m(),
                "Omega_Lambda": self.cosmo.Omega_Lambda(),
                "sigma8": self.cosmo.sigma8(),
                "zstar": self.cosmo.z_rec(),
                "tau_reio": self.cosmo.tau_reio(),
                "age": self.cosmo.age(),
            }
        return self._derived_params

    def _set_interpolators(self):
        """Create matter power spectrum interpolators."""
        k_array = np.logspace(-4, np.log10(self.params["P_k_max_1/Mpc"]), 200)
        z_array = self.redshift_array

        pk_linear = np.zeros((len(z_array), len(k_array)))
        pk_nonlinear = np.zeros((len(z_array), len(k_array)))

        for i, z in enumerate(z_array):
            for j, k in enumerate(k_array):
                pk_linear[i, j] = self.cosmo.pk_lin(k, z)
                if "non linear" in self.params:
                    pk_nonlinear[i, j] = self.cosmo.pk(k, z)
                else:
                    pk_nonlinear[i, j] = pk_linear[i, j]

        self._interpolators["linear"] = scipy.interpolate.RectBivariateSpline(
            z_array, k_array, pk_linear, kx=3, ky=3
        )

        if "non linear" in self.params:
            self._interpolators["nonlinear"] = scipy.interpolate.RectBivariateSpline(
                z_array, k_array, pk_nonlinear, kx=3, ky=3
            )

    def _set_background(self):
        """Compute background cosmological quantities."""
        background_arrays = self.get_background_arrays()
        self.chi_array = background_arrays["chi"]
        self.hubble_parameter_array = background_arrays["hubble_parameter"]
        self.hubble_parameter_inverse_Mpc_array = background_arrays[
            "hubble_parameter_inverse_Mpc"
        ]

        z_array = self.redshift_array
        sigma8_z = np.array([self.cosmo.sigma8_at_z(z) for z in z_array])
        sigma8_0 = sigma8_z[0] if z_array[0] == 0 else self.cosmo.sigma8()
        growth_function = sigma8_z / sigma8_0

        omega_m_z = np.array(
            [
                self.cosmo.Omega_m()
                * (1 + z) ** 3
                / (self.cosmo.Omega_m() * (1 + z) ** 3 + self.cosmo.Omega_Lambda())
                for z in z_array
            ]
        )
        growth_rate = omega_m_z**0.55

        self.growth_function_interpolator = scipy.interpolate.CubicSpline(
            z_array, growth_function, extrapolate=False
        )
        self.growth_rate_interpolator = scipy.interpolate.CubicSpline(
            z_array, growth_rate, extrapolate=False
        )

    def get_background_arrays(
        self, redshift_array: Optional[np.ndarray] = None
    ) -> dict[str, np.ndarray]:
        """
        Compute background quantities at given redshifts.

        Parameters
        ----------
        redshift_array : np.ndarray, optional
            Redshift values. If None, uses self.redshift_array

        Returns
        -------
        dict
            Dictionary with 'chi', 'hubble_parameter', and
            'hubble_parameter_inverse_Mpc' arrays
        """
        if redshift_array is None:
            redshift_array = self.redshift_array

        chi_array = np.array([self.cosmo.comoving_distance(z) for z in redshift_array])

        hubble_parameter_array = np.array(
            [self.cosmo.Hubble(z) * SPEED_OF_LIGHT for z in redshift_array]
        )

        h0 = self.cosmo.h() * 100
        hubble_parameter_inverse_Mpc_array = hubble_parameter_array / h0

        return {
            "chi": chi_array,
            "hubble_parameter": hubble_parameter_array,
            "hubble_parameter_inverse_Mpc": hubble_parameter_inverse_Mpc_array,
        }

    def get_cmb_lensing_window_function(self) -> dict[str, np.ndarray]:
        """
        Compute CMB lensing window function W_κ(χ).

        The lensing kernel is:
        W_κ(χ) = (3/2) Ω_m H0² (1+z) χ (χ*-χ) / (c² χ* H(z))

        Returns
        -------
        dict
            Dictionary with 'chi' and 'window_function' arrays
        """
        z_star = self.derived_params["zstar"]
        chi_star = self.cosmo.comoving_distance(z_star)

        npoints = len(self.redshift_array)
        z_arr_cmb_lensing = np.geomspace(max(self.zmin, 1e-3), z_star, npoints)
        chi_arr_cmb_lensing = np.array(
            [self.cosmo.comoving_distance(z) for z in z_arr_cmb_lensing]
        )

        h = self.cosmo.h()
        H0 = h * 100
        omega_m = self.cosmo.Omega_m()

        hubble_array = np.array(
            [self.cosmo.Hubble(z) * SPEED_OF_LIGHT for z in z_arr_cmb_lensing]
        )

        const = 1.5 * omega_m * H0**2 / SPEED_OF_LIGHT
        w_k = (
            const
            * (1 + z_arr_cmb_lensing)
            / hubble_array
            * chi_arr_cmb_lensing
            * (chi_star - chi_arr_cmb_lensing)
            / chi_star
        )

        return {
            "chi": chi_arr_cmb_lensing,
            "window_function": w_k,
        }

    def __del__(self):
        """Clean up CLASS instance."""
        if hasattr(self, "cosmo"):
            self.cosmo.struct_cleanup()
            self.cosmo.empty()


def get_class_quantities_from_config(config: Config, **kwargs) -> CLASSQuantities:
    """
    Create CLASSQuantities instance from configuration file.

    This factory function extracts relevant parameters from the config
    and initializes a CLASSQuantities object, mirroring the interface
    of get_camb_quantities_from_config.

    Parameters
    ----------
    config : Config
        Configuration object
    **kwargs : dict
        Additional parameters to override config values

    Returns
    -------
    CLASSQuantities
        Initialized CLASS computation object
    """
    cosmology_config = config["cosmology"]
    cosmology_kwargs = {
        k: v for k, v in cosmology_config.items() if isinstance(v, numbers.Number)
    }

    defaults = {
        "zmin": config.get("angular_power_spectra.zmin", 1e-4),
        "zmax": config.get("tracers.peculiar_velocity.zmax", 0.5),
        "kmax": config["kernels.kmax"],
        "lmax": config["angular_power_spectra.lmax"],
        "npoints": config.get("angular_power_spectra.npoints", 4096),
        "matter_power_spectrum": config.get(
            "cosmology.class.matter_power_spectrum", "linear"
        ),
        "redshift_spacing": config.get("tracers.peculiar_velocity.z_spacing", "linear"),
        "accuracy_boost": config.get("cosmology.class.accuracy_boost", 1.5),
        **cosmology_kwargs,
    }

    merged = {**defaults, **kwargs}
    return CLASSQuantities(**merged)


class CLASSCosmology(BaseCosmology):
    """
    Cosmology backend using CLASS Boltzmann solver.

    This class wraps CLASSQuantities and provides the BaseCosmology interface
    for computing cosmological quantities using CLASS.

    Parameters
    ----------
    quantities : CLASSQuantities
        Pre-computed CLASS quantities wrapper.
    cosmology_params : CosmologyParams, optional
        Cosmological parameters. If not provided, parameters will be
        reconstructed from CLASS results when accessed.
    """

    def __init__(
        self,
        quantities: CLASSQuantities,
        cosmology_params: Optional[CosmologyParams] = None,
    ):
        self.quantities = quantities
        self._cosmology_params = cosmology_params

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
    ) -> "CLASSCosmology":
        """
        Create CLASSCosmology from a CosmologyParams dataclass.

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
            Additional arguments passed to CLASSQuantities.from_params().

        Returns
        -------
        CLASSCosmology
            New instance with computed CLASS results.
        """
        quantities = CLASSQuantities.from_params(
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

        h = self.quantities.cosmo.h()
        return CosmologyParams(
            h=h,
            Omega_b=self.quantities.cosmo.Omega_b(),
            Omega_c=self.quantities.cosmo.Omega_m() - self.quantities.cosmo.Omega_b(),
            A_s=self.quantities.cosmo.get_current_derived_parameters(["A_s"])["A_s"],
            n_s=self.quantities.cosmo.n_s(),
            N_eff=self.quantities.cosmo.Neff(),
            Omega_k=self.quantities.cosmo.Omega0_k(),
        )

    @property
    def h(self) -> float:
        """Dimensionless Hubble parameter (H0 / 100 km/s/Mpc)."""
        return self.quantities.cosmo.h()

    @property
    def H0(self) -> float:
        """Hubble constant in km/s/Mpc."""
        return self.quantities.cosmo.h() * 100

    @property
    def omega_m(self) -> float:
        """Total matter density parameter (Omega_c + Omega_b)."""
        return self.quantities.cosmo.Omega_m()

    @property
    def chi_star(self) -> float:
        """Comoving distance to the surface of last scattering in Mpc."""
        return self.quantities.cosmo.comoving_distance(self.z_star)

    @property
    def z_star(self) -> float:
        """Redshift of the surface of last scattering."""
        return self.quantities.derived_params["zstar"]

    def luminosity_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        return np.array(
            [self.quantities.cosmo.luminosity_distance(zi) for zi in np.atleast_1d(z)]
        ).squeeze()

    def comoving_radial_distance(self, z: npt.ArrayLike) -> npt.NDArray:
        z = np.asarray(z)
        return np.array(
            [self.quantities.cosmo.comoving_distance(zi) for zi in np.atleast_1d(z)]
        ).squeeze()

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        z = np.asarray(z)
        h_z = np.array(
            [self.quantities.cosmo.Hubble(zi) for zi in np.atleast_1d(z)]
        ).squeeze()
        if units == "inverse_Mpc":
            return h_z
        else:
            c_km_s = 299792.458
            return h_z * c_km_s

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
            interp = self.quantities.pk_nonlinear_interpolator
        else:
            interp = self.quantities.pk_linear_interpolator
        return interp(z, k, grid=False)

    def transfer_function(
        self,
        k: npt.ArrayLike,
        z: npt.ArrayLike,
        transfer_function,
    ) -> npt.NDArray:
        """
        Compute the matter transfer function T(k, z).

        Note: CLASS does not provide separable transfer functions in the same
        way as CAMB. This method raises NotImplementedError for now.
        """
        raise NotImplementedError(
            "Transfer function decomposition not implemented for CLASS backend. "
            "Use CAMBCosmology if transfer function access is required."
        )

    def get_transfer_k(self, k: npt.ArrayLike, transfer_function) -> npt.NDArray:
        """Get k-dependent part of transfer function T(k)."""
        raise NotImplementedError(
            "Transfer function decomposition not implemented for CLASS backend."
        )

    def get_transfer_z(self, z: npt.ArrayLike, transfer_function) -> npt.NDArray:
        """Get z-dependent part of transfer function T(z)."""
        raise NotImplementedError(
            "Transfer function decomposition not implemented for CLASS backend."
        )

    def primordial_power_spectrum(self, k: npt.ArrayLike) -> npt.NDArray:
        """
        Compute primordial power spectrum P_primordial(k).

        Note: This is a simplified implementation using the standard formula.
        """
        k = np.asarray(k)
        k_pivot = 0.05
        A_s = self.params.A_s
        n_s = self.params.n_s
        return A_s * (k / k_pivot) ** (n_s - 1)

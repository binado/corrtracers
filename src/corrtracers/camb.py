import numbers
from typing import Literal, Optional, Sequence

import camb
import camb.model
import numpy as np
import scipy.interpolate
from camb.sources import SplinedSourceWindow

from corrtracers.config import Config
from corrtracers.utils import create_array, get_either, get_required

SPEED_OF_LIGHT = 299792458.0 / 1_000  # km /s
N_POINTS_DEFAULT_CAMB = 256


def get_camb_cosmology_params(**kwargs):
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
    cosmology_params = get_camb_cosmology_params(**kwargs)
    pars.InitPower.set_params(
        As=cosmology_params.pop("As"), ns=cosmology_params.pop("ns")
    )
    nonlinear = matter_power_spectrum == "nonlinear"
    z_sparse_arr = create_array(zmin, zmax, nsparse, spacing=redshift_spacing)
    pars.set_matter_power(redshifts=z_sparse_arr, kmax=kmax, nonlinear=nonlinear)
    pars.set_cosmology(neutrino_hierarchy=neutrino_hierarchy, **cosmology_params)
    pars.NonLinear = camb.model.NonLinear_both
    # pars.NonLinearModel.set_params(halofit_version='takahashi')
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
            "zmin": config["angular_power_spectra.camb.zmin"],
            "zmax": config["angular_power_spectra.camb.zmax"],
            "kmax": config["kernels.kmax"],
            "lmax": config["angular_power_spectra.lmax"],
            "npoints": config["angular_power_spectra.camb.npoints"],
            "nsparse": config["angular_power_spectra.camb.nsparse"],
            "neutrino_hierarchy": config["cosmology.camb.neutrino_hierarchy"],
            "matter_power_spectrum": config["cosmology.camb.matter_power_spectrum"],
            "redshift_spacing": config["angular_power_spectra.camb.z_spacing"],
            "accuracy_boost": config["cosmology.camb.accuracy_boost"],
            **cosmology_kwargs,
        }
        merged = {**defaults, **kwargs}
        return cls.from_arguments(**merged)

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

        # Get evolution quantities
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
        omega_m = (
            self.params.ombh2 + self.params.omch2
        ) / h**2  # Matter density parameter at z=0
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
        "zmin": config["angular_power_spectra.camb.zmin"],
        "zmax": config["angular_power_spectra.camb.zmax"],
        "kmax": config["kernels.kmax"],
        "lmax": config["angular_power_spectra.lmax"],
        "npoints": config["angular_power_spectra.camb.npoints"],
        "nsparse": config["angular_power_spectra.camb.nsparse"],
        "neutrino_hierarchy": config["cosmology.camb.neutrino_hierarchy"],
        "matter_power_spectrum": config["cosmology.camb.matter_power_spectrum"],
        "redshift_spacing": config["angular_power_spectra.camb.z_spacing"],
        "accuracy_boost": config["cosmology.camb.accuracy_boost"],
        **cosmology_kwargs,
    }
    merged = {**defaults, **kwargs}
    return CAMBQuantities(**merged)

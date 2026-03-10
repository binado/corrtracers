from __future__ import annotations

from typing import Any, Final, Literal, Sequence

import camb
import camb.model
import numpy as np
import numpy.typing as npt
import scipy.interpolate
from camb.sources import SplinedSourceWindow

from corrtracers.cosmology.base import BaseCosmology, TransferFunction
from corrtracers.params import CosmologyParams
from corrtracers.utils import (
    create_array,
    decompose_separable_batched_low_rank,
    decompose_separable_projection,
)

N_POINTS_DEFAULT_CAMB: Final[int] = 256


def get_camb_parameters(
    zmin: float,
    zmax: float,
    kmax: float,
    lmax: int,
    nsparse: int = N_POINTS_DEFAULT_CAMB,
    neutrino_hierarchy: str = "degenerate",
    matter_power_spectrum: Literal["linear", "nonlinear"] = "linear",
    redshift_spacing: Literal["linear", "geometric"] = "geometric",
    windows: Sequence[SplinedSourceWindow] | None = None,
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
    # cosmology_params = _get_camb_cosmology_params_internal(**kwargs)
    pars.InitPower.set_params(As=kwargs.pop("As"), ns=kwargs.pop("ns"))
    nonlinear = matter_power_spectrum == "nonlinear"
    z_sparse_arr = create_array(zmin, zmax, nsparse, spacing=redshift_spacing)
    pars.set_matter_power(
        redshifts=z_sparse_arr, kmax=kmax, nonlinear=nonlinear, silent=True
    )
    pars.set_cosmology(neutrino_hierarchy=neutrino_hierarchy, **kwargs)
    pars.NonLinear = (
        camb.model.NonLinear_both if nonlinear else camb.model.NonLinear_none
    )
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


class CAMBCosmology(BaseCosmology):
    """
    Cosmology backend using CAMB Boltzmann solver.

    This class provides the BaseCosmology interface for computing
    cosmological quantities using CAMB.

    Parameters
    ----------
    camb_params : camb.CAMBparams
        CAMB parameter object (already configured).
    z : npt.NDArray
        Redshift array for computations.
    cosmology_params : CosmologyParams, optional
        Cosmological parameters. If not provided, parameters will be
        reconstructed from CAMB results when accessed.
    weyl_transfer_n_modes : int, optional
        Number of separable modes used for the Weyl-potential transfer in
        FFTLog workflows (default: 3).
    """

    def __init__(
        self,
        camb_params: camb.CAMBparams,
        z: npt.NDArray,
        cosmology_params: CosmologyParams | None = None,
        weyl_transfer_n_modes: int = 3,
    ):
        self._camb_params = camb_params
        self._redshift_array = z
        self._cosmology_params = cosmology_params
        self._weyl_transfer_n_modes = max(1, int(weyl_transfer_n_modes))

        # Lazy-initialized attributes from CAMBQuantities
        self._results: camb.CAMBdata | None = None
        self._derived_params: dict | None = None
        self._interpolators: dict[str, Any] = {}
        self._growth_function_interpolator: scipy.interpolate.CubicSpline | None = None
        self._growth_rate_interpolator: scipy.interpolate.CubicSpline | None = None
        self._chi_array: npt.NDArray | None = None
        self._hubble_parameter_array: npt.NDArray | None = None
        self._hubble_parameter_inverse_Mpc_array: npt.NDArray | None = None

        # Transfer function caches
        self._transfer_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_k_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_z_interpolators: dict[TransferFunction, Any] = {}
        self._transfer_k_mode_interpolators: dict[TransferFunction, list[Any]] = {}
        self._transfer_z_mode_interpolators: dict[TransferFunction, list[Any]] = {}
        self._matter_transfer_data: Any | None = None

        # Trigger computation
        self._compute_results()

    @property
    def camb_params(self) -> camb.CAMBparams:
        """The CAMB parameter object (for advanced CAMB usage)."""
        return self._camb_params

    @classmethod
    def from_camb_params(
        cls,
        camb_params: camb.CAMBparams,
        z: npt.NDArray,
        cosmology_params: CosmologyParams | None = None,
        weyl_transfer_n_modes: int = 3,
    ) -> "CAMBCosmology":
        """
        Create CAMBCosmology from pre-configured CAMB parameters.

        This factory is useful when you need to modify CAMB parameters
        directly (e.g., extending redshift range for CMB lensing).

        Parameters
        ----------
        camb_params : camb.CAMBparams
            Pre-configured CAMB parameter object.
        z : npt.NDArray
            Redshift array for computations.
        cosmology_params : CosmologyParams, optional
            Original cosmology parameters (for reference).
        weyl_transfer_n_modes : int, optional
            Number of separable modes used for the Weyl-potential transfer.

        Returns
        -------
        CAMBCosmology
            New instance with the provided CAMB parameters.
        """
        return cls(
            camb_params,
            z,
            cosmology_params=cosmology_params,
            weyl_transfer_n_modes=weyl_transfer_n_modes,
        )

    @classmethod
    def from_params(
        cls,
        cosmology_params: CosmologyParams,
        zmin: float,
        zmax: float,
        kmax: float,
        lmax: int,
        npoints: int,
        nsparse: int = N_POINTS_DEFAULT_CAMB,
        *,
        neutrino_hierarchy: str = "degenerate",
        matter_power_spectrum: Literal["linear", "nonlinear"] = "linear",
        redshift_spacing: Literal["linear", "geometric"] = "geometric",
        windows: Sequence[SplinedSourceWindow] | None = None,
        accuracy_boost: int = 4,
        weyl_transfer_n_modes: int = 3,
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
        nsparse : int, optional
            Number of sparse redshift points for CAMB.
        neutrino_hierarchy : str, optional
            Neutrino mass hierarchy (default: 'degenerate').
        matter_power_spectrum : {'linear', 'nonlinear'}, optional
            Power spectrum type (default: 'linear').
        redshift_spacing : {'linear', 'geometric'}, optional
            Redshift grid spacing (default: 'geometric').
        windows : sequence of SplinedSourceWindow, optional
            Source windows for CAMB.
        accuracy_boost : int, optional
            CAMB accuracy parameter (default: 4).
        weyl_transfer_n_modes : int, optional
            Number of separable modes used for the Weyl-potential transfer.

        Returns
        -------
        CAMBCosmology
            New instance with computed CAMB results.
        """

        camb_cosmo = cosmology_params.to_camb_params()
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
        return cls(
            camb_params,
            z,
            cosmology_params=cosmology_params,
            weyl_transfer_n_modes=weyl_transfer_n_modes,
        )

    @property
    def params(self) -> CosmologyParams:
        if self._cosmology_params is not None:
            return self._cosmology_params
        from corrtracers.params import CosmologyParams

        camb_params = self.results.Params
        h = camb_params.H0 / 100
        return CosmologyParams.from_values(
            h=h,
            Omega_b=camb_params.ombh2 / h**2,
            Omega_c=camb_params.omch2 / h**2,
            A_s=camb_params.InitPower.As,
            n_s=camb_params.InitPower.ns,
            Neff=camb_params.N_eff,
            m_nu=camb_params.omnuh2 / h**2 if camb_params.omnuh2 > 0 else 0.0,
            Omega_k=camb_params.omk,
        )

    def _compute_results(self) -> camb.CAMBdata:
        """Compute CAMB results and set up interpolators."""
        results = camb.get_results(self._camb_params)
        self._derived_params = results.get_derived_params()
        self._results = results
        self._set_background()
        self._set_interpolators()
        return results

    def _set_interpolators(self):
        """Set up power spectrum interpolators."""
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

    def _set_background(self):
        """Set up background cosmology arrays and growth interpolators."""
        self._chi_array = self.results.comoving_radial_distance(self._redshift_array)
        self._hubble_parameter_array = self.results.hubble_parameter(
            self._redshift_array
        )
        self._hubble_parameter_inverse_Mpc_array = self.results.h_of_z(
            self._redshift_array
        )

        f_sigma_8 = self.results.get_fsigma8()[::-1]
        sigma_8 = self.results.get_sigmaR(
            8.0, var1="delta_nonu", var2="delta_nonu", hubble_units=False
        )[::-1]
        growth_function = sigma_8 / sigma_8[0]
        z_arr_internal = self._camb_params.Transfer.PK_redshifts[::-1]
        growth_rate = f_sigma_8 / sigma_8

        self._growth_function_interpolator = scipy.interpolate.CubicSpline(
            z_arr_internal, growth_function, extrapolate=False
        )
        self._growth_rate_interpolator = scipy.interpolate.CubicSpline(
            z_arr_internal, growth_rate, extrapolate=False
        )

    def get_source_cls(self) -> dict[str, npt.NDArray]:
        """Get source angular power spectra from CAMB."""
        return self.results.get_source_cls_dict(self._camb_params, raw_cl=True)

    @property
    def results(self) -> camb.CAMBdata:
        """CAMB results object."""
        if self._results is None:
            self._results = self._compute_results()
        return self._results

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

    def redshift_at_comoving_radial_distance(self, chi: npt.ArrayLike) -> npt.NDArray:
        chi = np.asarray(chi)
        shape = chi.shape
        chi_max = self.results.conformal_time(0)
        mask = chi > chi_max
        z = self.results.redshift_at_comoving_radial_distance(chi.ravel()).reshape(
            shape
        )
        z[mask] = np.nan
        return z

    def conformal_time(self, z: npt.ArrayLike) -> npt.NDArray:
        return self.results.conformal_time(np.atleast_1d(z))

    def hubble_parameter(
        self, z: npt.ArrayLike, units: Literal["inverse_Mpc", "default"] = "default"
    ) -> npt.NDArray:
        z = np.asarray(z)
        shape = z.shape
        if units == "inverse_Mpc":
            return self.results.h_of_z(z.ravel()).reshape(shape)
        else:
            return self.results.hubble_parameter(z.ravel()).reshape(shape)

    def normalized_growth_factor(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute linear growth factor D(z) normalized to D(z=0)=1."""
        z = np.asarray(z)
        if self._growth_function_interpolator is None:
            raise RuntimeError(
                "Growth function interpolator not initialized. Call _set_background() first."
            )
        dd = self._growth_function_interpolator(z)
        return np.nan_to_num(dd, nan=0.0)

    def growth_rate(self, z: npt.ArrayLike) -> npt.NDArray:
        """Compute growth rate f(z) = d ln D / d ln a."""
        z = np.asarray(z)
        if self._growth_rate_interpolator is None:
            raise RuntimeError(
                "Growth rate interpolator not initialized. Call _set_background() first."
            )
        f = self._growth_rate_interpolator(z)
        return np.nan_to_num(f, nan=0.0)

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
            return self._interpolators["nonlinear"].P(z, k, grid=False)
        else:
            return self._interpolators["linear"].P(z, k, grid=False)

    def _ensure_separable_transfer(self, transfer_function: TransferFunction):
        """Ensure separable transfer functions are computed and cached."""
        if transfer_function not in self._transfer_k_interpolators:
            if self._matter_transfer_data is None:
                self._matter_transfer_data = self.results.get_matter_transfer_data()

            matter_transfer_data = self._matter_transfer_data

            k_camb = matter_transfer_data.q
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            t_kz = matter_transfer_data.transfer_data[
                transfer_function.camb_model - 1, :, ::-1
            ]
            if transfer_function is not TransferFunction.WEYL_POTENTIAL:
                t_kz *= k_camb[:, np.newaxis] ** 2

            tk_camb, tz_camb = decompose_separable_projection(t_kz)

            logk_camb = np.log(k_camb)
            self._transfer_k_interpolators[transfer_function] = (
                scipy.interpolate.CubicSpline(logk_camb, tk_camb, extrapolate=False)
            )
            self._transfer_z_interpolators[transfer_function] = (
                scipy.interpolate.CubicSpline(z_camb, tz_camb, extrapolate=False)
            )

    def _ensure_transfer_modes(self, transfer_function: TransferFunction):
        """Ensure low-rank transfer modes are computed and cached."""
        if transfer_function not in self._transfer_k_mode_interpolators:
            if self._matter_transfer_data is None:
                self._matter_transfer_data = self.results.get_matter_transfer_data()

            matter_transfer_data = self._matter_transfer_data

            k_camb = matter_transfer_data.q
            z_camb = np.array(self.results.transfer_redshifts)[::-1]

            t_kz = np.array(
                matter_transfer_data.transfer_data[
                    transfer_function.camb_model - 1, :, ::-1
                ],
                copy=True,
            )

            if transfer_function is TransferFunction.WEYL_POTENTIAL:
                n_modes = self._weyl_transfer_n_modes
                if n_modes == 1:
                    tk_camb, tz_camb = decompose_separable_projection(t_kz)
                    tk_modes = [tk_camb]
                    tz_modes = [tz_camb]
                else:
                    tk_camb_modes, tz_camb_modes = decompose_separable_batched_low_rank(
                        t_kz, n_modes
                    )
                    tk_modes = list(tk_camb_modes)
                    tz_modes = list(tz_camb_modes)
            else:
                t_kz *= k_camb[:, np.newaxis] ** 2
                tk_camb, tz_camb = decompose_separable_projection(t_kz)
                tk_modes = [tk_camb]
                tz_modes = [tz_camb]

            logk_camb = np.log(k_camb)
            self._transfer_k_mode_interpolators[transfer_function] = [
                scipy.interpolate.CubicSpline(logk_camb, tk_mode, extrapolate=False)
                for tk_mode in tk_modes
            ]
            self._transfer_z_mode_interpolators[transfer_function] = [
                scipy.interpolate.CubicSpline(z_camb, tz_mode, extrapolate=False)
                for tz_mode in tz_modes
            ]

    def get_transfer_k(
        self, k: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get k-dependent part of transfer function T(k)."""
        self._ensure_separable_transfer(transfer_function)
        logk = np.log(k)
        tk = self._transfer_k_interpolators[transfer_function](logk)
        return np.nan_to_num(tk, nan=0.0)

    def get_transfer_z(
        self, z: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get z-dependent part of transfer function T(z)."""
        self._ensure_separable_transfer(transfer_function)
        z = np.asarray(z)
        tz = self._transfer_z_interpolators[transfer_function](z)
        return np.nan_to_num(tz, nan=0.0)

    def get_transfer_k_modes(
        self, k: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get low-rank k-dependent transfer modes T_i(k)."""
        self._ensure_transfer_modes(transfer_function)
        logk = np.log(k)
        tk_modes = [
            interpolator(logk)
            for interpolator in self._transfer_k_mode_interpolators[transfer_function]
        ]
        return np.nan_to_num(np.stack(tk_modes, axis=0), nan=0.0)

    def get_transfer_z_modes(
        self, z: npt.ArrayLike, transfer_function: TransferFunction
    ) -> npt.NDArray:
        """Get low-rank z-dependent transfer modes T_i(z)."""
        self._ensure_transfer_modes(transfer_function)
        z = np.asarray(z)
        tz_modes = [
            interpolator(z)
            for interpolator in self._transfer_z_mode_interpolators[transfer_function]
        ]
        return np.nan_to_num(np.stack(tz_modes, axis=0), nan=0.0)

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
        T : npt.NDArray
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
        return self._camb_params.scalar_power(k.ravel()).reshape(shape)

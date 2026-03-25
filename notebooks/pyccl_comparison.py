# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tracer Comparison: corrtracers vs pyccl
#
# This notebook compares the tracer implementations in `corrtracers`
# against the reference implementation in `pyccl`.
#
# The comparison includes:
# - radial window functions,
# - auto spectra computed with Limber and FFTLog / non-Limber methods,
# - Limber vs FFTLog residuals within each code.
#
# We start with three tracers:
# - weak lensing,
# - galaxy clustering,
# - CMB lensing.
#
# Weak lensing and galaxy clustering share the same Gaussian source
# distribution. For the two lensing tracers, the `pyccl` radial kernel is
# converted into the same Weyl-potential convention used by `corrtracers`.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pyccl as ccl

from corrtracers.correlations import AngularClIntegrator
from corrtracers.cosmology import CAMBCosmology, TransferFunction
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import CMBLensingKernel, DensityKernel
from corrtracers.observables import CMBLensing, GalaxyClustering, WeakLensing
from corrtracers.params import CosmologyParams, Parameter
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey

# %config InlineBackend.figure_format = 'retina'

# %% [markdown]
# ## Shared setup
#
# Each comparison class accepts optional `limber_integrator` and
# `fftlog_integrator` arguments, so the same tracer setup can be rerun with
# alternative corrtracers integration settings.

# %%
NPOINTS = 1024
ELLS = np.arange(10, 2001)
K = np.geomspace(1e-3, 10.0, NPOINTS)
Z_GAUSSIAN = np.linspace(1e-3, 2.5, NPOINTS)
Z_CMB = np.geomspace(1e-3, 1100.0, NPOINTS)

Z0 = 0.9
SIGMA_Z = 0.15

CORRTRACERS_STYLE = {"lw": 2.0}
PYCCL_STYLE = {"lw": 1.8, "ls": "--"}

LIMBER_COLOR = "C0"
FFTLOG_COLOR = "C1"
CORRTRACERS_RESIDUAL_COLOR = "black"
PYCCL_RESIDUAL_COLOR = "C3"


def gaussian_dndz(z: np.ndarray, z0: float, sigma_z: float) -> np.ndarray:
    profile = np.exp(-0.5 * ((z - z0) / sigma_z) ** 2)
    return profile / np.trapezoid(profile, z)


def relative_residual(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.divide(
        values - reference,
        reference,
        out=np.zeros_like(values, dtype=float),
        where=np.abs(reference) > 0,
    )


def positive_residual_mask(residual: np.ndarray) -> np.ndarray:
    return np.isfinite(residual) & (np.abs(residual) > 0.0)


def positive_mask(*arrays: np.ndarray) -> np.ndarray:
    mask = np.ones_like(arrays[0], dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array) & (array > 0.0)
    return mask


def summarize_residuals(name: str, residual: np.ndarray) -> None:
    mask = np.isfinite(residual)
    print(
        f"{name}:",
        f"median={np.median(np.abs(residual[mask])):.3e}",
        f"max={np.max(np.abs(residual[mask])):.3e}",
    )


def summarize_comparison(name: str, values: np.ndarray, reference: np.ndarray) -> None:
    mask = positive_mask(values, reference)
    summarize_residuals(name, relative_residual(values[mask], reference[mask]))


def plot_curves_with_residuals(
    axes: tuple[plt.Axes, plt.Axes],
    x: np.ndarray,
    arrays: tuple[np.ndarray, np.ndarray],
    labels: tuple[str, str],
    *,
    ylabel: str,
    residual_ylabel: str,
    xlabel: str,
    title: str,
    styles: tuple[dict[str, object], dict[str, object]] | None = None,
) -> None:
    ax_main, ax_residual = axes
    reference = arrays[1]
    mask = positive_mask(arrays[0], reference)
    residual = relative_residual(arrays[0][mask], reference[mask])
    residual_mask = positive_residual_mask(residual)

    if styles is None:
        styles = ({}, {})

    for curve, label, style in zip(arrays, labels, styles, strict=True):
        ax_main.loglog(x[mask], curve[mask], label=label, **style)

    ax_main.set_ylabel(ylabel)
    ax_main.set_title(title)
    ax_main.grid(alpha=0.3)
    ax_main.legend()

    ax_residual.loglog(
        x[mask][residual_mask],
        np.abs(residual[residual_mask]),
        color=PYCCL_RESIDUAL_COLOR,
        lw=1.8,
    )
    ax_residual.set_xlabel(xlabel)
    ax_residual.set_ylabel(residual_ylabel)
    ax_residual.grid(alpha=0.3)


def transfer_ratio_density_to_weyl(
    cosmology: CAMBCosmology, z: np.ndarray
) -> np.ndarray:
    transfer_density = cosmology.transfer_function(
        1.0, z, TransferFunction.DENSITY_CONTRAST
    )
    transfer_weyl = cosmology.transfer_function(1.0, z, TransferFunction.WEYL_POTENTIAL)
    return -transfer_density / transfer_weyl


def convert_lensing_kernel_to_corrtracers_window(
    kernel: np.ndarray,
    z: np.ndarray,
    cosmology: CAMBCosmology,
) -> np.ndarray:
    return kernel * transfer_ratio_density_to_weyl(cosmology, z)


dndz_gaussian = gaussian_dndz(Z_GAUSSIAN, Z0, SIGMA_Z)
gaussian_survey = NumberCountsSurvey(
    name="GAUSSIAN_NZ",
    z=Z_GAUSSIAN,
    nz=dndz_gaussian,
    sky_area=4.0 * np.pi,
)
unit_bias = Parameter(
    name="b1",
    value=1.0,
    parameter_type="bias",
    latex_label="b_1",
)

params = CosmologyParams.from_values(
    h=0.7,
    Omega_b=0.05,
    Omega_c=0.25,
    A_s=2e-9,
    n_s=0.96,
)

corrtracers_cosmology = CAMBCosmology.from_params(
    params,
    zmin=float(Z_GAUSSIAN[0]),
    zmax=float(Z_CMB[-1]),
    kmax=float(K[-1]),
    lmax=int(ELLS[-1]),
    npoints=NPOINTS,
)

pyccl_cosmology = ccl.Cosmology(
    Omega_c=params.Omega_c.value,
    Omega_b=params.Omega_b.value,
    h=params.h.value,
    n_s=params.n_s.value,
    A_s=params.A_s.value,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="linear",
)


class BaseTracerComparison:
    def __init__(
        self,
        *,
        observable: object,
        tracer_pyccl: object,
        chi: np.ndarray,
        z: np.ndarray,
        chi_min: float,
        tracer_label: str,
        window_ylabel: str,
        window_title: str,
        spectrum_ylabel: str,
        limber_integrator: object | None = None,
        fftlog_integrator: object | None = None,
    ) -> None:
        self.observable = observable
        self.tracer_pyccl = tracer_pyccl
        self.chi = chi
        self.z = z
        self.chi_min = chi_min
        self.tracer_label = tracer_label
        self.window_ylabel = window_ylabel
        self.window_title = window_title
        self.spectrum_ylabel = spectrum_ylabel
        if limber_integrator is None:
            limber_integrator = LimberSourceTermIntegrator()
        if fftlog_integrator is None:
            fftlog_integrator = FFTLogSourceTermIntegrator(
                bias=0.1,
                lowring=True,
                transfer_n_modes=5,
            )
        self.limber_integrator = limber_integrator
        self.fftlog_integrator = fftlog_integrator
        self._window_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._cl_cache: dict[str, np.ndarray] = {}

    def corrtracers_window_transform(
        self, window: np.ndarray, chi: np.ndarray
    ) -> np.ndarray:
        del chi
        return window

    def pyccl_window_transform(
        self, kernel: np.ndarray, chi: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        del chi, z
        return kernel

    def build_window_comparison(self) -> tuple[np.ndarray, np.ndarray]:
        if self._window_cache is None:
            window_corrtracers = self.corrtracers_window_transform(
                self.observable.window_function(corrtracers_cosmology, self.chi),
                self.chi,
            )
            window_pyccl = self.pyccl_window_transform(
                self.tracer_pyccl.get_kernel(self.chi)[0],
                self.chi,
                self.z,
            )
            self._window_cache = (window_corrtracers, window_pyccl)
        return self._window_cache

    def compute_corrtracers_cl(self, *, method: str) -> np.ndarray:
        if method not in self._cl_cache:
            integrator = self.limber_integrator
            if method == "fftlog":
                integrator = self.fftlog_integrator
            elif method != "limber":
                raise ValueError(f"Unknown corrtracers integration method: {method}")
            self._cl_cache[method] = AngularClIntegrator(
                observables=[self.observable],
                ells=ELLS,
                k=K,
                cosmology=corrtracers_cosmology,
                integrator=integrator,
            ).angular_cl_matrix(include_noise=False)[:, 0, 0]
        return self._cl_cache[method]

    def compute_pyccl_cl(self, *, non_limber: bool) -> np.ndarray:
        cache_key = "pyccl_fftlog" if non_limber else "pyccl_limber"
        if cache_key not in self._cl_cache:
            kwargs: dict[str, float | int] = {"l_limber": 0}
            if non_limber:
                kwargs = {
                    "l_limber": int(ELLS[-1] + 10),
                    "fkem_chi_min": self.chi_min,
                    "fkem_Nchi": NPOINTS,
                }
            self._cl_cache[cache_key] = ccl.angular_cl(
                pyccl_cosmology,
                self.tracer_pyccl,
                self.tracer_pyccl,
                ELLS,
                p_of_k_a="delta_matter:delta_matter",
                **kwargs,
            )
        return self._cl_cache[cache_key]

    def plot_window_functions(self) -> None:
        window_corrtracers, window_pyccl = self.build_window_comparison()
        summarize_comparison(
            f"{self.tracer_label} window residual summary",
            window_corrtracers,
            window_pyccl,
        )

        fig_window, (ax_window, ax_window_resid) = plt.subplots(
            2,
            1,
            figsize=(8, 7),
            sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )

        plot_curves_with_residuals(
            (ax_window, ax_window_resid),
            self.chi,
            (window_corrtracers, window_pyccl),
            ("corrtracers", "pyccl"),
            ylabel=self.window_ylabel,
            residual_ylabel=r"$\Delta W / W_{\rm pyccl}$",
            xlabel=r"$\chi\ [{\rm Mpc}]$",
            title=self.window_title,
            styles=(CORRTRACERS_STYLE, PYCCL_STYLE),
        )

        fig_window.tight_layout()

    def plot_angular_cls(self) -> None:
        cl_corrtracers = self.compute_corrtracers_cl(method="limber")
        cl_pyccl = self.compute_pyccl_cl(non_limber=False)
        cl_corrtracers_fftlog = self.compute_corrtracers_cl(method="fftlog")
        cl_pyccl_fftlog = self.compute_pyccl_cl(non_limber=True)

        summarize_comparison(
            f"{self.tracer_label} Limber C_ell residual summary",
            cl_corrtracers,
            cl_pyccl,
        )
        summarize_comparison(
            f"{self.tracer_label} FFTLog C_ell residual summary",
            cl_corrtracers_fftlog,
            cl_pyccl_fftlog,
        )

        fig_spectra, axes_spectra = plt.subplots(
            2,
            2,
            figsize=(13, 8),
            sharex="col",
            gridspec_kw={"height_ratios": [2, 1]},
        )

        ax_cl, ax_fftlog = axes_spectra[0]
        ax_cl_resid, ax_fftlog_resid = axes_spectra[1]

        plot_curves_with_residuals(
            (ax_cl, ax_cl_resid),
            ELLS,
            (cl_corrtracers, cl_pyccl),
            ("corrtracers", "pyccl"),
            ylabel=self.spectrum_ylabel,
            residual_ylabel=r"$\Delta C_\ell / C_{\ell, {\rm pyccl}}$",
            xlabel=r"$\ell$",
            title=f"{self.tracer_label} Auto Spectrum (Linear Limber)",
            styles=(CORRTRACERS_STYLE, PYCCL_STYLE),
        )

        plot_curves_with_residuals(
            (ax_fftlog, ax_fftlog_resid),
            ELLS,
            (cl_corrtracers_fftlog, cl_pyccl_fftlog),
            ("corrtracers FFTLog", "pyccl non-Limber"),
            ylabel=self.spectrum_ylabel,
            residual_ylabel=r"$\Delta C_\ell / C_{\ell, {\rm pyccl}}$",
            xlabel=r"$\ell$",
            title=f"{self.tracer_label} Auto Spectrum (FFTLog / non-Limber)",
            styles=(CORRTRACERS_STYLE, PYCCL_STYLE),
        )

        fig_spectra.tight_layout()

    def plot_angular_cls_method_comparison(self) -> None:
        cl_corrtracers = self.compute_corrtracers_cl(method="limber")
        cl_pyccl = self.compute_pyccl_cl(non_limber=False)
        cl_corrtracers_fftlog = self.compute_corrtracers_cl(method="fftlog")
        cl_pyccl_fftlog = self.compute_pyccl_cl(non_limber=True)

        corrtracers_method_residual = relative_residual(
            cl_corrtracers, cl_corrtracers_fftlog
        )
        pyccl_method_residual = relative_residual(cl_pyccl, cl_pyccl_fftlog)
        corrtracers_method_mask = positive_residual_mask(corrtracers_method_residual)
        pyccl_method_mask = positive_residual_mask(pyccl_method_residual)

        summarize_residuals(
            f"{self.tracer_label} corrtracers Limber / FFTLog residual summary",
            corrtracers_method_residual,
        )
        summarize_residuals(
            f"{self.tracer_label} pyccl Limber / non-Limber residual summary",
            pyccl_method_residual,
        )

        fig_methods, (ax_methods, ax_methods_resid) = plt.subplots(
            2,
            1,
            figsize=(8, 7),
            sharex=True,
            gridspec_kw={"height_ratios": [2, 1]},
        )

        ax_methods.loglog(
            ELLS,
            cl_corrtracers,
            color=LIMBER_COLOR,
            label="corrtracers Limber",
            **CORRTRACERS_STYLE,
        )
        ax_methods.loglog(
            ELLS,
            cl_corrtracers_fftlog,
            color=FFTLOG_COLOR,
            label="corrtracers FFTLog",
            **CORRTRACERS_STYLE,
        )
        ax_methods.loglog(
            ELLS,
            cl_pyccl,
            color=LIMBER_COLOR,
            label="pyccl Limber",
            **PYCCL_STYLE,
        )
        ax_methods.loglog(
            ELLS,
            cl_pyccl_fftlog,
            color=FFTLOG_COLOR,
            label="pyccl non-Limber",
            **PYCCL_STYLE,
        )
        ax_methods.set_ylabel(self.spectrum_ylabel)
        ax_methods.set_title(
            f"{self.tracer_label}: Limber vs FFTLog / non-Limber by Code"
        )
        ax_methods.grid(alpha=0.3)
        ax_methods.legend(ncol=2)

        ax_methods_resid.loglog(
            ELLS[corrtracers_method_mask],
            np.abs(corrtracers_method_residual[corrtracers_method_mask]),
            color=CORRTRACERS_RESIDUAL_COLOR,
            lw=1.8,
            label="corrtracers",
        )
        ax_methods_resid.loglog(
            ELLS[pyccl_method_mask],
            np.abs(pyccl_method_residual[pyccl_method_mask]),
            color=PYCCL_RESIDUAL_COLOR,
            lw=1.8,
            ls="--",
            label="pyccl",
        )
        ax_methods_resid.set_xlabel(r"$\ell$")
        ax_methods_resid.set_ylabel(r"$\Delta C_\ell / C_{\ell, {\rm FFTLog}}$")
        ax_methods_resid.grid(alpha=0.3)
        ax_methods_resid.legend()

        fig_methods.tight_layout()


# %% [markdown]
# ## Weak lensing
#
# `corrtracers` stores the reduced Weyl-potential window, while `pyccl`
# exposes the full lensing kernel in the density-based convention. To compare
# both, we convert the `pyccl` kernel into the rescaled quantity
# $\chi^2 W^\mathrm{L}(\chi)$ used in the current notebook.
#
# ### Conventions
#
# To set up a proper comparison, we need to take into account the different
# conventions in the codes. Our window function $W^{\mathrm{L}}(\chi)$ is
# given by
#
# $$
# W^{\mathrm{L}}(\chi) = \int_\chi^{+\infty} d \chi' \frac{dn}{d \chi}
# \left (\frac{\chi' - \chi}{\chi \chi'} \right),
# $$
#
# which matches Eq. (29) of the CCL paper. The quantity that `pyccl`
# computes is
#
# $$
# W^{\mathrm{L}}_{\mathrm{CCL}} =
# \frac{3 H_0^2 \Omega_m}{2a} \chi \int_\chi^{+\infty} d \chi'
# \frac{dn}{d \chi} \left (\frac{\chi' - \chi}{\chi'} \right).
# $$
#
# The prefactor $3 H_0^2 \Omega_m/2a$ corresponds the ratio between the
# transfer functions of the primordial potentials and of matter,
#
# $$
# \frac{T_{\phi + \psi}}{T_\delta} =
# -\frac{1}{k^2} \frac{3 H_0^2 \Omega_m}{2a},
# $$
#
# and the $\chi^2$ difference amounts to the different conventions in the
# line-of-sight integration used to compute the $C_\ell$. In the following
# cells, we compute both quantities and convert them to the rescaled
# $\chi^2 W^{\mathrm{L}}(\chi)$ convention.


# %%
class WeakLensingComparison(BaseTracerComparison):
    def __init__(
        self,
        survey: NumberCountsSurvey,
        *,
        limber_integrator: object | None = None,
        fftlog_integrator: object | None = None,
    ) -> None:
        chi = corrtracers_cosmology.comoving_radial_distance(survey.z)
        super().__init__(
            observable=WeakLensing(survey, shape_noise=0.0),
            tracer_pyccl=ccl.WeakLensingTracer(
                pyccl_cosmology,
                dndz=(survey.z, survey.nz),
                has_shear=True,
                n_samples=NPOINTS,
            ),
            chi=chi,
            z=survey.z,
            chi_min=float(chi[1]),
            tracer_label="Weak-Lensing",
            window_ylabel=r"$\chi^2 W^\mathrm{L}(\chi)$",
            window_title="Weak-Lensing Window Function",
            spectrum_ylabel=r"$C_\ell^{\gamma\gamma}$",
            limber_integrator=limber_integrator,
            fftlog_integrator=fftlog_integrator,
        )

    def corrtracers_window_transform(
        self, window: np.ndarray, chi: np.ndarray
    ) -> np.ndarray:
        return window * chi**2

    def pyccl_window_transform(
        self, kernel: np.ndarray, chi: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        del chi
        return convert_lensing_kernel_to_corrtracers_window(
            kernel,
            z,
            corrtracers_cosmology,
        )


# Example:
# weak_lensing_comparison = WeakLensingComparison(
#     gaussian_survey,
#     fftlog_integrator=FFTLogSourceTermIntegrator(
#         bias=0.3,
#         lowring=False,
#         transfer_n_modes=5,
#     ),
# )
weak_lensing_comparison = WeakLensingComparison(gaussian_survey)
weak_lensing_comparison.plot_window_functions()
weak_lensing_comparison.plot_angular_cls()
weak_lensing_comparison.plot_angular_cls_method_comparison()

# %% [markdown]
# ## Galaxy clustering
#
# For pure number counts with constant unit bias and no RSD or magnification,
# the radial kernel in `pyccl.NumberCountsTracer` matches the
# `corrtracers` density window directly.


# %%
class GalaxyClusteringComparison(BaseTracerComparison):
    def __init__(
        self,
        survey: NumberCountsSurvey,
        bias: Parameter,
        *,
        limber_integrator: object | None = None,
        fftlog_integrator: object | None = None,
    ) -> None:
        chi = corrtracers_cosmology.comoving_radial_distance(survey.z)
        super().__init__(
            observable=GalaxyClustering(
                survey,
                kernels=[DensityKernel.from_survey(survey, bias)],
            ),
            tracer_pyccl=ccl.NumberCountsTracer(
                pyccl_cosmology,
                dndz=(survey.z, survey.nz),
                bias=(survey.z, np.full_like(survey.z, bias.value, dtype=float)),
                has_rsd=False,
                n_samples=NPOINTS,
            ),
            chi=chi,
            z=survey.z,
            chi_min=float(chi[1]),
            tracer_label="Galaxy Clustering",
            window_ylabel=r"$W^\mathrm{g}(\chi)$",
            window_title="Galaxy-Clustering Window Function",
            spectrum_ylabel=r"$C_\ell^{gg}$",
            limber_integrator=limber_integrator,
            fftlog_integrator=fftlog_integrator,
        )


galaxy_clustering_comparison = GalaxyClusteringComparison(gaussian_survey, unit_bias)
galaxy_clustering_comparison.plot_window_functions()
galaxy_clustering_comparison.plot_angular_cls()
galaxy_clustering_comparison.plot_angular_cls_method_comparison()

# %% [markdown]
# ## CMB lensing
#
# As for weak lensing, we compare the rescaled quantity
# $\chi^2 W^\kappa(\chi)$ after converting the `pyccl` kernel into the
# `corrtracers` Weyl-potential convention.


# %%
class CMBLensingComparison(BaseTracerComparison):
    def __init__(
        self,
        survey: CMBLensingSurvey,
        z: np.ndarray,
        *,
        fftlog_high_chi_taper_width: float = 0.05,
        limber_integrator: object | None = None,
        fftlog_integrator: object | None = None,
    ) -> None:
        chi = corrtracers_cosmology.comoving_radial_distance(z)
        z_source = float(z[-1])
        super().__init__(
            observable=CMBLensing(
                survey,
                kernels=[
                    CMBLensingKernel(
                        z_star=z_source,
                        fftlog_high_chi_taper_width=fftlog_high_chi_taper_width,
                    )
                ],
                zmin=float(z[0]),
                npoints=NPOINTS,
            ),
            tracer_pyccl=ccl.CMBLensingTracer(
                pyccl_cosmology,
                z_source=z_source,
                n_samples=NPOINTS,
            ),
            chi=chi,
            z=z,
            chi_min=float(chi[1]),
            tracer_label="CMB Lensing",
            window_ylabel=r"$\chi^2 W^\kappa(\chi)$",
            window_title="CMB-Lensing Window Function",
            spectrum_ylabel=r"$C_\ell^{\kappa\kappa}$",
            limber_integrator=limber_integrator,
            fftlog_integrator=fftlog_integrator,
        )

    def corrtracers_window_transform(
        self, window: np.ndarray, chi: np.ndarray
    ) -> np.ndarray:
        return window * chi**2

    def pyccl_window_transform(
        self, kernel: np.ndarray, chi: np.ndarray, z: np.ndarray
    ) -> np.ndarray:
        del chi
        return convert_lensing_kernel_to_corrtracers_window(
            kernel,
            z,
            corrtracers_cosmology,
        )


cmb_survey = CMBLensingSurvey(
    "TEST_CMB",
    ELLS,
    np.zeros_like(ELLS, dtype=float),
)
cmb_lensing_comparison = CMBLensingComparison(cmb_survey, Z_CMB)
cmb_lensing_comparison.plot_window_functions()
cmb_lensing_comparison.plot_angular_cls()
cmb_lensing_comparison.plot_angular_cls_method_comparison()

# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.2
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
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pyccl as ccl

import corrtracers as ct

jax.config.update("jax_enable_x64", True)

# %config InlineBackend.figure_format = 'retina'

# %% [markdown]
# ## Shared setup
#
# Each comparison class accepts optional `limber_integrator` and
# `fftlog_integrator` arguments, so the same tracer setup can be rerun with
# alternative corrtracers integration settings. `Model.default_params()` fills
# Planck 2018 values, so both the quadrature grids (`fiducial=`) and the
# parameter tree passed to `model.cl` use `FIDUCIAL`.
#
# The `Tabulated` power-spectrum backend is interpolated from the same CCL
# linear $P(k, z=0)$, so residuals measure the projection rather than the
# Boltzmann solver. v1 FFTLog has no `lowring` / `transfer_n_modes` knobs.

# %%
NPOINTS = 1024
ELLS = np.arange(10, 2001)
K = np.geomspace(1e-3, 10.0, NPOINTS)
Z_GAUSSIAN = np.linspace(1e-3, 2.5, NPOINTS)
Z_CMB = np.geomspace(1e-3, 1100.0, NPOINTS)

Z0 = 0.9
SIGMA_Z = 0.15

INCLUDE_GC_RSD = False
INCLUDE_GC_LENSING_MAGNIFICATION = True
GC_MAG_BIAS_S = 1.0
UNIT_BIAS = 1.0

CORRTRACERS_STYLE = {"lw": 2.0}
PYCCL_STYLE = {"lw": 1.8, "ls": "--"}

LIMBER_COLOR = "C0"
FFTLOG_COLOR = "C1"
CORRTRACERS_RESIDUAL_COLOR = "black"
PYCCL_RESIDUAL_COLOR = "C3"

FFTLOG_BIAS = -0.3

h = 0.7
Omega_b = 0.05
Omega_c = 0.25
A_s = 2e-9
n_s = 0.96
FIDUCIAL = {
    "omega_b": Omega_b * h**2,
    "omega_cdm": Omega_c * h**2,
    "h": h,
    "n_s": n_s,
    "ln10As": float(np.log(A_s * 1e10)),
}

pyccl_cosmology: Any = ccl.Cosmology(
    Omega_c=Omega_c,
    Omega_b=Omega_b,
    h=h,
    n_s=n_s,
    A_s=A_s,
    m_nu=0.0,
    T_CMB=2.7255,
    Neff=3.044,
    transfer_function="boltzmann_camb",
    matter_power_spectrum="linear",
)
pk = ct.pk.Tabulated.from_ccl(pyccl_cosmology, np.geomspace(1e-5, 50, 4000))
cosmology = ct.Cosmology(pk=pk)
state = cosmology(
    {key: jnp.asarray(value) for key, value in FIDUCIAL.items()},
    ct.Grids.background_only(),
)
Z_STAR = float(np.asarray(state.z_of_chi(state.chi_star)))

limber_integrator = ct.Limber(n_k=NPOINTS, k_min=float(K[0]), k_max=float(K[-1]))
fftlog_integrator = ct.FFTLog(n_chi=NPOINTS, bias=FFTLOG_BIAS)


def gaussian_dndz(z: npt.NDArray, z0: float, sigma_z: float) -> npt.NDArray:
    profile = np.exp(-0.5 * ((z - z0) / sigma_z) ** 2)
    return profile / np.trapezoid(profile, z)


def relative_residual(values: npt.NDArray, reference: npt.NDArray) -> npt.NDArray:
    return np.divide(
        values - reference,
        reference,
        out=np.zeros_like(values, dtype=float),
        where=np.abs(reference) > 0,
    )


def positive_residual_mask(residual: npt.NDArray) -> npt.NDArray:
    return np.isfinite(residual) & (np.abs(residual) > 0.0)


def positive_mask(*arrays: npt.NDArray) -> npt.NDArray:
    mask = np.ones_like(arrays[0], dtype=bool)
    for array in arrays:
        mask &= np.isfinite(array) & (array > 0.0)
    return mask


def summarize_residuals(name: str, residual: npt.NDArray) -> None:
    mask = np.isfinite(residual)
    print(
        f"{name}:",
        f"median={np.median(np.abs(residual[mask])):.3e}",
        f"max={np.max(np.abs(residual[mask])):.3e}",
    )


def summarize_comparison(
    name: str, values: npt.NDArray, reference: npt.NDArray
) -> None:
    mask = positive_mask(values, reference)
    summarize_residuals(name, relative_residual(values[mask], reference[mask]))


def plot_curves_with_residuals(
    axes: tuple[plt.Axes, plt.Axes],
    x: npt.NDArray,
    arrays: tuple[npt.NDArray, npt.NDArray],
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


def transfer_ratio_density_to_weyl(z: npt.NDArray) -> npt.NDArray:
    z_j = jnp.asarray(z)
    t_density = state.transfer(ct.Transfer.DENSITY, 1.0, z_j)
    t_weyl = state.transfer(ct.Transfer.WEYL, 1.0, z_j)
    return np.asarray(-t_density / t_weyl)


def convert_lensing_kernel_to_corrtracers_window(
    kernel: npt.NDArray,
    z: npt.NDArray,
) -> npt.NDArray:
    return kernel * transfer_ratio_density_to_weyl(z)


def radial_window(
    tracer: ct.Tracer,
    term: ct.Term,
    chi: npt.NDArray,
    p: dict | None = None,
    *,
    limber: bool = True,
) -> npt.NDArray:
    if p is None:
        p = tracer.default_params()
    chi_j = jnp.asarray(chi)
    z = state.z_of_chi(chi_j)
    sel = tracer.selection(chi_j, z, state)
    bias = tracer.bias_at(z, state, p)
    return np.asarray(term.window(chi_j, state, sel, bias, limber=limber))


def model_params(model: ct.Model) -> dict:
    params = model.default_params()
    params["cosmo"] = {**params["cosmo"], **FIDUCIAL, "fNL": 0.0}
    return params


dndz_gaussian = gaussian_dndz(Z_GAUSSIAN, Z0, SIGMA_Z)
gaussian_survey = SimpleNamespace(z=Z_GAUSSIAN, nz=dndz_gaussian)


class BaseTracerComparison:
    def __init__(
        self,
        *,
        tracer: ct.Tracer,
        tracer_pyccl: Any,
        chi: npt.NDArray,
        z: npt.NDArray,
        chi_min: float,
        tracer_label: str,
        window_ylabel: str,
        window_title: str,
        spectrum_ylabel: str,
        limber_integrator: ct.Limber | None = None,
        fftlog_integrator: ct.FFTLog | None = None,
        mellin_integrator: ct.Mellin | None = None,
    ) -> None:
        self.tracer = tracer
        self.tracer_pyccl = tracer_pyccl
        self.chi = np.asarray(chi)
        self.z = np.asarray(z)
        self.chi_min = chi_min
        self.tracer_label = tracer_label
        self.window_ylabel = window_ylabel
        self.window_title = window_title
        self.spectrum_ylabel = spectrum_ylabel
        if limber_integrator is None:
            limber_integrator = ct.Limber(
                n_k=NPOINTS, k_min=float(K[0]), k_max=float(K[-1])
            )
        if fftlog_integrator is None:
            fftlog_integrator = ct.FFTLog(n_chi=NPOINTS, bias=FFTLOG_BIAS)
        if mellin_integrator is None:
            mellin_integrator = ct.Mellin(n_chi=NPOINTS)
        self.limber_integrator = limber_integrator
        self.fftlog_integrator = fftlog_integrator
        self.mellin_integrator = mellin_integrator
        self._window_cache: tuple[npt.NDArray, npt.NDArray] | None = None
        self._cl_cache: dict[str, npt.NDArray] = {}

    def corrtracers_window_transform(
        self, window: npt.NDArray, chi: npt.NDArray
    ) -> npt.NDArray:
        del chi
        return window

    def pyccl_window_transform(
        self, kernel: npt.NDArray, chi: npt.NDArray, z: npt.NDArray
    ) -> npt.NDArray:
        del chi, z
        return kernel

    def build_window_comparison(self) -> tuple[npt.NDArray, npt.NDArray]:
        if self._window_cache is None:
            window_corrtracers = self.corrtracers_window_transform(
                radial_window(
                    self.tracer, next(iter(self.tracer.terms.values())), self.chi
                ),
                self.chi,
            )
            window_pyccl = self.pyccl_window_transform(
                self.tracer_pyccl.get_kernel(self.chi)[0],
                self.chi,
                self.z,
            )
            self._window_cache = (window_corrtracers, window_pyccl)
        return self._window_cache

    def compute_corrtracers_cl(self, *, method: str) -> npt.NDArray:
        if method not in self._cl_cache:
            integrator: ct.Limber | ct.FFTLog | ct.Mellin = self.limber_integrator
            if method == "fftlog":
                integrator = self.fftlog_integrator
            elif method == "mellin":
                integrator = self.mellin_integrator
            elif method != "limber":
                raise ValueError(f"Unknown corrtracers integration method: {method}")
            model = ct.Model(
                {"t": [self.tracer]},
                ELLS,
                cosmology,
                integrator,
                fiducial=FIDUCIAL,
                n_chi=NPOINTS,
            )
            cl = jax.jit(model.cl)(model_params(model))
            self._cl_cache[method] = np.asarray(cl["t[0]", "t[0]"])
        return self._cl_cache[method]

    def compute_pyccl_cl(self, *, non_limber: bool) -> npt.NDArray:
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
        cl_corrtracers_mellin = self.compute_corrtracers_cl(method="mellin")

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
        summarize_comparison(
            f"{self.tracer_label} Mellin C_ell residual summary",
            cl_corrtracers_mellin,
            cl_pyccl_fftlog,
        )

        fig_spectra, axes_spectra = plt.subplots(
            2,
            3,
            figsize=(19, 8),
            sharex="col",
            gridspec_kw={"height_ratios": [2, 1]},
        )

        ax_cl, ax_fftlog, ax_mellin = axes_spectra[0]
        ax_cl_resid, ax_fftlog_resid, ax_mellin_resid = axes_spectra[1]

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

        plot_curves_with_residuals(
            (ax_mellin, ax_mellin_resid),
            ELLS,
            (cl_corrtracers_mellin, cl_pyccl_fftlog),
            ("corrtracers Mellin", "pyccl non-Limber"),
            ylabel=self.spectrum_ylabel,
            residual_ylabel=r"$\Delta C_\ell / C_{\ell, {\rm pyccl}}$",
            xlabel=r"$\ell$",
            title=f"{self.tracer_label} Auto Spectrum (Mellin / non-Limber)",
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
        survey: SimpleNamespace,
        *,
        limber_integrator: ct.Limber | None = None,
        fftlog_integrator: ct.FFTLog | None = None,
        mellin_integrator: ct.Mellin | None = None,
    ) -> None:
        chi = np.asarray(state.chi(survey.z))
        super().__init__(
            tracer=ct.WeakLensing(survey.z, survey.nz),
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
            mellin_integrator=mellin_integrator,
        )

    def corrtracers_window_transform(
        self, window: npt.NDArray, chi: npt.NDArray
    ) -> npt.NDArray:
        return window * chi**2

    def pyccl_window_transform(
        self, kernel: npt.NDArray, chi: npt.NDArray, z: npt.NDArray
    ) -> npt.NDArray:
        del chi
        return convert_lensing_kernel_to_corrtracers_window(kernel, z)


# Example:
# weak_lensing_comparison = WeakLensingComparison(
#     gaussian_survey,
#     fftlog_integrator=ct.FFTLog(n_chi=NPOINTS, bias=0.3),
# )
weak_lensing_comparison = WeakLensingComparison(
    gaussian_survey, fftlog_integrator=fftlog_integrator
)
weak_lensing_comparison.plot_window_functions()
weak_lensing_comparison.plot_angular_cls()
weak_lensing_comparison.plot_angular_cls_method_comparison()

# %% [markdown]
# ## Galaxy clustering
#
# By default we compare pure number counts with constant bias and no RSD or
# magnification: the density radial kernel in `pyccl.NumberCountsTracer` matches
# the `corrtracers` density window directly.
#
# Set `INCLUDE_GC_RSD` and/or `INCLUDE_GC_LENSING_MAGNIFICATION` in the
# configuration cell to add `RSD` and `Magnification` on the `corrtracers`
# side, with matching `has_rsd` and `mag_bias=(z, s(z))` on the `pyccl` side
# (`GC_MAG_BIAS_S`, default 1, controls `s(z)` for magnification).
# When either flag is true, the window figure uses one column per contribution
# (density, optional RSD, optional magnification) because `pyccl` exposes one
# radial kernel per internal tracer (density and RSD share the same \(W(\chi)\)
# with different transfer functions).
#
# The plotted RSD window is \(dN/d\chi\), not v1's `RSD.window`
# (\(dN/d\chi\,(1+z)/H\)); the extra Hubble factor is absorbed in the velocity
# transfer. Magnification panels plot \(\chi^2 W\) times \(5s-2\), matching
# CCL's kernel (the Weyl minus sign lives in the transfer, as in
# `Magnification.ell_prefactor`).
#
# Limber in v1 does not support Bessel-derivative terms, so turning
# `INCLUDE_GC_RSD` on builds the per-contribution window figure and the FFTLog
# spectra, but the Limber \(C_\ell\) panels raise `NotImplementedError`.
# With magnification and/or RSD enabled, **even the FFTLog / non-Limber panel**
# can show a residual: corrtracers uses the tabulated CCL linear $P(k,z=0)$
# and its FFTLog spherical-Bessel integration, while pyccl uses a different
# non-Limber implementation; the printed $C_\ell$ summaries quantify typical
# fractional differences.


# %%
class GalaxyClusteringComparison(BaseTracerComparison):
    def __init__(
        self,
        survey: SimpleNamespace,
        bias: float,
        *,
        include_rsd: bool = False,
        include_lensing_magnification: bool = False,
        limber_integrator: ct.Limber | None = None,
        fftlog_integrator: ct.FFTLog | None = None,
        mellin_integrator: ct.Mellin | None = None,
    ) -> None:
        chi = np.asarray(state.chi(survey.z))
        terms: dict[str, ct.Term] = {"density": ct.Density()}
        if include_rsd:
            terms["rsd"] = ct.RSD()
        if include_lensing_magnification:
            terms["magnification"] = ct.Magnification(GC_MAG_BIAS_S)

        mag_bias_arg = None
        if include_lensing_magnification:
            mag_bias_arg = (
                survey.z,
                np.full_like(survey.z, GC_MAG_BIAS_S, dtype=float),
            )

        tracer_label = "Galaxy Clustering"
        if include_rsd:
            tracer_label += " (+RSD)"
        if include_lensing_magnification:
            tracer_label += " (+mag)"

        window_title = "Galaxy-Clustering Window Function"
        if include_rsd or include_lensing_magnification:
            window_title += " (per contribution)"

        super().__init__(
            tracer=ct.NumberCounts(survey.z, survey.nz, terms, ct.bias.Linear(bias)),
            tracer_pyccl=ccl.NumberCountsTracer(
                pyccl_cosmology,
                dndz=(survey.z, survey.nz),
                bias=(survey.z, np.full_like(survey.z, bias, dtype=float)),
                mag_bias=mag_bias_arg,
                has_rsd=include_rsd,
                n_samples=NPOINTS,
            ),
            chi=chi,
            z=survey.z,
            chi_min=float(chi[1]),
            tracer_label=tracer_label,
            window_ylabel=r"$W^\mathrm{g}(\chi)$",
            window_title=window_title,
            spectrum_ylabel=r"$C_\ell^{gg}$",
            limber_integrator=limber_integrator,
            fftlog_integrator=fftlog_integrator,
            mellin_integrator=mellin_integrator,
        )
        self.include_rsd = include_rsd
        self.include_lensing_magnification = include_lensing_magnification

    def plot_window_functions(self) -> None:
        if not (self.include_rsd or self.include_lensing_magnification):
            super().plot_window_functions()
            return

        terms_list = list(self.tracer.terms.values())
        w_pyccl = np.atleast_2d(self.tracer_pyccl.get_kernel(self.chi))
        id_density = 0
        id_rsd = 1 if self.include_rsd else None
        id_mag = w_pyccl.shape[0] - 1 if self.include_lensing_magnification else None

        n_panels = len(terms_list)
        fig_window, axes_grid = plt.subplots(
            2,
            n_panels,
            figsize=(max(8.0, 4.0 * n_panels), 7.0),
            sharex="col",
            gridspec_kw={"height_ratios": [2, 1]},
        )

        z_chi = np.asarray(state.z_of_chi(self.chi))
        a_chi = 1.0 / (1.0 + z_chi)
        f_pyccl = np.asarray(pyccl_cosmology.growth_rate(a_chi))
        p = self.tracer.default_params()

        for col, term in enumerate(terms_list):
            ax_main = axes_grid[0, col]
            ax_resid = axes_grid[1, col]
            if isinstance(term, ct.Density):
                w_corr = radial_window(self.tracer, term, self.chi, p)
                w_ref = w_pyccl[id_density]
                panel_title = f"{self.tracer_label}: density"
            elif isinstance(term, ct.RSD):
                if id_rsd is None:
                    raise RuntimeError("RSD term present but include_rsd is false")
                chi_j = jnp.asarray(self.chi)
                z = state.z_of_chi(chi_j)
                w_corr = np.asarray(self.tracer.selection(chi_j, z, state))
                w_ref = w_pyccl[id_rsd] * f_pyccl
                panel_title = f"{self.tracer_label}: RSD"
            elif isinstance(term, ct.Magnification):
                if id_mag is None:
                    raise RuntimeError(
                        "Magnification term present but magnification not enabled"
                    )
                w_corr = (
                    (5.0 * GC_MAG_BIAS_S - 2.0)
                    * radial_window(self.tracer, term, self.chi, p)
                    * self.chi**2
                )
                w_ref = convert_lensing_kernel_to_corrtracers_window(
                    w_pyccl[id_mag],
                    self.z,
                )
                panel_title = f"{self.tracer_label}: magnification"
            else:
                raise TypeError(f"Unsupported term type: {type(term).__name__}")

            summarize_comparison(
                f"{panel_title} window residual summary",
                w_corr,
                w_ref,
            )
            plot_curves_with_residuals(
                (ax_main, ax_resid),
                self.chi,
                (w_corr, w_ref),
                ("corrtracers", "pyccl"),
                ylabel=self.window_ylabel,
                residual_ylabel=r"$\Delta W / W_{\rm pyccl}$",
                xlabel=r"$\chi\ [{\rm Mpc}]$",
                title=panel_title,
                styles=(CORRTRACERS_STYLE, PYCCL_STYLE),
            )

        fig_window.suptitle(self.window_title, y=1.02)
        fig_window.tight_layout()


galaxy_clustering_comparison = GalaxyClusteringComparison(
    gaussian_survey,
    UNIT_BIAS,
    include_rsd=INCLUDE_GC_RSD,
    include_lensing_magnification=INCLUDE_GC_LENSING_MAGNIFICATION,
)
galaxy_clustering_comparison.plot_window_functions()
galaxy_clustering_comparison.plot_angular_cls()
galaxy_clustering_comparison.plot_angular_cls_method_comparison()


# %% [markdown]
# ## CMB lensing
#
# As for weak lensing, we compare the rescaled quantity
# $\chi^2 W^\kappa(\chi)$ after converting the `pyccl` kernel into the
# `corrtracers` Weyl-potential convention. The source plane is the Hu &
# Sugiyama (1996) last-scattering redshift used by `CMBLensing` (`Z_STAR`).


# %%
class CMBLensingComparison(BaseTracerComparison):
    def __init__(
        self,
        z: npt.NDArray,
        *,
        limber_integrator: ct.Limber | None = None,
        fftlog_integrator: ct.FFTLog | None = None,
        mellin_integrator: ct.Mellin | None = None,
    ) -> None:
        chi = np.asarray(state.chi(z))
        super().__init__(
            tracer=ct.CMBLensing(),
            tracer_pyccl=ccl.CMBLensingTracer(
                pyccl_cosmology,
                z_source=Z_STAR,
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
            mellin_integrator=mellin_integrator,
        )

    def corrtracers_window_transform(
        self, window: npt.NDArray, chi: npt.NDArray
    ) -> npt.NDArray:
        return window * chi**2

    def pyccl_window_transform(
        self, kernel: npt.NDArray, chi: npt.NDArray, z: npt.NDArray
    ) -> npt.NDArray:
        del chi
        return convert_lensing_kernel_to_corrtracers_window(kernel, z)


cmb_lensing_comparison = CMBLensingComparison(
    Z_CMB, fftlog_integrator=fftlog_integrator
)
cmb_lensing_comparison.plot_window_functions()
cmb_lensing_comparison.plot_angular_cls()
cmb_lensing_comparison.plot_angular_cls_method_comparison()

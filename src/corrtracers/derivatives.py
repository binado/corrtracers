"""Numerical derivatives of angular power spectra for Fisher matrix calculation."""

from __future__ import annotations

import gc
import logging
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager
from typing import Literal, Sequence

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from corrtracers.correlations import (
    AngularClIntegrator,
    add_noise_to_cl_matrix,
    assemble_cl_matrix_from_kernel_pairs,
    kernel_amplitudes,
)
from corrtracers.cosmology.base import BaseCosmology
from corrtracers.kernel import Kernel
from corrtracers.observables import Observable
from corrtracers.params import Parameter

logger = logging.getLogger(__name__)


@njit(cache=True, parallel=True, fastmath=False)
def assemble_dcl_matrix_from_kernel_pairs(
    pair_cl_base: npt.NDArray[np.floating],
    kernel_to_obs: npt.NDArray[np.integer],
    obs_prefactor: npt.NDArray[np.floating],
    kernel_amplitude: npt.NDArray[np.floating],
    dkernel_amplitude: npt.NDArray[np.floating],
    out: npt.NDArray[np.floating],
) -> None:
    """Assemble tracer-parameter derivatives from kernel-pair base spectra."""
    n_param = dkernel_amplitude.shape[0]
    n_kernel = kernel_to_obs.shape[0]
    n_ell = out.shape[0]

    for ell_idx in prange(n_ell):  # type: ignore[misc]
        out[ell_idx] = 0.0

        for param_idx in range(n_param):
            for ka in range(n_kernel):
                oi = int(kernel_to_obs[ka])
                dka = dkernel_amplitude[param_idx, ka]
                for kb in range(ka, n_kernel):
                    oj = int(kernel_to_obs[kb])
                    dkb = dkernel_amplitude[param_idx, kb]
                    if dka == 0.0 and dkb == 0.0:
                        continue

                    pref = obs_prefactor[ell_idx, oi] * obs_prefactor[ell_idx, oj]
                    # Upper-triangle kernel iteration needs a factor of 2 for
                    # off-diagonal kernel pairs that contribute to the same
                    # observable auto-spectrum.
                    symmetry = 2.0 if (oi == oj and ka != kb) else 1.0
                    val = (
                        pair_cl_base[ell_idx, ka, kb]
                        * (dka * kernel_amplitude[kb] + kernel_amplitude[ka] * dkb)
                        * pref
                        * symmetry
                    )
                    out[ell_idx, param_idx, oi, oj] += val
                    if oi != oj:
                        out[ell_idx, param_idx, oj, oi] += val


def _compute_step(parameter: Parameter, delta: float, relative: bool) -> float:
    """Compute finite difference step size for a parameter."""
    fiducial_value = parameter.value

    if relative and fiducial_value != 0:
        return fiducial_value * delta

    if relative and fiducial_value == 0:
        logger.warning(
            f"Parameter '{parameter.name}' has fiducial value 0. "
            f"Using absolute step size {delta} instead of relative."
        )
    return delta


def _release_cosmology_cached_results(cosmology: BaseCosmology) -> None:
    clear_cached_results = getattr(cosmology, "clear_cached_results", None)
    if callable(clear_cached_results):
        clear_cached_results()
        gc.collect()


def _validate_parameter_observable_map(
    parameters: Sequence[Parameter], observables: Sequence[Observable]
) -> dict[str, set[int]]:
    """Build parameter -> observable map and validate same-name compatibility."""
    representative: dict[str, Parameter] = {}
    param_to_observable: dict[str, set[int]] = {}

    for obs_idx, obs in enumerate(observables):
        for kernel in obs.kernels:
            for kernel_param in kernel.parameters:
                known = representative.get(kernel_param.name)
                if known is None:
                    representative[kernel_param.name] = kernel_param
                elif not known.is_compatible_with(kernel_param):
                    raise ValueError(
                        f"Incompatible definitions for parameter '{kernel_param.name}' "
                        f"between kernels (observable index {obs_idx})."
                    )

                param_to_observable.setdefault(kernel_param.name, set()).add(obs_idx)

    supported = sorted(param_to_observable)

    for param in parameters:
        if param.is_cosmological_parameter:
            continue

        if param.name not in param_to_observable:
            raise ValueError(
                f"Parameter '{param.name}' is not supported by any observable kernel. "
                f"Supported tracer parameters: {supported}"
            )

        known = representative[param.name]
        if not param.is_compatible_with(known):
            raise ValueError(
                f"Parameter '{param.name}' is incompatible with kernel definition "
                f"(type/bounds/finite-differencing settings do not match)."
            )

    return param_to_observable


def _build_amplitude_matrices(
    kernels: Sequence[Kernel],
    tracer_param_names: Sequence[str],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build kernel amplitudes and d(amplitude)/d(parameter) matrix."""
    n_kernel = len(kernels)
    n_param = len(tracer_param_names)

    amplitudes = np.ones(n_kernel, dtype=np.float64)
    d_amplitudes = np.zeros((n_param, n_kernel), dtype=np.float64)
    param_to_row = {name: idx for idx, name in enumerate(tracer_param_names)}
    requested = set(tracer_param_names)

    for kernel_idx, kernel in enumerate(kernels):
        amplitude = kernel.amplitude()
        gradients = kernel.amplitude_gradients()
        amplitudes[kernel_idx] = amplitude

        kernel_param_names = {param.name for param in kernel.parameters}
        missing_supported = (kernel_param_names & requested) - set(gradients)
        if missing_supported:
            raise NotImplementedError(
                f"Kernel '{type(kernel).__name__}' includes tracer parameter(s) "
                f"{sorted(missing_supported)} but has no amplitude model in "
                "angular_cl_derivatives()."
            )

        for param_name, grad in gradients.items():
            row = param_to_row.get(param_name)
            if row is not None:
                d_amplitudes[row, kernel_idx] = grad

    return amplitudes, d_amplitudes


def _kernel_parameters_by_name(kernels: Sequence[Kernel]) -> dict[str, list[Parameter]]:
    """Collect kernel-owned parameters by name, preserving one entry per object."""
    parameters_by_name: dict[str, list[Parameter]] = {}
    seen: set[int] = set()
    for kernel in kernels:
        for param in kernel.parameters:
            param_id = id(param)
            if param_id in seen:
                continue
            seen.add(param_id)
            parameters_by_name.setdefault(param.name, []).append(param)
    return parameters_by_name


@contextmanager
def _temporary_parameter_values(
    parameters: Sequence[Parameter], value: float
) -> Iterator[None]:
    """Temporarily assign the same value to parameters and restore on exit."""
    originals = [(param, param.value) for param in parameters]
    try:
        for param, _ in originals:
            param.value = float(value)
        yield
    finally:
        for param, original in originals:
            param.value = original


def _angular_cl_matrix_with_current_amplitudes(
    integrator: AngularClIntegrator,
    *,
    include_noise: bool,
) -> npt.NDArray[np.float64]:
    """Compute C_ell using current kernel amplitudes without cached amplitudes."""
    source_term_pairs = integrator.kernel_source_term_pairs
    amplitudes = kernel_amplitudes(integrator.kernels)
    ell_prefactors = integrator.observable_ell_prefactors()
    n_ells = integrator.ells.shape[0]
    n_obs = len(integrator.observables)
    out = np.empty((n_ells, n_obs, n_obs), dtype=np.float64)
    assemble_cl_matrix_from_kernel_pairs(
        source_term_pairs,
        integrator.kernel_to_observable_mapping,
        ell_prefactors,
        amplitudes,
        out,
    )

    if include_noise:
        noise = integrator.observable_noise_spectra()
        add_noise_to_cl_matrix(out, noise)
    return out


def _assemble_tracer_derivatives_from_pairs(
    integrator: AngularClIntegrator,
    amplitudes: npt.NDArray[np.float64],
    d_amplitudes: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    n_param = d_amplitudes.shape[0]
    n_obs = len(integrator.observables)
    n_ell = integrator.ells.size

    derivatives = np.empty((n_ell, n_param, n_obs, n_obs), dtype=np.float64)
    assemble_dcl_matrix_from_kernel_pairs(
        integrator.kernel_source_term_pairs,
        integrator.kernel_to_observable_mapping,
        integrator.observable_ell_prefactors(),
        amplitudes,
        d_amplitudes,
        derivatives,
    )
    return np.swapaxes(derivatives, 0, 1)


def angular_cl_derivatives(
    parameters: Sequence[Parameter],
    *,
    integrator: AngularClIntegrator,
    delta: float = 1e-3,
    relative: bool = True,
    include_noise: bool = True,
    tracer_derivative_method: Literal["analytic", "finite_difference"] = "analytic",
    cosmology_context: (
        Callable[[str, float], AbstractContextManager[BaseCosmology]] | None
    ) = None,
) -> tuple[list[str], npt.NDArray[np.float64]]:
    """Compute derivatives of C_ell matrix with respect to input parameters.

    Tracer parameters are assembled analytically from the fiducial kernel-pair base
    matrix by default, or finite-differenced by temporarily changing kernel-owned
    scalar amplitudes. Cosmological parameters are finite-differenced by reusing
    the same integrator instance with ``set_cosmology(...)`` + cache clears.
    """
    if not parameters:
        raise ValueError("At least one parameter required for derivative computation.")

    if tracer_derivative_method not in {"analytic", "finite_difference"}:
        raise ValueError(
            "tracer_derivative_method must be 'analytic' or 'finite_difference'."
        )

    names = [param.name for param in parameters]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate parameter names are not allowed.")

    _validate_parameter_observable_map(parameters, integrator.observables)

    tracer_param_names: list[str] = []
    for param in parameters:
        if not param.is_cosmological_parameter:
            tracer_param_names.append(param.name)
    tracer_param_names = list(dict.fromkeys(tracer_param_names))

    tracer_derivatives: npt.NDArray[np.float64] | None = None
    tracer_name_to_idx: dict[str, int] = {}
    tracer_parameters_by_name: dict[str, list[Parameter]] = {}
    if tracer_param_names:
        tracer_name_to_idx = {name: idx for idx, name in enumerate(tracer_param_names)}
        if tracer_derivative_method == "analytic":
            amplitudes, d_amplitudes = _build_amplitude_matrices(
                integrator.kernels, tracer_param_names
            )
            tracer_derivatives = _assemble_tracer_derivatives_from_pairs(
                integrator,
                amplitudes,
                d_amplitudes,
            )
        else:
            tracer_parameters_by_name = _kernel_parameters_by_name(integrator.kernels)

    fiducial_cosmology = integrator.cosmology
    derivatives_list: list[npt.NDArray[np.float64]] = []

    try:
        for param in parameters:
            if not param.is_cosmological_parameter:
                if tracer_derivative_method == "analytic":
                    if tracer_derivatives is None:
                        raise RuntimeError("Tracer derivatives were not initialized.")
                    derivatives_list.append(
                        tracer_derivatives[tracer_name_to_idx[param.name]]
                    )
                    continue

                step = _compute_step(
                    param,
                    param.finite_differencing_step,
                    param.finite_differencing_is_relative,
                )
                fiducial = param.value
                matching_parameters = tracer_parameters_by_name[param.name]
                with _temporary_parameter_values(matching_parameters, fiducial + step):
                    cl_plus = _angular_cl_matrix_with_current_amplitudes(
                        integrator,
                        include_noise=include_noise,
                    )
                with _temporary_parameter_values(matching_parameters, fiducial - step):
                    cl_minus = _angular_cl_matrix_with_current_amplitudes(
                        integrator,
                        include_noise=include_noise,
                    )

                derivatives_list.append((cl_plus - cl_minus) / (2.0 * step))
                continue

            if cosmology_context is None:
                raise ValueError(
                    "Cosmological derivatives require cosmology_context in "
                    "angular_cl_derivatives()."
                )

            step = _compute_step(param, delta, relative)
            fiducial = param.value

            _release_cosmology_cached_results(integrator.cosmology)
            with cosmology_context(param.name, fiducial + step) as cosmology_plus:
                integrator.set_cosmology(cosmology_plus, clear_cache=True)
                cl_plus = np.asarray(
                    integrator.angular_cl_matrix(include_noise=include_noise),
                    dtype=np.float64,
                )

            integrator.clear()
            _release_cosmology_cached_results(cosmology_plus)
            with cosmology_context(param.name, fiducial - step) as cosmology_minus:
                integrator.set_cosmology(cosmology_minus, clear_cache=True)
                cl_minus = np.asarray(
                    integrator.angular_cl_matrix(include_noise=include_noise),
                    dtype=np.float64,
                )

            integrator.clear()
            _release_cosmology_cached_results(cosmology_minus)
            # Restore the fiducial cosmology so any subsequent tracer
            # finite-difference derivative reuses fiducial source-term pairs
            # rather than the minus-shifted cosmology left on the integrator.
            integrator.set_cosmology(fiducial_cosmology, clear_cache=True)

            derivatives_list.append((cl_plus - cl_minus) / (2.0 * step))
    finally:
        integrator.set_cosmology(fiducial_cosmology, clear_cache=True)

    return names, np.stack(derivatives_list, axis=0)

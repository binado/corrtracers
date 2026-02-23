"""Numerical derivatives of angular power spectra for Fisher matrix calculation."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import numpy.typing as npt

from corrtracers.constants import SPHERICAL_COLLAPSE_THRESHOLD
from corrtracers.core import (
    assemble_cl_matrix_from_kernel_pairs,
    assemble_dcl_matrix_from_kernel_pairs,
    add_noise_to_cl_matrix,
)
from corrtracers.cosmology.base import BaseCosmology
from corrtracers.kernel import DensityKernel, DensityPNGKernel, Kernel
from corrtracers.observables import Observable
from corrtracers.params import Parameter

logger = logging.getLogger(__name__)

FOUR_PI = 4.0 * np.pi


@dataclass(frozen=True)
class _KernelRegistry:
    kernels: tuple[Kernel, ...]
    kernel_z: tuple[npt.NDArray[np.float64], ...]
    kernel_to_obs: npt.NDArray[np.int32]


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


def _build_kernel_registry(observables: Sequence[Observable]) -> _KernelRegistry:
    kernels: list[Kernel] = []
    kernel_z: list[npt.NDArray[np.float64]] = []
    kernel_to_obs: list[int] = []

    for obs_idx, obs in enumerate(observables):
        for kernel in obs.kernels:
            kernels.append(kernel)
            kernel_to_obs.append(obs_idx)
            z = np.asarray(obs._get_kernel_z(kernel), dtype=np.float64)
            kernel_z.append(z)

    if not kernels:
        raise ValueError("No kernels found in observables.")

    return _KernelRegistry(
        kernels=tuple(kernels),
        kernel_z=tuple(kernel_z),
        kernel_to_obs=np.asarray(kernel_to_obs, dtype=np.int32),
    )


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


def _kernel_model_amplitude_and_gradients(
    kernel: Kernel,
) -> tuple[float, dict[str, float]]:
    """Return fiducial amplitude and parameter derivatives for supported kernels."""
    if isinstance(kernel, DensityPNGKernel):
        fnl_name = kernel.f_NL.name
        if kernel.bphi is None:
            bphi_eff = (
                2.0 * (kernel.bias.value - kernel.p) * SPHERICAL_COLLAPSE_THRESHOLD
            )
            amplitude = kernel.f_NL.value * bphi_eff
            gradients = {
                fnl_name: bphi_eff,
                kernel.bias.name: 2.0
                * SPHERICAL_COLLAPSE_THRESHOLD
                * kernel.f_NL.value,
            }
        else:
            amplitude = kernel.f_NL.value * kernel.bphi.value
            gradients = {
                fnl_name: kernel.bphi.value,
                kernel.bphi.name: kernel.f_NL.value,
            }
        return float(amplitude), gradients

    if isinstance(kernel, DensityKernel):
        return float(kernel.bias.value), {kernel.bias.name: 1.0}

    return 1.0, {}


def _compute_kernel_base_fftlog(
    kernel: Kernel,
    z: npt.NDArray[np.float64],
    cosmology: BaseCosmology,
    ells: npt.NDArray[np.float64],
    k: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute a parameter-free base kernel for FFTLog integration."""
    assignments: dict[Parameter, float] = {}

    if isinstance(kernel, DensityPNGKernel):
        if kernel.bphi is None:
            unit_bias = kernel.p + 0.5 / SPHERICAL_COLLAPSE_THRESHOLD
            assignments[kernel.bias] = unit_bias
            assignments[kernel.f_NL] = 1.0
        else:
            assignments[kernel.f_NL] = 1.0
            assignments[kernel.bphi] = 1.0
    elif isinstance(kernel, DensityKernel):
        assignments[kernel.bias] = 1.0

    with ExitStack() as stack:
        for param, value in assignments.items():
            stack.enter_context(param.with_value(value))
        kernel.compute_kernel(ells=ells, cosmology=cosmology, z=z)
        return np.asarray(kernel.kernel(k, ells), dtype=np.float64)


def _compute_kernel_pair_base_cls_fftlog(
    registry: _KernelRegistry,
    cosmology: BaseCosmology,
    ells: npt.NDArray[np.float64],
    k: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Compute kernel-pair C_ell base spectra without tracer amplitudes."""
    base_kernels: list[npt.NDArray[np.float64]] = []
    for kernel, z in zip(registry.kernels, registry.kernel_z, strict=True):
        base_kernels.append(_compute_kernel_base_fftlog(kernel, z, cosmology, ells, k))

    n_ell = ells.size
    n_kernel = len(registry.kernels)
    pair_cl_base = np.empty((n_ell, n_kernel, n_kernel), dtype=np.float64)

    pk = np.asarray(cosmology.primordial_power_spectrum(k), dtype=np.float64)
    logk = np.log(k)

    for ki in range(n_kernel):
        for kj in range(ki, n_kernel):
            integrand = base_kernels[ki] * base_kernels[kj] * pk[None, :]
            cl_ell = FOUR_PI * np.trapezoid(integrand, x=logk, axis=-1)
            pair_cl_base[:, ki, kj] = cl_ell
            if ki != kj:
                pair_cl_base[:, kj, ki] = cl_ell

    return pair_cl_base


def _build_amplitude_matrices(
    registry: _KernelRegistry,
    tracer_param_names: Sequence[str],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Build kernel amplitudes and d(amplitude)/d(parameter) matrix."""
    n_kernel = len(registry.kernels)
    n_param = len(tracer_param_names)

    amplitudes = np.ones(n_kernel, dtype=np.float64)
    d_amplitudes = np.zeros((n_param, n_kernel), dtype=np.float64)
    param_to_row = {name: idx for idx, name in enumerate(tracer_param_names)}
    requested = set(tracer_param_names)

    for kernel_idx, kernel in enumerate(registry.kernels):
        amplitude, gradients = _kernel_model_amplitude_and_gradients(kernel)
        amplitudes[kernel_idx] = amplitude

        kernel_param_names = {param.name for param in kernel.parameters}
        missing_supported = (kernel_param_names & requested) - set(gradients)
        if missing_supported:
            raise NotImplementedError(
                f"Kernel '{type(kernel).__name__}' includes tracer parameter(s) "
                f"{sorted(missing_supported)} but has no amplitude model in "
                "compute_cl_derivatives()."
            )

        for param_name, grad in gradients.items():
            row = param_to_row.get(param_name)
            if row is not None:
                d_amplitudes[row, kernel_idx] = grad

    return amplitudes, d_amplitudes


def _assemble_cl_matrix_from_pairs(
    pair_cl_base: npt.NDArray[np.float64],
    registry: _KernelRegistry,
    observables: Sequence[Observable],
    cosmology: BaseCosmology,
    ells: npt.NDArray[np.float64],
    amplitudes: npt.NDArray[np.float64],
    include_noise: bool,
) -> npt.NDArray[np.float64]:
    n_obs = len(observables)
    cl_matrix = np.empty((ells.size, n_obs, n_obs), dtype=np.float64)
    obs_prefactor = np.stack(
        [np.asarray(obs.ell_prefactor(ells), dtype=np.float64) for obs in observables],
        axis=1,
    )

    assemble_cl_matrix_from_kernel_pairs(
        pair_cl_base,
        registry.kernel_to_obs,
        obs_prefactor,
        amplitudes,
        cl_matrix,
    )

    # Add noise
    noise = np.stack(
        [obs.noise_spectrum(ells, cosmology) for obs in observables], axis=-1
    )  # (n_ell, n_obs)

    add_noise_to_cl_matrix(cl_matrix, noise)

    return cl_matrix


def _assemble_tracer_derivatives_from_pairs(
    pair_cl_base: npt.NDArray[np.float64],
    registry: _KernelRegistry,
    observables: Sequence[Observable],
    ells: npt.NDArray[np.float64],
    amplitudes: npt.NDArray[np.float64],
    d_amplitudes: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    n_param = d_amplitudes.shape[0]
    n_obs = len(observables)
    derivatives = np.empty((n_param, ells.size, n_obs, n_obs), dtype=np.float64)
    obs_prefactor = np.stack(
        [np.asarray(obs.ell_prefactor(ells), dtype=np.float64) for obs in observables],
        axis=1,
    )

    assemble_dcl_matrix_from_kernel_pairs(
        pair_cl_base,
        registry.kernel_to_obs,
        obs_prefactor,
        amplitudes,
        d_amplitudes,
        derivatives,
    )
    return derivatives


def compute_cl_matrix(
    observables: Sequence[Observable],
    ells: npt.NDArray,
    k: npt.NDArray,
    include_noise: bool = True,
    *,
    cosmology: BaseCosmology | None = None,
) -> npt.NDArray:
    """Compute the C_ell matrix at each multipole using kernel-pair assembly."""
    if not observables:
        raise ValueError("At least one observable required.")
    if cosmology is None:
        cosmology = getattr(observables[0], "cosmology", None)
    if cosmology is None:
        raise ValueError("cosmology must be provided to compute_cl_matrix().")

    ells_arr = np.asarray(ells, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)
    registry = _build_kernel_registry(observables)
    pair_cl_base = _compute_kernel_pair_base_cls_fftlog(
        registry, cosmology, ells_arr, k_arr
    )
    amplitudes, _ = _build_amplitude_matrices(registry, tracer_param_names=())
    return _assemble_cl_matrix_from_pairs(
        pair_cl_base,
        registry,
        observables,
        cosmology,
        ells_arr,
        amplitudes,
        include_noise,
    )


def compute_cl_derivatives(
    parameters: list[Parameter],
    observables: Sequence[Observable] | None = None,
    cosmology: BaseCosmology | None = None,
    ells: npt.NDArray | None = None,
    k: npt.NDArray | None = None,
    *,
    cl_evaluator: Callable[[str, float], npt.NDArray] | None = None,
    delta: float = 1e-3,
    relative: bool = True,
    include_noise: bool = True,
) -> tuple[list[str], npt.NDArray]:
    """Compute derivatives of C_ell matrix with respect to input parameters.

    Two modes are supported:

    1. ``cl_evaluator`` mode (backward compatible): central finite differences for
       all parameters via an external evaluator function.
    2. observable mode: tracer parameters (bias/f_NL) are assembled analytically
       from kernel-pair base spectra, while cosmological parameters are finite-
       differenced via ``cl_evaluator``.
    """
    if not parameters:
        raise ValueError("At least one parameter required for derivative computation.")

    names = [param.name for param in parameters]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate parameter names are not allowed.")

    if observables is None:
        if cl_evaluator is None:
            raise ValueError(
                "Either observables+cosmology+ells+k or cl_evaluator must be provided."
            )
        derivatives_list: list[npt.NDArray[np.float64]] = []
        for param in parameters:
            step = _compute_step(param, delta, relative)
            fiducial = param.value
            cl_plus = np.asarray(
                cl_evaluator(param.name, fiducial + step), dtype=np.float64
            )
            cl_minus = np.asarray(
                cl_evaluator(param.name, fiducial - step), dtype=np.float64
            )
            derivatives_list.append((cl_plus - cl_minus) / (2.0 * step))
        return names, np.stack(derivatives_list, axis=0)

    if cosmology is None or ells is None or k is None:
        raise ValueError("observables mode requires cosmology, ells, and k arguments.")

    ells_arr = np.asarray(ells, dtype=np.float64)
    k_arr = np.asarray(k, dtype=np.float64)

    _validate_parameter_observable_map(parameters, observables)
    registry = _build_kernel_registry(observables)
    pair_cl_base = _compute_kernel_pair_base_cls_fftlog(
        registry, cosmology, ells_arr, k_arr
    )

    tracer_param_names: list[str] = []
    for param in parameters:
        if not param.is_cosmological_parameter:
            tracer_param_names.append(param.name)
    tracer_param_names = list(dict.fromkeys(tracer_param_names))

    amplitudes, d_amplitudes = _build_amplitude_matrices(registry, tracer_param_names)
    tracer_derivatives = _assemble_tracer_derivatives_from_pairs(
        pair_cl_base,
        registry,
        observables,
        ells_arr,
        amplitudes,
        d_amplitudes,
    )
    tracer_name_to_idx = {name: idx for idx, name in enumerate(tracer_param_names)}

    derivatives_list = []
    for param in parameters:
        if not param.is_cosmological_parameter:
            derivatives_list.append(tracer_derivatives[tracer_name_to_idx[param.name]])
            continue

        if cl_evaluator is None:
            raise ValueError(
                "Cosmological derivatives require cl_evaluator in observable mode."
            )

        step = _compute_step(param, delta, relative)
        fiducial = param.value
        cl_plus = np.asarray(
            cl_evaluator(param.name, fiducial + step), dtype=np.float64
        )
        cl_minus = np.asarray(
            cl_evaluator(param.name, fiducial - step), dtype=np.float64
        )
        derivatives_list.append((cl_plus - cl_minus) / (2.0 * step))

    derivatives = np.stack(derivatives_list, axis=0)

    # Materialize fiducial C_ell through the same kernel-pair cache path when requested.
    # This keeps computation flow explicit for callers that rely on side effects/logging.
    _ = _assemble_cl_matrix_from_pairs(
        pair_cl_base,
        registry,
        observables,
        cosmology,
        ells_arr,
        amplitudes,
        include_noise,
    )

    return names, derivatives

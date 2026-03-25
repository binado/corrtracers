from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Protocol, Sequence

import fftloggin.grids
import fftloggin.kernels
import numpy as np
import numpy.typing as npt
from fftloggin import FFTLog

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.utils import batch_interp, decompose_separable_batched_low_rank

if TYPE_CHECKING:
    from corrtracers.kernel import Kernel


class SourceTermIntegrator(Protocol):
    def __call__(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> npt.NDArray: ...


class LimberSourceTermIntegrator:
    def __call__(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> npt.NDArray:
        n_kernels = len(kernels)

        n_ells = ells.shape[0]
        n_k = k.shape[0]
        sources = np.empty((n_kernels, n_ells, n_k), dtype=np.float64)
        transfer_cache: dict[TransferFunction, npt.NDArray] = {}

        # Native Limber mapping is chi(ell, k) = (ell + 0.5) / k
        chi = (ells[:, None] + 0.5) / k[::-1]  # (n_ell, n_k)
        z = cosmology.redshift_at_comoving_radial_distance(chi)

        # pre-compute limber integrands for all observables and store in sources array
        for ik, kernel in enumerate(kernels):
            # Cache misses will happen at most once per unique transfer function type
            if kernel.transfer_function_type not in transfer_cache:
                transfer_cache[kernel.transfer_function_type] = (
                    cosmology.transfer_function(
                        k[::-1], z, kernel.transfer_function_type
                    )
                )
            sources[ik] = np.nan_to_num(
                kernel.ell_prefactor(ells)[:, None]
                * kernel.window_function(cosmology, chi)
                * kernel.transfer_k_prefactor(k[::-1])[None, :]
                * transfer_cache[kernel.transfer_function_type]
            )

        # Reshape sources to (n_ells, n_kernels, n_k)
        sources = np.swapaxes(sources, 0, 1)  # (n_ells, n_kernels, n_k)

        return sources[..., ::-1]  # Reverse k axis back to ascending order


class FFTLogSourceTermIntegrator:
    def __init__(
        self,
        chi_max: float = 1e5,
        chi_min: float | None = None,
        bias: float = 0.0,
        lowring: bool = True,
        padding_factor: int = 2,
        transfer_n_modes: int = 3,
    ):
        self.chi_max = chi_max
        self._chi_min = chi_min
        self.bias = bias
        self.lowring = lowring
        self.padding_factor = padding_factor
        self.transfer_n_modes = max(1, int(transfer_n_modes))

    def _infer_chi_bounds(
        self, kernels: Sequence[Kernel], cosmology: BaseCosmology
    ) -> tuple[float, float]:
        """Infer physically relevant chi bounds from kernel redshift support."""
        z_floor = 1e-3  # Keep away from chi -> 0 singular behavior in lensing kernels.
        z_min_candidates: list[float] = []
        z_max_candidates: list[float] = []

        for kernel in kernels:
            z_grid = getattr(kernel, "z", None)
            if z_grid is not None:
                z_array = np.asarray(z_grid, dtype=np.float64)
                z_array = z_array[np.isfinite(z_array)]
                if z_array.size > 0:
                    z_min_candidates.append(float(np.min(z_array)))
                    z_max_candidates.append(float(np.max(z_array)))

            z_star = getattr(kernel, "z_star", None)
            if z_star is not None and np.isfinite(float(z_star)):
                z_max_candidates.append(float(z_star))

        z_min = max(min(z_min_candidates), z_floor) if z_min_candidates else z_floor
        chi_min = (
            self._chi_min
            if self._chi_min is not None
            else float(cosmology.comoving_radial_distance(z_min))
        )

        if z_max_candidates:
            z_max = max(z_max_candidates)
            chi_max_kernel = float(cosmology.comoving_radial_distance(z_max))
            chi_max = min(self.chi_max, chi_max_kernel)
        else:
            chi_max = self.chi_max

        if chi_max <= chi_min:
            chi_max = chi_min * 10.0

        return chi_min, chi_max

    def _prepare_kernel(
        self, kernels: Sequence[Kernel], ells: npt.NDArray
    ) -> fftloggin.kernels.CombinedKernel:
        ells_reshaped = ells.reshape(1, -1, 1)
        fftlog_kernels: list[fftloggin.kernels.SphericalBesselJKernel] = []
        for kernel in kernels:
            fftlog_kernel = fftloggin.kernels.SphericalBesselJKernel(ells_reshaped)
            if kernel.derivative_order > 0:
                fftlog_kernel = fftlog_kernel.derive(kernel.derivative_order)
            if kernel.fftlog_shift != 0:
                fftlog_kernel = fftlog_kernel.shift(kernel.fftlog_shift)
            fftlog_kernels.append(fftlog_kernel)

        return fftloggin.kernels.CombinedKernel(fftlog_kernels)

    def _prepare_fftlog(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> tuple[FFTLog, fftloggin.grids.Grid, npt.NDArray, npt.NDArray[np.bool_]]:
        fftlog_kernel = self._prepare_kernel(kernels, ells)
        ells_batched = ells.reshape(1, -1, 1)
        # centralize kr around the peak of the Bessel function, kr = ell + 1/2
        kr = ells_batched + 0.5
        nk = k.shape[0]
        n_chi = self.padding_factor * nk
        chi_min, chi_max = self._infer_chi_bounds(kernels, cosmology)
        # Build 1D log-spaced chi array centered on sqrt(chi_min * chi_max)
        dlog = np.log(chi_max / chi_min) / (nk - 1)
        chi_center = np.sqrt(chi_min * chi_max)
        _i = np.arange(n_chi)
        _ic = (n_chi - 1) / 2
        chi_1d = chi_center * np.exp((_i - _ic) * dlog)
        dlog_chi = np.log(chi_1d[-1] / chi_1d[0]) / (n_chi - 1)
        fftlog = FFTLog(
            kernel=fftlog_kernel,
            n=n_chi,
            dlog=dlog_chi,
            bias=self.bias,
            lowring=self.lowring,
            kr=kr,
        )
        grid = fftlog.create_grid(r=chi_1d)
        # Mask on the chi array maps to the reversed k output
        mask = (chi_1d >= chi_min) & (chi_1d <= chi_max)
        return fftlog, grid, chi_1d, mask[::-1]

    def _transfer_mode_count(self) -> int:
        return self.transfer_n_modes

    def _decompose_transfer_function(
        self,
        cosmology: BaseCosmology,
        transfer_type: TransferFunction,
        k_ref: npt.NDArray,
        z_ref: npt.NDArray,
    ) -> tuple[npt.NDArray, npt.NDArray]:
        transfer_kz = np.nan_to_num(
            cosmology.transfer_function(
                k_ref[:, None],
                z_ref[None, :],
                transfer_type,
            )
        )
        return decompose_separable_batched_low_rank(
            transfer_kz,
            self._transfer_mode_count(),
        )

    def _interpolate_transfer_modes(
        self,
        tk_modes: npt.NDArray,
        k_ref: npt.NDArray,
        target_k: npt.NDArray,
    ) -> npt.NDArray:
        n_modes = tk_modes.shape[0]
        n_kernels = target_k.shape[0]
        n_ells = target_k.shape[2]
        n_target_k = target_k.shape[-1]
        n_k_ref = k_ref.shape[0]
        n_batch = n_kernels * n_modes * n_ells
        logk_ref = np.log(k_ref)
        x_grid = np.broadcast_to(logk_ref, (n_batch, n_k_ref))
        y_grid = np.broadcast_to(
            tk_modes[np.newaxis, :, np.newaxis, :],
            (n_kernels, n_modes, n_ells, n_k_ref),
        ).reshape(n_batch, n_k_ref)
        x_new = np.log(
            np.broadcast_to(target_k, (n_kernels, n_modes, n_ells, n_target_k))
        )
        x_new = x_new.reshape(n_batch, n_target_k)
        interpolated = batch_interp(x_grid, y_grid, x_new)
        return interpolated.reshape(n_kernels, n_modes, n_ells, n_target_k)

    def __call__(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> npt.NDArray:
        nkernels = len(kernels)
        nells = ells.shape[0]
        n_k = k.shape[0]
        combined_result = np.zeros((nkernels, nells, n_k), dtype=np.float64)
        grouped_kernel_indices: dict[TransferFunction, list[int]] = defaultdict(list)

        for ik, kernel in enumerate(kernels):
            grouped_kernel_indices[kernel.transfer_function_type].append(ik)

        for transfer_type, kernel_indices in grouped_kernel_indices.items():
            group_kernels = [kernels[ik] for ik in kernel_indices]
            fftlog, grid, chi_1d, k_mask = self._prepare_fftlog(
                group_kernels,
                cosmology,
                ells,
                k,
            )
            z_1d = cosmology.redshift_at_comoving_radial_distance(chi_1d)
            n_modes = self._transfer_mode_count()
            group_k_fftlog = np.asarray(grid.k[..., k_mask], dtype=np.float64)
            n_group = len(group_kernels)
            n_chi = chi_1d.shape[0]
            n_k_masked = group_k_fftlog.shape[-1]
            k_ref = np.geomspace(
                float(np.min(group_k_fftlog)),
                float(np.max(group_k_fftlog)),
                max(k.shape[0], 256),
            )
            tk_modes, tz_modes = self._decompose_transfer_function(
                cosmology,
                transfer_type,
                k_ref,
                z_1d,
            )
            transfer_k_fftlog = self._interpolate_transfer_modes(
                tk_modes,
                k_ref,
                group_k_fftlog,
            )
            transfer_k_prefactors = np.asarray(
                [
                    kernel.transfer_k_prefactor(group_k_fftlog[ik])
                    for ik, kernel in enumerate(group_kernels)
                ],
                dtype=np.float64,
            )
            if transfer_k_prefactors.ndim == transfer_k_fftlog.ndim - 1:
                transfer_k_prefactors = transfer_k_prefactors[:, np.newaxis, ...]
            transfer_k_fftlog = transfer_k_fftlog * transfer_k_prefactors
            windows = np.stack(
                [
                    np.nan_to_num(kernel.fftlog_window_function(cosmology, chi_1d))
                    for kernel in group_kernels
                ],
                axis=0,
            )
            sources = np.broadcast_to(
                windows[:, np.newaxis, np.newaxis, :]
                * tz_modes[np.newaxis, :, np.newaxis, :],
                (n_group, n_modes, nells, n_chi),
            )

            result = np.asarray(fftlog.forward(sources), dtype=np.float64)
            result_masked = result[..., k_mask]
            result_masked *= transfer_k_fftlog
            k_exponents = np.asarray(
                [-1 - kernel.fftlog_shift for kernel in group_kernels],
                dtype=np.int64,
            )
            nonzero_k_exponent_mask = k_exponents != 0
            if np.any(nonzero_k_exponent_mask):
                result_masked[nonzero_k_exponent_mask] *= np.power(
                    group_k_fftlog[nonzero_k_exponent_mask],
                    k_exponents[
                        nonzero_k_exponent_mask, np.newaxis, np.newaxis, np.newaxis
                    ],
                )

            n_batch = n_group * n_modes * nells
            x_grid = np.broadcast_to(
                group_k_fftlog, (n_group, n_modes, nells, n_k_masked)
            )
            x_grid = x_grid.reshape(n_batch, n_k_masked)
            y_grid = result_masked.reshape(n_batch, n_k_masked)
            x_new = np.broadcast_to(k, (n_batch, n_k))
            result_interp = batch_interp(x_grid, y_grid, x_new)
            result_interp = result_interp.reshape(n_group, n_modes, nells, n_k)

            group_result = result_interp.sum(axis=1)
            ell_prefactors = np.stack(
                [kernel.ell_prefactor(ells) for kernel in group_kernels],
                axis=0,
            )
            group_result *= ell_prefactors[:, :, None]
            combined_result[np.asarray(kernel_indices)] = group_result

        # Transpose from (nkernels, nells, n_k) to (nells, nkernels, n_k)
        return combined_result.transpose(1, 0, 2)

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Sequence

import fftloggin.grids
import fftloggin.kernels
import numpy as np
import numpy.typing as npt
from fftloggin import FFTLog

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.utils import batch_interp, decompose_separable_projection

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
    ):
        self.chi_max = chi_max
        self._chi_min = chi_min
        self.bias = bias
        self.lowring = lowring
        self.padding_factor = padding_factor
        self.fftlog: FFTLog | None = None
        self.grid: fftloggin.grids.Grid | None = None
        self.chi_1d: npt.NDArray | None = None
        self.k_mask: npt.NDArray[np.bool_] | None = None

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
        ells_reshaped = ells.reshape(-1, 1)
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
    ) -> None:
        fftlog_kernel = self._prepare_kernel(kernels, ells)
        ells_batched = ells.reshape(-1, 1)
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
        self.fftlog = FFTLog(
            kernel=fftlog_kernel,
            n=n_chi,
            dlog=dlog_chi,
            bias=self.bias,
            lowring=self.lowring,
            kr=kr,
        )
        self.chi_1d = chi_1d
        self.grid = self.fftlog.create_grid(r=chi_1d)
        # Mask on the chi array maps to the reversed k output
        mask = (chi_1d >= chi_min) & (chi_1d <= chi_max)
        self.k_mask = mask[::-1]

    def __call__(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> npt.NDArray:
        if self.fftlog is None or self.grid is None:
            self._prepare_fftlog(kernels, cosmology, ells, k)

        # Assertions for happy type checking
        assert self.fftlog is not None
        assert self.grid is not None
        assert self.chi_1d is not None
        assert self.k_mask is not None

        # chi_1d is 1D (n_chi,), shared across all kernels and ells
        chi_1d = self.chi_1d
        transfer_cache_k: dict[TransferFunction, npt.NDArray] = {}

        nkernels = len(kernels)
        nells = ells.shape[0]
        n_chi = chi_1d.shape[0]
        sources = np.empty((nkernels, nells, n_chi), dtype=np.float64)
        z_1d = cosmology.redshift_at_comoving_radial_distance(chi_1d)

        for ik, kernel in enumerate(kernels):
            # Evaluate T(k, z) on 2D grid (n_k, n_chi) then decompose
            tkz = np.nan_to_num(
                cosmology.transfer_function(
                    k[:, None], z_1d[None, :], kernel.transfer_function_type
                )
            )
            # g=(n_k,) is k-dependent; h=(n_chi,) is chi-dependent
            tk, tz = decompose_separable_projection(tkz)
            # tk on ascending k (matches caller's k after interpolation)
            transfer_cache_k[kernel.transfer_function_type] = tk

            # Source term: (n_ells, n_chi) via broadcasting
            sources[ik] = np.nan_to_num(
                # kernel.ell_prefactor(ells)[:, None]
                kernel.fftlog_window_function(cosmology, chi_1d) * tz
            )

        # Apply the FFTLog transform: result shape (nkernels, nells, n_chi)
        result = self.fftlog.forward(sources)

        # Divide by the FFTLog k-grid per our convention
        # result /= self.grid.k

        k_fftlog = self.grid.k[..., self.k_mask]
        result_masked = result[..., self.k_mask]

        # Interpolate from FFTLog k-grid to the caller's k grid using batch_interp
        n_k = k.shape[0]
        n_batch = nkernels * nells
        n_k_masked = k_fftlog.shape[-1]
        x_grid = np.ascontiguousarray(k_fftlog.reshape(n_batch, n_k_masked))
        y_grid = np.ascontiguousarray(result_masked.reshape(n_batch, n_k_masked))
        x_new = np.broadcast_to(k, (n_batch, n_k)).copy()
        result_interp = batch_interp(x_grid, y_grid, x_new)  # (n_batch, n_k)
        result_interp = result_interp.reshape(nkernels, nells, n_k)

        # Multiply by the k-dependent transfer function on the caller's k grid
        for ik, kernel in enumerate(kernels):
            kexpo = -1 - kernel.fftlog_shift  # Compensate for FFTLog shift convention
            kpow = np.pow(k_fftlog[ik, ...], kexpo) if kexpo != 0 else 1.0
            tk = transfer_cache_k[kernel.transfer_function_type]
            result_interp[ik] *= tk * kernel.ell_prefactor(ells)[:, None] * kpow

        # Transpose from (nkernels, nells, n_k) to (nells, nkernels, n_k)
        return result_interp.transpose(1, 0, 2)

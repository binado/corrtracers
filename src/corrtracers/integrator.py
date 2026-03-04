from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, Sequence

import fftloggin.grids
import fftloggin.kernels
import numpy as np
import numpy.typing as npt
from fftloggin import FFTLog

from corrtracers.cosmology import BaseCosmology, TransferFunction
from corrtracers.utils import decompose_separable_projection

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
    def __init__(self, bias: float = 0.1, lowring: bool = True):
        self.bias = bias
        self.lowring = lowring
        self.fftlog: FFTLog | None = None
        self.grid: fftloggin.grids.Grid | None = None

    def _prepare_kernel(
        self, kernels: Sequence[Kernel], ells: npt.NDArray
    ) -> fftloggin.kernels.CombinedKernel:
        ells_reshaped = ells.reshape(-1, 1)
        fftlog_kernels: list[fftloggin.kernels.SphericalBesselJKernel] = []
        for kernel in kernels:
            fftlog_kernel = fftloggin.kernels.SphericalBesselJKernel(ells_reshaped)
            if kernel.derivative_order > 0:
                fftlog_kernel = fftlog_kernel.derive(kernel.derivative_order)
            fftlog_kernels.append(fftlog_kernel)

        return fftloggin.kernels.CombinedKernel(fftlog_kernels)

    def _prepare_fftlog(
        self, kernels: Sequence[Kernel], ells: npt.NDArray, k: npt.NDArray
    ) -> None:
        fftlog_kernel = self._prepare_kernel(kernels, ells)
        ells_batched = ells.reshape(-1, 1)
        # centralize kr around the peak of the Bessel function, kr = ell + 1/2
        kr = ells_batched + 0.5
        self.fftlog = FFTLog.from_array(
            x=k, kernel=fftlog_kernel, bias=self.bias, kr=kr
        )
        self.grid = self.fftlog.create_grid(k=k)

    def __call__(
        self,
        kernels: Sequence[Kernel],
        cosmology: BaseCosmology,
        ells: npt.NDArray,
        k: npt.NDArray,
    ) -> npt.NDArray:
        if self.fftlog is None or self.grid is None:
            self._prepare_fftlog(kernels, ells, k)

        # Assertions for happy type checking
        assert self.fftlog is not None
        assert self.grid is not None

        chi = self.grid.r
        z = cosmology.redshift_at_comoving_radial_distance(chi)
        visited: set[TransferFunction] = set()
        transfer_cache_z: dict[TransferFunction, npt.NDArray] = {}
        transfer_cache_k: dict[TransferFunction, npt.NDArray] = {}

        nkernels = len(kernels)
        nells = ells.shape[0]
        nk = k.shape[0]
        sources = np.empty((nkernels, nells, nk), dtype=np.float64)
        for ik, kernel in enumerate(kernels):
            # Compute transfer functions
            if kernel.transfer_function_type not in visited:
                tkz = cosmology.transfer_function(
                    k[::-1], z, kernel.transfer_function_type
                )
                tz, tk = decompose_separable_projection(tkz)
                transfer_cache_z[kernel.transfer_function_type] = tz
                transfer_cache_k[kernel.transfer_function_type] = tk
                visited.add(kernel.transfer_function_type)

            # Compute source terms
            sources[ik] = np.nan_to_num(
                kernel.ell_prefactor(ells)[:, None]
                * kernel.window_function(cosmology, chi)
                * transfer_cache_z[kernel.transfer_function_type]
            )

        # Apply the transform
        result = self.fftlog.forward(sources)

        # We need to divide by k per our fftlog convention
        result /= k
        # Multiply by the k-dependent transfer function
        for ik, kernel in enumerate(kernels):
            tk = transfer_cache_k[kernel.transfer_function_type]
            result[ik] *= tk

        return result

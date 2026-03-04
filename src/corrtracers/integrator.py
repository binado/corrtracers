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

    def _pad_array(
        self, x: npt.NDArray, factor: int = 2
    ) -> tuple[npt.NDArray, npt.NDArray]:
        nx = x.shape[0]
        n = nx * factor
        dlog = np.log(x[-1] / x[0]) / (nx - 1)
        xcenter = np.sqrt(x[0] * x[-1])
        _i = np.arange(n)
        _ic = (n - 1) / 2
        out = xcenter * np.exp((_i - _ic) * dlog)
        first = nx // 2
        mask = np.zeros_like(out).astype(bool)
        mask[first : first + nx] = True
        return out, mask

    def _prepare_fftlog(
        self, kernels: Sequence[Kernel], ells: npt.NDArray, k: npt.NDArray
    ) -> None:
        fftlog_kernel = self._prepare_kernel(kernels, ells)
        ells_batched = ells.reshape(-1, 1)
        # centralize kr around the peak of the Bessel function, kr = ell + 1/2
        kr = ells_batched + 0.5
        dlogk = fftloggin.grids.infer_dlog(k)
        nk = k.shape[0]
        dlog = dlogk / 2
        n = 2 * nk
        self.fftlog = FFTLog(
            kernel=fftlog_kernel,
            n=n,
            dlog=dlog,
            bias=self.bias,
            lowring=self.lowring,
            kr=kr,
        )
        self.k_padded, self.k_mask = self._pad_array(k)
        self.grid = self.fftlog.create_grid(k=self.k_padded)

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

        chi = self.grid.r  # (nkernels, nells, nk)
        transfer_cache_k: dict[TransferFunction, npt.NDArray] = {}

        nkernels = len(kernels)
        nells = ells.shape[0]
        sources = np.empty((nkernels, nells, self.fftlog.n), dtype=np.float64)
        for ik, kernel in enumerate(kernels):
            chi_ik = chi[ik]  # (nells, nk)
            z_ik = cosmology.redshift_at_comoving_radial_distance(chi_ik)
            # Compute transfer functions on the per-kernel chi grid
            tkz = np.nan_to_num(
                cosmology.transfer_function(
                    self.k_padded[::-1], z_ik, kernel.transfer_function_type
                )
            )
            tz, tk = decompose_separable_projection(tkz)
            transfer_cache_k[kernel.transfer_function_type] = tk

            # Compute source terms
            sources[ik] = np.nan_to_num(
                kernel.ell_prefactor(ells)[:, None]
                * kernel.window_function(cosmology, chi_ik)
                * tz[:, None]
            )

        # Apply the transform
        result = self.fftlog.forward(sources)

        # We need to divide by k per our fftlog convention
        result /= self.k_padded
        # Multiply by the k-dependent transfer function
        for ik, kernel in enumerate(kernels):
            tk = transfer_cache_k[kernel.transfer_function_type]
            result[ik] *= tk

        # Transpose from (nkernels, nells, nk) to (nells, nkernels, nk)
        # as expected by integrate_source_term_pairs
        return result[..., self.k_mask].transpose(1, 0, 2)

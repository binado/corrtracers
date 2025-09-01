from typing import Optional
from multiprocessing import cpu_count
from concurrent.futures import ThreadPoolExecutor

import numpy.typing as npt
import numpy as np


def spherical_bessel(
    ells: npt.NDArray,
    kchi: Optional[npt.NDArray] = None,
    k: Optional[npt.NDArray] = None,
    chi: Optional[npt.NDArray] = None,
    derivative: bool = False,
    num_threads: int = 1,
) -> npt.NDArray:
    from scipy.special import spherical_jn

    if kchi is None:
        if k is None or chi is None:
            raise ValueError("kchi, k, and chi cannot all be None")
        kchi = np.outer(k, chi)

    if num_threads == 1:
        # Single-threaded computation
        ell_slice = tuple([slice(None)] + [None] * kchi.ndim)
        return spherical_jn(ells[ell_slice], kchi, derivative=derivative)
    else:
        # Chunked parallel computation
        return _spherical_bessel_chunked(
            ells, kchi, derivative=derivative, num_threads=num_threads
        )


def _spherical_bessel_chunked(
    ells: npt.NDArray,
    kchi: npt.NDArray,
    derivative: bool = False,
    num_threads: Optional[int] = None,
) -> npt.NDArray:
    from scipy.special import spherical_jn

    if num_threads is None:
        num_threads = cpu_count()

    # Split ells into chunks using array_split
    ell_chunks = np.array_split(ells, num_threads)

    def compute_chunk(ell_chunk):
        if len(ell_chunk) == 0:
            return np.empty((0, *kchi.shape))

        ell_slice = tuple([slice(None)] + [None] * kchi.ndim)
        return spherical_jn(ell_chunk[ell_slice], kchi, derivative=derivative)

    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        chunk_results = list(executor.map(compute_chunk, ell_chunks))

    # Filter out empty results and concatenate
    non_empty_results = [result for result in chunk_results if result.size > 0]
    return np.concatenate(non_empty_results, axis=0)


def _spherical_bessel_julia():
    pass

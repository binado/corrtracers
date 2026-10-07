r"""Non-Limber integration with FFTLog on a fixed log-:math:`\chi` grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import fftloggin as fl
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
from corrtracers.integrate.base import SourceFn, SpectraFn, spectra_from_sources
from corrtracers.terms import Term

# Keep the bias this far inside the Mellin strip of the kernel.
_STRIP_MARGIN = 0.3


def bessel_kernel(ell: ArrayLike, order: int, shift: int) -> fl.Kernel:
    r"""Mellin kernel of :math:`x^{\mathrm{shift}}\, j_\ell^{(\mathrm{order})}(x)`."""
    kernel: fl.Kernel = fl.SphericalBesselJKernel(ell)
    transforms: list[fl.Transform] = []
    if order:
        transforms.append(fl.Derivative(order))
    if shift:
        transforms.append(fl.PowerLaw(shift))
    return kernel.transform(*transforms) if transforms else kernel


@dataclass(frozen=True)
class FFTLog:
    r"""Exact projection :math:`\int d\chi\, W(\chi)\, T(k, z(\chi))\, j_\ell(k\chi)` via FFTLog.

    The transform acts on the windows tabulated on the model's fixed
    log-:math:`\chi` grid and returns sources on the paired k grid
    :math:`k = \exp(\mathrm{log\_kr}) / \chi[::-1]` with
    :math:`\mathrm{log\_kr} = \ln\sqrt{\ell(\ell + 1)} + \mathrm{log\_kr\_offset}`, so
    the centre of the grids sits at the peak of :math:`j_\ell`. One transform plan is
    built per distinct ``(derivative_order, fftlog_shift)`` and shared by all
    slots with that pair. Sources are produced one multipole at a time; the
    model maps them over :math:`\ell` in batches.

    Parameters
    ----------
    n_chi
        Number of points of the log-:math:`\chi` grid.
    bias
        FFTLog power-law bias for every kernel. ``None`` (default) picks 0.1, or
        :math:`-0.3` for kernels with a negative shift (lensing), whose windows do not
        decay at small :math:`\chi` and need damping there. Either way the value is moved
        inside the Mellin strip of each kernel at the smallest multipole.
    log_kr_offset
        Shift of ``log_kr`` away from :math:`\ln\sqrt{\ell(\ell + 1)}`.
    pad
        Fraction of ``n_chi`` added on each side of the log-:math:`\chi` grid, at constant
        :math:`d\ln\chi`, to keep the periodic images of the windows apart.
    """

    n_chi: int = 2048
    bias: float | None = None
    log_kr_offset: float = 0.0
    pad: float = 0.15

    is_limber = False

    def prepare(self, grids: Grids) -> Grids:
        r"""Pad the log-:math:`\chi` grid on both sides, at constant :math:`d\ln\chi`.

        The transform treats the window as periodic, so a window that is
        nonzero at a grid edge leaks into the other end of the output. The
        windows are evaluated on the extended grid (:class:`fftloggin.Padding`):
        it is zero padding for windows that vanish beyond the original grid,
        while one that does not, such as lensing at small :math:`\chi`, keeps
        its values.
        """
        assert grids.chi is not None
        padding = fl.Padding(int(np.ceil(self.pad * grids.chi.shape[0])))
        return replace(grids, chi=np.asarray(padding.grid(grids.chi)))

    def _kernel(self, ell: ArrayLike, order: int, shift: int) -> fl.Kernel:
        return bessel_kernel(ell, order, shift)

    def bias_for(self, ell_min: float, order: int, shift: int) -> float:
        """Bias inside the Mellin strip of the kernel at ``ell_min``."""
        # Host-side constants: evaluate eagerly even when called during tracing.
        with jax.ensure_compile_time_eval():
            domain = self._kernel(ell_min, order, shift).domain
            lower, upper = float(domain[0]) - 1.0, float(domain[1]) - 1.0
        lo, hi = lower + _STRIP_MARGIN, upper - _STRIP_MARGIN
        if lo >= hi:
            return 0.5 * (lower + upper)
        preferred = self.bias if self.bias is not None else (-0.3 if shift < 0 else 0.1)
        return float(np.clip(preferred, lo, hi))

    def source_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> tuple[SourceFn, float]:
        r"""Per-:math:`\ell` FFTLog sources on the paired k grid; see :class:`~corrtracers.integrate.Integrator`."""
        assert grids.chi is not None
        chi = jnp.asarray(grids.chi)
        win = jnp.asarray(win)
        n = chi.shape[0]
        dlog = float(np.log(grids.chi[-1] / grids.chi[0]) / (n - 1))

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for s, term in enumerate(terms):
            groups[(term.derivative_order, term.fftlog_shift)].append(s)
        order_of_slots = np.concatenate([idx for idx in groups.values()])
        inverse = np.argsort(order_of_slots)
        ell_min = float(np.min(ells))  # static: ells are never traced
        biases = {key: self.bias_for(ell_min, *key) for key in groups}

        kinds = sorted({t.transfer for t in terms}, key=lambda kind: kind.value)
        k_part_fns = {kind: state.transfer_factors(kind)[0] for kind in kinds}

        def source_at(ell: Array) -> tuple[Array, Array]:
            log_kr = 0.5 * jnp.log(ell * (ell + 1.0)) + self.log_kr_offset
            k = jnp.exp(log_kr) / chi[::-1]
            k_parts = {kind: fn(k) for kind, fn in k_part_fns.items()}
            blocks = []
            for (order, shift), idx in groups.items():
                p = fl.plan(
                    self._kernel(ell, order, shift),
                    n,
                    dlog=dlog,
                    bias=biases[(order, shift)],
                    log_kr=log_kr,
                )
                res = jax.vmap(lambda a, p=p: fl.forward(a, p))(win[np.asarray(idx)])
                blocks.append(res * k ** (-1.0 - shift))
            raw = jnp.concatenate(blocks, axis=0)[inverse]  # (n_slots, n)
            amp = jnp.stack(
                [k_parts[term.transfer] * term.k_prefactor(k, state) for term in terms]
            )
            return raw * amp, k

        return source_at, dlog

    def spectra_fn(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        slot_obs: npt.NDArray,
        n_obs: int,
        state: CosmoState,
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> SpectraFn:
        r"""Spectra from :meth:`source_fn`; see :class:`~corrtracers.integrate.Integrator`."""
        source_at, dlnk = self.source_fn(win, terms, state, ells, grids)
        return spectra_from_sources(source_at, dlnk, state, slot_obs, n_obs)

r"""Non-Limber integration with FFTLog on a fixed log-:math:`\chi` grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Sequence

import fftloggin as fl
import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState
from corrtracers.grids import Grids
from corrtracers.terms import Term

# Keep the bias this far inside the Mellin strip of the kernel.
_STRIP_MARGIN = 0.3


@dataclass(frozen=True)
class FFTLog:
    r"""Exact projection :math:`\int d\chi\, W(\chi)\, T(k, z(\chi))\, j_\ell(k\chi)` via FFTLog.

    The transform acts on the windows tabulated on the model's fixed
    log-:math:`\chi` grid and returns sources on the paired k grid
    :math:`k = \exp(\mathrm{log\_kr}) / \chi[::-1]` with
    :math:`\mathrm{log\_kr} = \ln(\ell + 1/2) + \mathrm{log\_kr\_offset}`, so
    the centre of the grids sits at the peak of :math:`j_\ell`. One transform plan is
    built per distinct ``(derivative_order, fftlog_shift)`` and shared by all
    slots with that pair. Multipoles are processed with ``jax.lax.map`` in
    batches of ``ell_batch_size`` to bound memory under ``jacfwd``.

    Parameters
    ----------
    n_chi
        Number of points of the log-:math:`\chi` grid.
    ell_batch_size
        Multipoles transformed at once.
    bias
        FFTLog power-law bias for every kernel. ``None`` (default) picks 0, or
        :math:`-0.3` for kernels with a negative shift (lensing), whose windows do not
        decay at small :math:`\chi` and need damping there. Either way the value is moved
        inside the Mellin strip of each kernel at the smallest multipole.
    log_kr_offset
        Shift of ``log_kr`` away from :math:`\ln(\ell + 1/2)`.
    pad
        Fraction of ``n_chi`` added on each side of the log-:math:`\chi` grid, at constant
        :math:`d\ln\chi`, to avoid edge ringing from windows that are nonzero there.
    """

    n_chi: int = 2048
    ell_batch_size: int = 32
    bias: float | None = None
    log_kr_offset: float = 0.0
    pad: float = 0.15

    is_limber = False

    def prepare(self, grids: Grids) -> Grids:
        r"""Pad the log-:math:`\chi` grid on both sides, at constant :math:`d\ln\chi`.

        The transform treats the window as periodic, so a window that is
        nonzero at a grid edge (e.g. a number-count bin at the end of its
        support) rings. The padded points lie outside every window's support,
        where the windows are zero.
        """
        assert grids.chi is not None
        n = grids.chi.shape[0]
        n_pad = int(np.ceil(self.pad * n))
        if n_pad == 0:
            return grids
        dlog = np.log(grids.chi[-1] / grids.chi[0]) / (n - 1)
        log_chi = np.log(grids.chi[0]) + dlog * np.arange(-n_pad, n + n_pad)
        return replace(grids, chi=np.exp(log_chi))

    def _kernel(self, ell: ArrayLike, order: int, shift: int) -> fl.Kernel:
        kernel: fl.Kernel = fl.SphericalBesselJKernel(ell)
        transforms: list[fl.Transform] = []
        if order:
            transforms.append(fl.Derivative(order))
        if shift:
            transforms.append(fl.PowerLaw(shift))
        return kernel.transform(*transforms) if transforms else kernel

    def bias_for(self, ell_min: float, order: int, shift: int) -> float:
        """Bias inside the Mellin strip of the kernel at ``ell_min``."""
        # Host-side constants: evaluate eagerly even when called during tracing.
        with jax.ensure_compile_time_eval():
            domain = self._kernel(ell_min, order, shift).domain
            lower, upper = float(domain[0]) - 1.0, float(domain[1]) - 1.0
        lo, hi = lower + _STRIP_MARGIN, upper - _STRIP_MARGIN
        if lo >= hi:
            return 0.5 * (lower + upper)
        preferred = self.bias if self.bias is not None else (-0.3 if shift < 0 else 0.0)
        return float(np.clip(preferred, lo, hi))

    def sources(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        state: CosmoState,
        ells: np.ndarray,
        grids: Grids,
    ) -> tuple[Array, Array, float]:
        """Return ``(sources, k, dlnk)`` with shapes ``(n_ell, n_slots, n_chi)``,
        ``(n_ell, n_chi)`` and a float."""
        assert grids.chi is not None
        chi = jnp.asarray(grids.chi)
        win = jnp.asarray(win)
        n = chi.shape[0]
        dlog = float(np.log(grids.chi[-1] / grids.chi[0]) / (n - 1))
        n_slots = len(terms)

        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for s, term in enumerate(terms):
            groups[(term.derivative_order, term.fftlog_shift)].append(s)
        order_of_slots = np.concatenate([idx for idx in groups.values()])
        inverse = np.argsort(order_of_slots)
        biases = {key: self.bias_for(float(ells.min()), *key) for key in groups}

        ell_pref = jnp.asarray(np.stack([t.ell_prefactor(ells) for t in terms], axis=1))
        kinds = sorted({t.transfer for t in terms}, key=lambda kind: kind.value)
        k_part_fns = {kind: state.transfer_factors(kind)[0] for kind in kinds}

        def one_ell(args: tuple[Array, Array]) -> tuple[Array, Array]:
            ell, pref = args
            log_kr = jnp.log(ell + 0.5) + self.log_kr_offset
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
                [
                    k_parts[term.transfer] * term.k_prefactor(k, state) * pref[s]
                    for s, term in enumerate(terms)
                ]
            )
            return raw * amp, k

        src, k = jax.lax.map(
            one_ell,
            (jnp.asarray(ells, dtype=float), ell_pref),
            batch_size=self.ell_batch_size,
        )
        assert src.shape[1] == n_slots
        return src, k, dlog

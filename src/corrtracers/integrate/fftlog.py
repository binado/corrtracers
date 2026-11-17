r"""Non-Limber integration with FFTLog on a fixed log-:math:`\chi` grid."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Callable, Sequence

import fftloggin as fl
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike

from corrtracers.integrate.base import (
    TransferFn,
    WindowFn,
    flatten_terms,
    map_ells,
    pair_spectra,
    trapezoid_weights,
    validate_batch_size,
    validate_redshift_range,
)
from corrtracers.terms import TERMS
from corrtracers.transfers import linear_fields

# Keep the bias this far inside the Mellin strip of the kernel.
_STRIP_MARGIN = 0.3


@dataclass(frozen=True, kw_only=True)
class FFTLog:
    r"""Exact projection :math:`\int d\chi\, W(\chi)\, T(k, z(\chi))\, j_\ell(k\chi)` via FFTLog.

    The transform acts on the windows tabulated on a fixed log-:math:`\chi` grid
    spanning the model's ``chi_range`` and returns sources on the paired k grid
    :math:`k = \exp(\mathrm{log\_kr}) / \chi[::-1]` with
    :math:`\mathrm{log\_kr} = \ln\sqrt{\ell(\ell + 1)} + \mathrm{log\_kr\_offset}`, so
    the centre of the grids sits at the peak of :math:`j_\ell`. One transform plan is
    built per distinct ``(derivative_order, fftlog_shift)`` and shared by all
    terms with that pair. Sources are produced one multipole at a time and reduced
    to that multipole's spectra inside a ``jax.lax.map`` over batches of
    ``ell_batch_size`` multipoles, so sources never exist for all :math:`\ell`.

    Parameters
    ----------
    zmax
        Upper redshift edge of the :math:`\chi` grid; every window must have
        vanished by then (checked by :class:`~corrtracers.Model` at the fiducial).
        For luminosity-distance tracers leave headroom for the window moving
        outward with :math:`\theta`.
    zmin
        Lower redshift edge of the :math:`\chi` grid.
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
    ell_batch_size
        Multipoles processed at once. Peak memory scales with
        ``ell_batch_size * n_terms * n_chi`` (times the number of tangents under
        ``jacfwd``), not with the number of multipoles. The map body is
        checkpointed, so reverse mode (``grad``) keeps the same bound at the cost
        of about one extra forward pass.
    """

    zmax: float
    zmin: float = 1e-3
    n_chi: int = 2048
    bias: float | None = None
    log_kr_offset: float = 0.0
    pad: float = 0.15
    ell_batch_size: int = 32

    def __post_init__(self) -> None:
        validate_redshift_range(self.zmin, self.zmax)
        validate_batch_size(self.ell_batch_size)

    def chi_grid(self, chi_range: tuple[float, float]) -> npt.NDArray:
        r"""``n_chi`` log-spaced points over ``chi_range``, padded on both sides.

        The transform treats the window as periodic, so a window that is
        nonzero at a grid edge leaks into the other end of the output. The
        windows are evaluated on the extended grid (:class:`fftloggin.Padding`):
        it is zero padding for windows that vanish beyond the original grid,
        while one that does not, such as lensing at small :math:`\chi`, keeps
        its values.
        """
        chi = np.geomspace(*chi_range, self.n_chi)
        padding = fl.Padding(int(np.ceil(self.pad * self.n_chi)))
        # Host-side constants: evaluate eagerly even when called during tracing.
        with jax.ensure_compile_time_eval():
            return np.asarray(padding.grid(chi))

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
        preferred = self.bias if self.bias is not None else (-0.3 if shift < 0 else 0.1)
        return float(np.clip(preferred, lo, hi))

    def sources(
        self,
        terms: Sequence[str],
        win: Array,
        chi: npt.NDArray,
        ell_min: float,
        state: Perturbations,
        k_range: tuple[float, float],
        transfers: TransferFn,
    ) -> Callable[[Array], tuple[Array, Array]]:
        r"""Per-:math:`\ell` projected sources of each term, for diagnostics and :meth:`spectra`.

        Parameters
        ----------
        terms
            One term name per window row.
        win
            Physical windows on ``chi``, shape ``(n_terms, n_chi)``. The factor
            :math:`\chi^{p}` of each term (``chi_power`` in
            :data:`~corrtracers.terms.TERMS`) is divided out here.
        chi
            The log-:math:`\chi` grid of the windows (:meth:`chi_grid`).
        ell_min
            Smallest multipole, which places each kernel's bias (static).
        state
            Native cosmograd perturbations for the current parameters.
        k_range
            Explicit trusted matter-power range in 1/Mpc.
        transfers
            Wavenumber parts of the transfers of every term row on a k grid,
            ``fields -> (n_terms, n_k)`` (concatenated over observables).

        Returns
        -------
        Callable
            ``ell -> (sources, k)``: the sources
            :math:`T_a(k) \int d\chi\, W_a(\chi)\, j_\ell^{(n_a)}(k\chi)`,
            shape ``(n_terms, n_chi)``, without the terms' :math:`\ell` factors, and
            their k grid ``(n_chi,)``. Integrated against
            :math:`4\pi \Delta^2_\mathcal{R}(k)` with trapezoid weights in
            :math:`d\ln\chi` they give :meth:`spectra`.
        """
        chi_j = jnp.asarray(chi)
        n = chi_j.shape[0]
        dlog = float(np.log(chi[-1] / chi[0]) / (n - 1))

        rows = [TERMS[name] for name in terms]
        groups: dict[tuple[int, int], list[int]] = defaultdict(list)
        for s, row in enumerate(rows):
            groups[(row.bessel_derivative, row.chi_power)].append(s)
        order_of_terms = np.concatenate([idx for idx in groups.values()])
        inverse = np.argsort(order_of_terms)
        biases = {key: self.bias_for(ell_min, *key) for key in groups}
        # The kernel of a term with chi_power p transforms W / chi^p.
        chi_powers = np.asarray([row.chi_power for row in rows], dtype=float)
        win = win * chi_j[None, :] ** (-chi_powers[:, None])

        def source_at(ell: Array) -> tuple[Array, Array]:
            log_kr = 0.5 * jnp.log(ell * (ell + 1.0)) + self.log_kr_offset
            k = jnp.exp(log_kr) / chi_j[::-1]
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
            raw = jnp.concatenate(blocks, axis=0)[inverse]  # (n_terms, n)
            amp = jnp.concatenate(list(transfers(linear_fields(state, k, k_range))))
            return raw * amp, k

        return source_at

    def spectra(
        self,
        terms: Sequence[Sequence[str]],
        windows: WindowFn,
        transfers: TransferFn,
        pref: npt.ArrayLike,
        ells: npt.NDArray,
        chi_range: tuple[float, float],
        state: Perturbations,
        k_range: tuple[float, float],
    ) -> Array:
        r"""FFTLog spectra on the paired k grids; see :class:`~corrtracers.integrate.Integrator`."""
        flat, obs_index = flatten_terms(terms)
        chi = self.chi_grid(chi_range)
        win = jnp.concatenate(list(windows(jnp.asarray(chi))), axis=0)
        ell_min = float(np.min(ells))  # static: ells are never traced
        source_at = self.sources(flat, win, chi, ell_min, state, k_range, transfers)
        weights = trapezoid_weights(
            chi.shape[0], float(np.log(chi[-1] / chi[0]) / (chi.shape[0] - 1))
        )

        def one_ell(ell: Array, pref: Array) -> Array:
            src, k = source_at(ell)
            weight = 4.0 * jnp.pi * state.primordial_power_spectrum(k) * weights
            return pair_spectra(src, pref, obs_index, len(terms), weight)

        return map_ells(one_ell, ells, pref, self.ell_batch_size)

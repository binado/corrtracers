r"""Non-Limber spectra computed entirely in Mellin space.

For slots :math:`a, b` with windows :math:`W`, kernels
:math:`K(x) = x^{\mathrm{shift}}\, j_\ell^{(\mathrm{order})}(x)` and k-amplitudes
:math:`f(k) = k_{\mathrm{part}}\, k_{\mathrm{prefactor}}\, k^{-\mathrm{shift}}`,

.. math::

    C_\ell^{ab} = 4\pi \int d\ln k\, \Delta^2_R\, f_a f_b\, \Delta_a \Delta_b,
    \qquad \Delta_a(k) = \int d\chi\, W_a(\chi)\, K_a(k\chi).

With :math:`\tilde X(s) = \int_0^\infty x^{s-1} X(x)\, dx`, the Mellin transform of
:math:`\Delta_a` is :math:`\tilde K_a(s)\, \tilde W_a(1 - s)`, and Parseval for a
product of three functions gives

.. math::

    C_\ell^{ab} = \frac{1}{(2\pi)^2} \iint d\eta_1\, d\eta_2\,
        \tilde F_{ab}(s_1)\, \tilde\Delta_a(s_2)\, \tilde\Delta_b(-s_1 - s_2),

with :math:`F_{ab} = 4\pi \Delta^2_R f_a f_b`, :math:`s_1 = \alpha_{ab} + i\eta_1`,
:math:`s_2 = c_a + i\eta_2` and :math:`\alpha_{ab} = -(c_a + c_b)`. On a lattice
:math:`\eta = m\, d` the :math:`\eta_1` integral is a *linear* convolution, so,
unlike a k-space sum of :math:`\Delta_a \Delta_b`, the bandwidth doubling of the
product never aliases. No spherical Bessel function is sampled.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Sequence

import fftloggin as fl
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.cosmology.state import CosmoState, Transfer
from corrtracers.grids import Grids
from corrtracers.integrate.base import SpectraFn
from corrtracers.integrate.fftlog import bessel_kernel
from corrtracers.terms import Term

# Low- and high-k log-slopes of each transfer's k-part. T_delta (zeta to delta)
# grows as k^2 below the turnover and only logarithmically above it.
_TRANSFER_SLOPES = {
    Transfer.DENSITY: (2.0, 0.0),
    Transfer.WEYL: (0.0, -2.0),
    Transfer.VELOCITY: (1.0, -1.0),
}

# Keep each contour this far inside the Mellin strip of its kernel.
_STRIP_MARGIN = 0.3

# e-folds of k kept below the lowest source scale (ell_min + 1/2) / chi_max.
_LOW_K_MARGIN = 6.0

#: Slots sharing a key share kernel, contour and k-amplitude. Terms that do not
#: override ``k_prefactor`` share it, whatever their class.
_Key = tuple[int, int, Transfer, object, tuple[float, float]]


def _key(term: Term) -> _Key:
    return (
        term.derivative_order,
        term.fftlog_shift,
        term.transfer,
        type(term).k_prefactor,
        term.k_prefactor_slopes,
    )


def _kernel_lattice(kernel: fl.Kernel, c: float, d: float, n: int) -> Array:
    r""":math:`\tilde K(c + i\eta)` on :math:`\eta = d\,(m - n/2)`, evaluated for :math:`\eta \ge 0` only.

    The kernels are real functions, so :math:`\tilde K(c - i\eta) = \overline{\tilde K(c + i\eta)}`.
    """
    half = kernel(c + 1j * d * jnp.arange(n // 2 + 1))
    # Lattice index n//2 + m holds eta = m d; index 0 (m = -n/2) is never used.
    return jnp.concatenate([jnp.conj(half[n // 2 : 0 : -1]), half[: n - n // 2]])


def _fast_size(n: int) -> int:
    r"""Smallest :math:`2^a 3^b 5^c \ge n`: FFTs of other lengths (large primes) are far slower."""
    best = 2 ** int(np.ceil(np.log2(n)))
    p5 = 1
    while p5 < 2 * n:
        p35 = p5
        while p35 < 2 * n:
            size = p35 * 2 ** max(0, int(np.ceil(np.log2(n / p35))))
            best = min(best, size)
            p35 *= 3
        p5 *= 5
    return best


@lru_cache(maxsize=64)
def _kernel_table(
    ells: tuple[float, ...], order: int, shift: int, c: float, d: float, n: int
) -> npt.NDArray:
    """Kernel lattices of every multipole, shape ``(n_ell, n)``, evaluated once on the host.

    The kernels depend only on the static multipoles and term kind, and their
    complex log-Gamma functions dominate the cost of a multipole, so they are
    tabulated eagerly (also while ``Model.cl`` is being traced) and cached.
    """
    with jax.ensure_compile_time_eval():
        table = jax.jit(
            jax.vmap(
                lambda ell: _kernel_lattice(bessel_kernel(ell, order, shift), c, d, n)
            )
        )(jnp.asarray(ells))
        return np.asarray(table)


def amplitude_slopes(term: Term) -> tuple[float, float]:
    r"""Low- and high-k log-slopes of :math:`f = k_{\mathrm{part}}\, k_{\mathrm{prefactor}}\, k^{-\mathrm{shift}}`."""
    lo, hi = _TRANSFER_SLOPES[term.transfer]
    p_lo, p_hi = term.k_prefactor_slopes
    return lo + p_lo - term.fftlog_shift, hi + p_hi - term.fftlog_shift


def contour(term: Term, ell_min: float) -> float:
    r"""Real part :math:`c` of the :math:`\eta_2` contour for ``term``.

    :math:`k^{\alpha} F_{ab}` decays at both ends of :math:`\ln k` for
    :math:`-(\lambda_a + \lambda_b) < \alpha < -(\mu_a + \mu_b)`, with
    :math:`\lambda, \mu` the low- and high-k slopes of the amplitudes. The mean
    :math:`c = (\lambda + \mu)/2` puts :math:`\alpha_{ab} = -(c_a + c_b)` at the
    midpoint of that interval for every pair; it is then moved inside the Mellin
    strip of the kernel at the smallest multipole.
    """
    lo, hi = amplitude_slopes(term)
    preferred = 0.5 * (lo + hi)
    with jax.ensure_compile_time_eval():
        domain = bessel_kernel(ell_min, term.derivative_order, term.fftlog_shift).domain
        lower, upper = float(domain[0]), float(domain[1])
    return float(np.clip(preferred, lower + _STRIP_MARGIN, upper - _STRIP_MARGIN))


@dataclass(frozen=True)
class Mellin:
    r"""Exact non-Limber spectra from a Mellin-space convolution.

    The lattice has the :math:`\ln\chi` step of the model's grid and a period
    :math:`P` of ``period`` times the grid's :math:`\ln\chi` length, spacing
    :math:`d = 2\pi / P`. Windows are Mellin-transformed once per call by a
    zero-padded FFT, and :math:`k^{\alpha} F` by an FFT on a :math:`\ln k` grid of
    length :math:`P` centred on the band where the sources live. :math:`F` must
    fit in that period: the lattice sum is exact for :math:`P`-periodic
    functions, so a shorter period lets the high-k plateau of :math:`F` alias
    onto the low-k peak of low multipoles. Each multipole then
    costs one Gamma-ratio kernel per term kind and two FFTs per observable and
    term kind. The windows must be resolved by the :math:`\chi` grid (their
    transform must vanish at its Nyquist frequency); see
    :meth:`window_resolution`. The Gamma-ratio kernels depend only on the static
    multipoles, so they are tabulated once on the host and cached.

    Parameters
    ----------
    n_chi
        Number of points of the log-:math:`\chi` grid.
    pad
        Fraction of ``n_chi`` added on each side of the grid, at constant
        :math:`d\ln\chi`, as for :class:`~corrtracers.integrate.FFTLog`.
    period
        Lattice period in units of the padded grid's :math:`\ln\chi` length (an
        integer zero-padding factor). ``None`` (default) picks the smallest one
        whose :math:`\ln k` grid spans the sources' band; see :meth:`k_grid`.
    eta1_max
        Truncation of :math:`\tilde F` in :math:`\eta_1`. :math:`F` is smooth, so its
        transform decays fast; BAO wiggles set the scale.
    k_taper
        Width in :math:`\ln k` of the Planck tapers that take :math:`F` to zero at
        both ends of its grid. Amplitudes that tend to a constant (``PNG``) have
        no Mellin strip otherwise; the sources vanish there, so the taper only
        removes the periodic images.
    """

    n_chi: int = 2048
    pad: float = 0.15
    period: int | None = None
    eta1_max: float = 200.0
    k_taper: float = 2.0

    is_limber = False

    def prepare(self, grids: Grids) -> Grids:
        r"""Pad the log-:math:`\chi` grid on both sides, at constant :math:`d\ln\chi`."""
        assert grids.chi is not None
        padding = fl.Padding(int(np.ceil(self.pad * grids.chi.shape[0])))
        return replace(grids, chi=np.asarray(padding.grid(grids.chi)))

    def _band(self, grids: Grids, ells: npt.ArrayLike) -> tuple[float, float, float]:
        r"""``(log_k_start, log_k_needed, dlog)``: where the :math:`\ln k` grid must start and reach."""
        assert grids.chi is not None
        chi = np.asarray(grids.chi)
        n_total = chi.shape[0]
        dlog = float(np.log(chi[-1] / chi[0]) / (n_total - 1))
        # Recover the unpadded grid: n_total = n + 2 ceil(pad n).
        n = next(
            m
            for m in range(int(n_total / (1 + 2 * self.pad)) - 2, n_total + 1)
            if m + 2 * int(np.ceil(self.pad * m)) == n_total
        )
        n_pad = (n_total - n) // 2
        chi_min, chi_max = chi[n_pad], chi[n_pad + n - 1]
        ells = np.asarray(ells, dtype=float)
        start = np.log((ells.min() + 0.5) / chi_max) - _LOW_K_MARGIN - self.k_taper
        needed = np.log((ells.max() + 0.5) / chi_min) + self.k_taper
        return float(start), float(needed), dlog

    def lattice_period(self, grids: Grids, ells: npt.ArrayLike) -> int:
        """Lattice period in units of the padded grid's length (see ``period``)."""
        assert grids.chi is not None
        start, needed, dlog = self._band(grids, ells)
        length = grids.chi.shape[0] * dlog
        auto = max(1, int(np.ceil((needed - start) / length)))
        return auto if self.period is None else self.period

    def lattice(
        self, grids: Grids, ells: npt.ArrayLike
    ) -> tuple[npt.NDArray, float, float]:
        r"""``(eta, d, dlog)``: the :math:`\eta` lattice from :math:`-\pi/d\ln\chi`, its spacing and the :math:`\ln\chi` step."""
        assert grids.chi is not None
        _, _, dlog = self._band(grids, ells)
        # Zero-padding the windows further is free; a 5-smooth length keeps FFTs fast.
        n = _fast_size(self.lattice_period(grids, ells) * grids.chi.shape[0])
        d = 2.0 * np.pi / (n * dlog)
        return d * (np.arange(n) - n // 2), d, dlog

    def k_grid(self, grids: Grids, ells: npt.ArrayLike) -> npt.NDArray:
        r""":math:`\ln k` grid of :math:`F`: one lattice period from below the sources' band.

        Sources fall only as :math:`k^{\ell}` below :math:`(\ell_{\min} + \frac12)/\chi_{\max}`
        and ``PNG`` amplitudes stay flat there, so the grid starts :math:`e^{6}`
        (plus the taper) below that edge, with :math:`\chi` range of the unpadded
        grid, and extends upwards.

        Raises
        ------
        ValueError
            If an explicit ``period`` does not reach :math:`(\ell_{\max} + \frac12)/\chi_{\min}`.
        """
        start, needed, dlog = self._band(grids, ells)
        eta, _, _ = self.lattice(grids, ells)
        log_k = start + dlog * np.arange(eta.shape[0])
        if log_k[-1] < needed:
            raise ValueError(
                f"Mellin period {self.period} spans k up to {np.exp(log_k[-1]):.3g}/Mpc "
                f"but the sources reach {np.exp(needed):.3g}/Mpc; increase `period` "
                "or leave it None."
            )
        return log_k

    def window_transforms(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> Array:
        r""":math:`\tilde W_a(1 - c_a - i\eta)` on the lattice, shape ``(n_slots, n_eta)``.

        The bin at :math:`-\pi/d\ln\chi` (no conjugate partner) is zeroed.
        """
        assert grids.chi is not None
        eta, _, dlog = self.lattice(grids, ells)
        u = jnp.log(jnp.asarray(grids.chi))
        ell_min = float(np.min(ells))
        c = jnp.asarray([contour(t, ell_min) for t in terms])
        tilted = jnp.asarray(win) * jnp.exp((1.0 - c)[:, None] * u)
        n = eta.shape[0]  # zero-padded: the windows vanish beyond the grid
        spectrum = jnp.fft.fftshift(jnp.fft.fft(tilted, n=n, axis=-1), axes=-1)
        out = dlog * jnp.exp(-1j * jnp.asarray(eta) * u[0]) * spectrum
        return out.at[:, 0].set(0.0)

    def window_resolution(
        self,
        win: ArrayLike,
        terms: Sequence[Term],
        ells: npt.ArrayLike,
        grids: Grids,
    ) -> npt.NDArray:
        r""":math:`|\tilde W_a|` in the outer 5 % of the lattice over its peak, per slot.

        Values above ~1e-6 mean the :math:`\chi` grid does not resolve the window;
        raise ``n_chi``.
        """
        mag = np.abs(np.asarray(self.window_transforms(win, terms, ells, grids)))
        n = mag.shape[-1]
        edge = max(1, n // 40)
        tail = np.maximum(mag[:, 1 : 1 + edge].max(-1), mag[:, -edge:].max(-1))
        return tail / mag.max(-1)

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
        r"""Per-:math:`\ell` spectra by Mellin convolution; see :class:`~corrtracers.integrate.Integrator`."""
        assert grids.chi is not None
        eta_np, d, dlog = self.lattice(grids, ells)
        n = eta_np.shape[0]
        ell_min = float(np.min(ells))

        # Static grouping of slots by key: kernel, contour and k-amplitude.
        groups: dict[_Key, list[int]] = defaultdict(list)
        for s, term in enumerate(terms):
            groups[_key(term)].append(s)
        keys = list(groups)
        reps = [terms[groups[key][0]] for key in keys]
        cs = [contour(t, ell_min) for t in reps]
        slot_obs = np.asarray(slot_obs)

        # θ-dependent, ℓ-independent: window transforms and the F lattices.
        w_tilde = self.window_transforms(win, terms, ells, grids)  # (n_slots, n)

        log_k = self.k_grid(grids, ells)
        k = jnp.exp(jnp.asarray(log_k))
        k_parts = {
            kind: state.transfer_factors(kind)[0](k)
            for kind in {t.transfer for t in reps}
        }
        weight = (
            4.0
            * jnp.pi
            * state.primordial(k)
            * fl.taper(k, self.k_taper, shape="planck")
        )
        # The tilt of F_pq = 4 pi Delta^2 f_p f_q factorizes: k^alpha F_pq = weight g_p g_q
        # with g_p = k^{-c_p} f_p, so every pair comes from one outer product.
        g = jnp.stack(
            [
                k_parts[t.transfer]
                * t.k_prefactor(k, state)
                * k ** (-t.fftlog_shift - c)
                for t, c in zip(reps, cs)
            ]
        )  # (n_keys, n)
        tilted = weight * g[:, None, :] * g[None, :, :]  # (n_keys, n_keys, n)

        m1 = int(min(np.ceil(self.eta1_max / d), n // 2 - 1))
        idx1 = np.arange(-m1, m1 + 1) % n
        eta1 = jnp.asarray(d * np.arange(-m1, m1 + 1))
        # Any length >= n + 2 m1 gives the linear convolution; pick a fast one.
        n_conv = _fast_size(n + 2 * m1)
        # F~(s) = int du e^{s u} F carries e^{+i eta u}: the conjugate of the forward
        # FFT of the (real) tilted samples.
        lattice_f = dlog * jnp.conj(
            jnp.exp(-1j * eta1 * log_k[0]) * jnp.fft.fft(tilted, axis=-1)[..., idx1]
        )
        # FFT of each F_pq lattice, zero-padded for a linear convolution.
        fft_f = jnp.fft.fft(lattice_f, n=n_conv, axis=-1)  # (n_keys, n_keys, n_conv)

        ell_values = tuple(float(ell) for ell in np.asarray(ells, dtype=float))
        tables = jnp.stack(
            [
                jnp.asarray(_kernel_table(ell_values, key[0], key[1], c, d, n))
                for key, c in zip(keys, cs)
            ]
        )  # (n_keys, n_ell, n)
        ell_grid = jnp.asarray(ell_values)

        # One segment per (key, observable): segment_sum then reshape gives D per key.
        n_keys = len(keys)
        key_of_slot = np.empty(len(terms), dtype=int)
        for p, key in enumerate(keys):
            key_of_slot[groups[key]] = p
        segments = jnp.asarray(key_of_slot * n_obs + slot_obs)
        scale = d * d / (2.0 * np.pi) ** 2

        def spectra_at(ell: Array, pref: Array) -> Array:
            row = jnp.argmin(jnp.abs(ell_grid - ell))  # ell is one of the static ells
            per_obs = jax.ops.segment_sum(
                pref[:, None] * w_tilde, segments, num_segments=n_keys * n_obs
            ).reshape(n_keys, n_obs, n)
            # D[p, i]: Mellin transform of observable i's key-p sources.
            dees = tables[:, row, None, :] * per_obs  # (n_keys, n_obs, n)
            fft_d = jnp.fft.fft(dees, n=n_conv, axis=-1)
            # Linear convolution with F_pq, summed over the first slot's key p. A
            # broadcast product fuses; an einsum would batch tiny matmuls over n.
            spec = jnp.sum(fft_d[:, None] * fft_f[:, :, None], axis=0)  # (q, i, n)
            conv = jnp.fft.ifft(spec, axis=-1)[..., m1 : m1 + n]
            # D_q(-eta) = conj(D_q(eta)) for real sources.
            cl = scale * jnp.real(jnp.einsum("qin,qjn->ij", conv, jnp.conj(dees)))
            return 0.5 * (cl + cl.T)

        return spectra_at

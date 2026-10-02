"""``Model``: one pure function from a parameter pytree to angular spectra."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import (
    DictKey,
    SequenceKey,
    register_dataclass,
    tree_flatten_with_path,
)

from corrtracers.cosmology.state import PLANCK18, Cosmology
from corrtracers.grids import Z_MIN, Grids
from corrtracers.integrate.base import Integrator
from corrtracers.params import format_path
from corrtracers.terms import Term
from corrtracers.tracers.base import Tracer


@partial(
    register_dataclass,
    data_fields=["signal", "noise", "ells"],
    meta_fields=["labels"],
)
@dataclass(frozen=True)
class Cl:
    """Angular power spectra.

    Attributes
    ----------
    signal
        ``(n_ell, n_obs, n_obs)`` signal spectra, beams included.
    noise
        ``(n_ell, n_obs)`` diagonal noise, added unconvolved.
    ells
        ``(n_ell,)`` multipoles.
    labels
        Observable labels such as ``"g[0]"`` (static).
    """

    signal: Array
    noise: Array
    ells: Array
    labels: tuple[str, ...]

    @property
    def total(self) -> Array:
        """Signal plus noise on the diagonal."""
        return self.signal + self.noise[:, :, None] * jnp.eye(self.signal.shape[-1])

    def __getitem__(self, pair: tuple[str, str]) -> Array:
        r"""Total spectrum :math:`C_\ell^{ab}` by label (host-side lookup)."""
        a, b = pair
        return self.total[:, self.labels.index(a), self.labels.index(b)]


def _is_term(node: Any) -> bool:
    return isinstance(node, Term)


def _flatten_slots(
    tracers: dict[str, list[Tracer]],
) -> tuple[tuple[Term, ...], np.ndarray, tuple[str, ...]]:
    """Slots (one per tracer term) from the tracer pytree, in observable order.

    ``tracers`` must have its groups in sorted order, as ``Model`` stores them:
    that is the order ``tree_flatten`` visits dict keys, so one flatten yields
    the slots in observable order.

    Returns
    -------
    terms
        The term of each slot.
    obs
        Observable index of each slot (sorted).
    labels
        Slot labels such as ``"g[3].terms.rsd"``.
    """
    assert list(tracers) == sorted(tracers)
    offsets = dict(zip(tracers, np.cumsum([0, *map(len, tracers.values())])))
    terms: list[Term] = []
    obs: list[int] = []
    labels: list[str] = []
    leaves, _ = tree_flatten_with_path(tracers, is_leaf=_is_term)
    for path, leaf in leaves:
        if not isinstance(leaf, Term):  # z, nz, bias and noise leaves
            continue
        group, idx = path[0], path[1]
        assert isinstance(group, DictKey) and isinstance(idx, SequenceKey)
        terms.append(leaf)
        obs.append(int(offsets[group.key]) + idx.idx)
        labels.append(format_path(path).lstrip("."))
    return tuple(terms), np.asarray(obs, dtype=int), tuple(labels)


def _split_terms(tracers: dict[str, list[Tracer]]) -> dict[str, list[Tracer]]:
    """One noiseless, single-term tracer per slot, in slot order.

    Groups keep their (sorted) order and each bin's terms their (sorted) order,
    so slot ``k`` of a model over the result is slot ``k`` of a model over
    ``tracers``.
    """
    return {
        g: [
            replace(t, terms={name: term}, noise=None)
            for t in ts
            for name, term in t.terms.items()
        ]
        for g, ts in tracers.items()
    }


class Model:
    r"""Angular-spectrum model over a set of tracers.

    ``Model`` holds structure and constants only and is not a pytree: close over
    it (``jax.jit(model.cl)``). Everything that depends on :math:`\theta` enters through
    ``params``.

    Parameters
    ----------
    tracers
        ``{group: [Tracer, ...]}``; one tracer per tomographic bin. Observables
        are labelled ``"{group}[{i}]"`` and ordered by sorted group name (the
        dict-key order of ``jax.tree_util``), then by bin, so the layout does
        not depend on insertion order.
    ells
        Multipoles.
    cosmology
        Static cosmology configuration (power-spectrum backend, ...).
    integrator
        :class:`~corrtracers.integrate.Limber` or
        :class:`~corrtracers.integrate.FFTLog`.
    fiducial
        Cosmological parameters fixing the quadrature grids only.
    n_chi, n_lna
        Sizes of the :math:`\chi` and ``ln a`` grids; ``n_chi`` defaults to the integrator's.
    ell_batch_size
        Multipoles processed at once. Each :math:`\ell` is reduced to its
        ``(n_obs, n_obs)`` spectra inside a ``jax.lax.map``, so peak memory scales
        with ``ell_batch_size * n_slots * n_k`` (times the number of tangents
        under ``jacfwd``), not with the number of multipoles.
    """

    def __init__(
        self,
        tracers: Mapping[str, Sequence[Tracer]],
        ells: Any,
        cosmology: Cosmology,
        integrator: Integrator,
        fiducial: Mapping[str, float] = PLANCK18,
        *,
        n_chi: int | None = None,
        n_lna: int = 2048,
        ell_batch_size: int = 32,
    ) -> None:
        if not jax.config.jax_enable_x64:
            raise RuntimeError(
                "corrtracers requires 64-bit precision; call "
                "`jax.config.update('jax_enable_x64', True)` before building a Model."
            )
        if "cosmo" in tracers:
            raise ValueError('"cosmo" is reserved and cannot name a tracer group')
        if ell_batch_size < 1:
            raise ValueError(f"ell_batch_size must be positive, got {ell_batch_size}")

        self.tracers = {g: list(tracers[g]) for g in sorted(tracers)}
        self.ells = np.asarray(ells, dtype=float)
        self.cosmology = cosmology
        self.integrator = integrator
        self.fiducial = dict(fiducial)
        self.ell_batch_size = int(ell_batch_size)

        observables: list[tuple[str, Tracer]] = [
            (f"{g}[{i}]", t) for g, ts in self.tracers.items() for i, t in enumerate(ts)
        ]
        self.labels = tuple(label for label, _ in observables)
        self._observables = [t for _, t in observables]
        self._groups = [g for g, ts in self.tracers.items() for _ in ts]
        self._indices = [i for ts in self.tracers.values() for i in range(len(ts))]

        self.slot_terms, self.slot_obs, self.slot_labels = _flatten_slots(self.tracers)
        # Window rows follow `Tracer.windows`, which iterates `tracer.terms`.
        window_order = [term for t in self._observables for term in t.terms.values()]
        assert len(window_order) == len(self.slot_terms) and all(
            a is b for a, b in zip(window_order, self.slot_terms)
        )
        self._ell_pref = np.stack(
            [t.ell_prefactor(self.ells) for t in self.slot_terms], axis=1
        )  # (n_ell, n_slots)

        self._n_chi, self._n_lna = n_chi, n_lna  # as given, for `_slot_model`
        self.grids = self._build_grids(n_chi, n_lna)

    def _build_grids(self, n_chi: int | None, n_lna: int) -> Grids:
        n_chi = n_chi or getattr(self.integrator, "n_chi", 2048)
        grids = Grids.background_only(n_lna)
        fid = {k: jnp.asarray(v) for k, v in self.fiducial.items()}
        state = self.cosmology(fid, grids)
        chi_star = float(state.chi_star)
        z_maxes = [t.z_max for t in self._observables]
        z_support = [z for z in z_maxes if z is not None]
        if len(z_support) < len(z_maxes):  # a tracer without n(z), e.g. CMB lensing
            chi_max = chi_star
        else:
            chi_max = min(float(state.chi(jnp.asarray(max(z_support)))), chi_star)
        chi_min = float(state.chi(jnp.asarray(Z_MIN)))
        grids = grids.with_chi(chi_min, chi_max, n_chi)
        if hasattr(self.integrator, "prepare"):
            grids = self.integrator.prepare(grids)
        return grids

    def default_params(self) -> dict:
        """Fiducial parameter pytree: ``{"cosmo": {...}, group: [dict, ...]}``."""
        params: dict = {"cosmo": {**PLANCK18, "fNL": 0.0}}
        for g, ts in self.tracers.items():
            params[g] = [t.default_params() for t in ts]
        return params

    def cl(self, params: Mapping[str, Any]) -> Cl:
        """Angular spectra for ``params`` (pure; jit/grad/vmap-safe)."""
        limber = bool(getattr(self.integrator, "is_limber", False))
        state = self.cosmology(params["cosmo"], self.grids)
        chi = jnp.asarray(self.grids.chi)
        ells = jnp.asarray(self.ells)

        windows, noise, beams = [], [], []
        for tracer, group, i in zip(self._observables, self._groups, self._indices):
            p = params[group][i]
            windows.append(tracer.windows(chi, state, p, limber=limber))
            noise.append(tracer.noise_spectrum(ells, state, p))
            beams.append(tracer.beam_at(ells))
        win = jnp.concatenate(windows, axis=0)

        source_at, dlnk = self.integrator.source_fn(
            win, self.slot_terms, state, self.ells, self.grids
        )
        slot_obs = jnp.asarray(self.slot_obs)
        n_obs = len(self.labels)

        def one_ell(ell: Array, pref: Array) -> Array:
            src, k = source_at(ell)  # (n_slots, n_k), (n_k,)
            # Sum each tracer's terms before squaring: the k integral is bilinear,
            # so this equals mixing the slot x slot spectra, at O(n_obs^2) per ell.
            obs = jax.ops.segment_sum(
                src * pref[:, None],
                slot_obs,
                num_segments=n_obs,
                indices_are_sorted=True,
            )
            # Trapezoid weights on the uniform ln k grid.
            w = jnp.full(k.shape[-1], dlnk).at[jnp.array([0, -1])].multiply(0.5)
            weight = 4.0 * jnp.pi * state.primordial(k) * w
            return jnp.einsum("ik,jk->ij", obs * weight, obs)

        # Only the (n_obs, n_obs) spectra leave the map, never the sources.
        signal = jax.lax.map(
            lambda xs: one_ell(*xs),  # lax.map passes the slice as one pytree
            (ells, jnp.asarray(self._ell_pref)),
            batch_size=min(self.ell_batch_size, len(self.ells)),
        )
        beam = jnp.stack(beams, axis=1)
        signal = signal * beam[:, :, None] * beam[:, None, :]
        return Cl(
            signal=signal,
            noise=jnp.stack(noise, axis=1),
            ells=ells,
            labels=self.labels,
        )

    @cached_property
    def _slot_model(self) -> Model:
        """Model over :func:`_split_terms`: one observable per slot, same grids."""
        # Grid setup is host-side; keep it eager when first reached under `jit`.
        with jax.ensure_compile_time_eval():
            slot = Model(
                _split_terms(self.tracers),
                self.ells,
                self.cosmology,
                self.integrator,
                self.fiducial,
                n_chi=self._n_chi,
                n_lna=self._n_lna,
                ell_batch_size=self.ell_batch_size,
            )
        # Splitting keeps each tracer's z_max, hence the chi grid.
        assert np.array_equal(np.asarray(slot.grids.chi), np.asarray(self.grids.chi))
        assert np.array_equal(slot.slot_obs, np.arange(len(self.slot_labels)))
        return slot

    def _slot_params(self, params: Mapping[str, Any]) -> dict:
        """``params`` with each bin's entry repeated once per term."""
        slot_params: dict = {"cosmo": params["cosmo"]}
        for g, ts in self.tracers.items():
            slot_params[g] = [params[g][i] for i, t in enumerate(ts) for _ in t.terms]
        return slot_params

    def cl_slots(self, params: Mapping[str, Any]) -> Cl:
        r"""Slot-level (per-term) spectra for ``params``.

        Each tracer's terms are kept apart instead of summed, so the result
        holds every term-by-term contribution (density, RSD, density-RSD, ...).
        Summed over the slots of each observable they give the signal of
        :meth:`cl`:

        .. math::

            \sum_{a \in i} \sum_{b \in j} C_\ell^{ab} = C_\ell^{ij}.

        The spectra are :meth:`cl` of a model with one single-term tracer per
        slot, so beams (per tracer) and integrators behave exactly as in
        :meth:`cl`. Noise is left out. The first call builds and caches that
        model, and each jit compiles it separately; this is a diagnostic and
        plotting path, not meant for ``jacfwd``.

        Parameters
        ----------
        params
            Parameter pytree, as for :meth:`cl`.

        Returns
        -------
        Cl
            ``signal`` of shape ``(n_ell, n_slots, n_slots)``, zero ``noise`` of
            shape ``(n_ell, n_slots)`` and ``labels`` equal to
            :attr:`slot_labels` (``"g[3].terms.rsd"``). Select slots by glob
            with :func:`corrtracers.select`.
        """
        cl = self._slot_model.cl(self._slot_params(params))
        return replace(cl, labels=self.slot_labels)

"""``Model``: one pure function from a parameter pytree to angular spectra."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.tree_util import register_dataclass, tree_flatten_with_path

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


def _is_tracer(node: Any) -> bool:
    return isinstance(node, Tracer)


def _flatten_slots(
    labels: Sequence[str], observables: Sequence[Tracer]
) -> tuple[tuple[Term, ...], npt.NDArray, tuple[str, ...]]:
    """Slots (one per tracer term) of the observables, in observable order.

    Returns
    -------
    terms
        The term of each slot.
    obs
        Observable index of each slot (sorted).
    slot_labels
        Slot labels such as ``"g[3].terms.rsd"``.
    """
    terms: list[Term] = []
    obs: list[int] = []
    slot_labels: list[str] = []
    for i, (label, tracer) in enumerate(zip(labels, observables)):
        for name, term in tracer.terms.items():  # sorted by `canonical_terms`
            terms.append(term)
            obs.append(i)
            slot_labels.append(f"{label}.terms.{name}")
    return tuple(terms), np.asarray(obs, dtype=int), tuple(slot_labels)


def _split_terms(tracers: Any) -> Any:
    """One noiseless, single-term tracer per slot, in slot order.

    Each tracer becomes ``{name: tracer}`` with its terms in (sorted) key order,
    which is the order ``tree_flatten`` visits them, so slot ``k`` of a model
    over the result is slot ``k`` of a model over ``tracers``.
    """
    return jax.tree.map(
        lambda t: {
            name: replace(t, terms={name: term}, noise=None)
            for name, term in t.terms.items()
        },
        tracers,
        is_leaf=_is_tracer,
    )


class Model:
    r"""Angular-spectrum model over a set of tracers.

    ``Model`` holds structure and constants only and is not a pytree: close over
    it (``jax.jit(model.cl)``). Everything that depends on :math:`\theta` enters through
    ``params``.

    Parameters
    ----------
    tracers
        Any pytree whose leaves are :class:`~corrtracers.Tracer` (for example
        ``{"lsst": [g0, g1], "cmb": kappa}``). Observables are labelled by the
        leaf's path (``"lsst[0]"``, ``"cmb"``) and ordered as ``tree_flatten``
        visits them (dict keys sorted), so the layout does not depend on
        insertion order. A bare ``Tracer`` has no path and is rejected.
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
        under ``jacfwd``), not with the number of multipoles. The map body is
        checkpointed, so reverse mode (``grad``) keeps the same bound: it stores
        only each batch's inputs and recomputes the sources on the backward
        sweep, at the cost of about one extra forward pass.
    """

    def __init__(
        self,
        tracers: Any,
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
        if ell_batch_size < 1:
            raise ValueError(f"ell_batch_size must be positive, got {ell_batch_size}")

        self.tracers = tracers
        self.ells = np.asarray(ells, dtype=float)
        self.cosmology = cosmology
        self.integrator = integrator
        self.fiducial = dict(fiducial)
        self.ell_batch_size = int(ell_batch_size)

        leaves, self._treedef = tree_flatten_with_path(tracers, is_leaf=_is_tracer)
        if not leaves:
            raise ValueError("tracers must contain at least one Tracer")
        self.labels = tuple(format_path(path).lstrip(".") for path, _ in leaves)
        for label, (_, leaf) in zip(self.labels, leaves):
            if not isinstance(leaf, Tracer):
                raise TypeError(
                    f"tracers leaf {label!r} must be a Tracer, got {type(leaf).__name__}"
                )
        if not all(self.labels):
            raise ValueError(
                "a Tracer needs a path to label it; wrap it, e.g. {'cmb': tracer}"
            )
        self._observables = [leaf for _, leaf in leaves]

        self.slot_terms, self.slot_obs, self.slot_labels = _flatten_slots(
            self.labels, self._observables
        )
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
        """Fiducial parameters: ``{"cosmo": {...}, "tracers": <tree like tracers>}``."""
        return {
            "cosmo": {**PLANCK18, "fNL": 0.0},
            "tracers": jax.tree.map(
                lambda t: t.default_params(), self.tracers, is_leaf=_is_tracer
            ),
        }

    def cl(self, params: Mapping[str, Any]) -> Cl:
        """Angular spectra for ``params`` (pure; jit/grad/vmap-safe)."""
        limber = bool(getattr(self.integrator, "is_limber", False))
        state = self.cosmology(params["cosmo"], self.grids)
        chi = jnp.asarray(self.grids.chi)
        ells = jnp.asarray(self.ells)

        # Raises a structure-mismatch error if `params["tracers"]` is not shaped
        # like `tracers`.
        tracer_params = self._treedef.flatten_up_to(params["tracers"])
        windows, noise, beams = [], [], []
        for tracer, p in zip(self._observables, tracer_params):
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

        # Only the (n_obs, n_obs) spectra leave the map, never the sources. Under
        # reverse mode the checkpoint keeps only each batch's inputs and recomputes
        # the body on the backward sweep, instead of storing every batch's residuals.
        signal = jax.lax.map(
            # lax.map passes the slice as one pytree
            jax.checkpoint(lambda xs: one_ell(*xs), prevent_cse=False),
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
        """``params`` with each tracer's entry repeated once per term."""
        split = jax.tree.map(
            lambda t, p: {name: p for name in t.terms},
            self.tracers,
            params["tracers"],
            is_leaf=_is_tracer,
        )
        return {"cosmo": params["cosmo"], "tracers": split}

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

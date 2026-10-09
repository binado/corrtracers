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
        Each owns its :math:`\chi` grid and ``ell_batch_size``.
    fiducial
        Cosmological parameters fixing the background grid and ``chi_range`` only.
    n_lna
        Size of the ``ln a`` grid for the background and growth.
    """

    def __init__(
        self,
        tracers: Any,
        ells: Any,
        cosmology: Cosmology,
        integrator: Integrator,
        fiducial: Mapping[str, float] = PLANCK18,
        *,
        n_lna: int = 2048,
    ) -> None:
        if not jax.config.jax_enable_x64:
            raise RuntimeError(
                "corrtracers requires 64-bit precision; call "
                "`jax.config.update('jax_enable_x64', True)` before building a Model."
            )
        self.tracers = tracers
        self.ells = np.asarray(ells, dtype=float)
        self.cosmology = cosmology
        self.integrator = integrator
        self.fiducial = dict(fiducial)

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
        self._terms = tuple(tuple(t.terms.values()) for t in self._observables)

        self._n_lna = n_lna  # as given, for `_slot_model`
        self.grids = Grids.background_only(n_lna)
        self.chi_range = self._chi_range()

    def _chi_range(self) -> tuple[float, float]:
        r""":math:`(\chi_{\min}, \chi_{\max})` covering every window, at the fiducial."""
        fid = {k: jnp.asarray(v) for k, v in self.fiducial.items()}
        state = self.cosmology(fid, self.grids)
        chi_star = float(state.chi_star)
        chi_maxes = [t.chi_max(state) for t in self._observables]
        chi_support = [chi for chi in chi_maxes if chi is not None]
        if len(chi_support) < len(chi_maxes):  # a tracer without n(z), e.g. CMB lensing
            chi_max = chi_star
        else:
            chi_max = min(max(chi_support), chi_star)
        chi_min = float(state.chi(jnp.asarray(Z_MIN)))
        return chi_min, chi_max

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
        state = self.cosmology(params["cosmo"], self.grids)
        ells = jnp.asarray(self.ells)

        # Raises a structure-mismatch error if `params["tracers"]` is not shaped
        # like `tracers`.
        tracer_params = self._treedef.flatten_up_to(params["tracers"])
        noise = [
            t.noise_spectrum(ells, state, p)
            for t, p in zip(self._observables, tracer_params)
        ]
        beams = [t.beam_at(ells) for t in self._observables]

        def windows(chi: Array, limber: bool) -> list[Array]:
            return [
                t.windows(chi, state, p, limber=limber)
                for t, p in zip(self._observables, tracer_params)
            ]

        signal = self.integrator.spectra(
            self._terms, windows, self.ells, self.chi_range, state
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
        """Model over :func:`_split_terms`: one observable per slot, same chi range."""
        # Grid setup is host-side; keep it eager when first reached under `jit`.
        with jax.ensure_compile_time_eval():
            slot = Model(
                _split_terms(self.tracers),
                self.ells,
                self.cosmology,
                self.integrator,
                self.fiducial,
                n_lna=self._n_lna,
            )
        # Splitting keeps each tracer's chi support, hence the chi range.
        assert slot.chi_range == self.chi_range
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

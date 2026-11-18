"""``Model``: one pure function from a parameter pytree to angular spectra."""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property, partial
from typing import Any, Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.integrate.base import Integrator
from corrtracers.params import check_label
from corrtracers.terms import TERMS
from corrtracers.tracers.base import Tracer
from corrtracers.transfers import LinearFields, linear_fields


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
        ``(n_ell, n_obs, n_obs)`` signal spectra.
    noise
        ``(n_ell, n_obs)`` diagonal noise.
    ells
        ``(n_ell,)`` multipoles.
    labels
        Observable labels such as ``"lsst_0"`` (static).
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


def _flatten_slots(
    observables: Sequence[Tracer],
) -> tuple[tuple[str, ...], npt.NDArray, tuple[str, ...]]:
    """Slots (one per tracer term) of the observables, in observable order.

    Returns
    -------
    terms
        The term name of each slot.
    obs
        Observable index of each slot (sorted).
    slot_labels
        Slot labels such as ``"lsst_3.rsd"``.
    """
    terms: list[str] = []
    obs: list[int] = []
    slot_labels: list[str] = []
    for i, tracer in enumerate(observables):
        for name in tracer.terms:
            terms.append(name)
            obs.append(i)
            slot_labels.append(f"{tracer.label}.{name}")
    return tuple(terms), np.asarray(obs, dtype=int), tuple(slot_labels)


def _slot_label(label: str, term: str) -> str:
    """Internal label of a slot tracer; dots are not valid in labels."""
    return f"{label}__{term}"


def _split_terms(tracers: Sequence[Tracer]) -> list[Tracer]:
    """One noiseless, single-term tracer per slot, in slot order.

    Slot ``k`` of a model over the result is slot ``k`` of a model over
    ``tracers``. Each is labelled ``"{label}__{term}"``.
    """
    return [
        replace(t.only(name), label=_slot_label(t.label, name))
        for t in tracers
        for name in t.terms
    ]


#: A window may reach this fraction of its maximum at ``zmax`` before the model objects.
_EDGE_TOLERANCE = 1e-6


def _supported_windows(
    tracer: Tracer,
    chi: Array,
    edge: Array,
    cosmology: Perturbations,
    p: Any,
    fnl: ArrayLike,
) -> Array:
    r"""``(n_terms, n_chi)`` windows of ``tracer``, zero beyond the distance ``edge``.

    FFTLog pads beyond the grid, potentially past the horizon. The windows are
    evaluated only up to ``edge`` (the comoving distance of the integrator's
    ``zmax``, where the background is invertible) and zero padding.
    """
    inside = chi <= edge
    out = tracer.windows(jnp.minimum(chi, edge), cosmology, p, fnl)
    return jnp.stack([jnp.where(inside, out[name], 0.0) for name in tracer.terms])


class Model:
    r"""Angular-spectrum model over a set of tracers.

    ``Model`` holds structure and constants only and is not a pytree: close over
    it (``jax.jit(model.cl)``). Everything that depends on :math:`\theta` enters through
    ``params``.

    Parameters
    ----------
    tracers
        Sequence of :class:`~corrtracers.Tracer`, for example ``[g0, g1, kappa]``.
        Each carries a unique ``label`` (``"lsst_0"``, ``"cmb"``) that names the
        observable and keys its entry in ``params["tracers"]``. Observables are
        ordered as in the sequence. Slot labels are ``"lsst_0.density"``.
    ells
        Multipoles.
    cosmology
        Factory receiving ``params["cosmo"]`` unchanged and returning native
        cosmograd perturbations. Flat geometry and scale-independent growth
        are assumed. CosmoPower growth is valid only through z=5;
        CosmoPower with CMB lensing is unsupported.
    integrator
        :class:`~corrtracers.integrate.Limber` or
        :class:`~corrtracers.integrate.FFTLog`.
        Each owns its redshift range ``[zmin, zmax]`` (which must cover every
        window), :math:`\chi` grid and ``ell_batch_size``.
    fiducial
        Cosmological defaults, also fixing the fiducial ``chi_range``: the
        comoving distances of the integrator's ``zmin`` and ``zmax``.
    k_range
        Explicit trusted power-spectrum range in 1/Mpc.
    """

    def __init__(
        self,
        tracers: Sequence[Tracer],
        ells: Any,
        cosmology: Callable[[Mapping[str, ArrayLike]], Perturbations],
        integrator: Integrator,
        fiducial: Mapping[str, ArrayLike],
        *,
        k_range: tuple[float, float],
        _check_terms: bool = True,
    ) -> None:
        if not jax.config.jax_enable_x64:
            raise RuntimeError(
                "corrtracers requires 64-bit precision; call "
                "`jax.config.update('jax_enable_x64', True)` before building a Model."
            )
        self.tracers = tuple(tracers)
        self.ells = np.asarray(ells, dtype=float)
        self.cosmology = cosmology
        self.integrator = integrator
        self.fiducial = dict(fiducial)

        if not self.tracers:
            raise ValueError("tracers must contain at least one Tracer")
        for t in self.tracers:
            if not isinstance(t, Tracer):
                raise TypeError(
                    f"tracers must be Tracer instances, got {type(t).__name__}"
                )
            check_label(t.label)
        self.labels = tuple(t.label for t in self.tracers)
        duplicates = sorted({x for x in self.labels if self.labels.count(x) > 1})
        if duplicates:
            raise ValueError(f"duplicate tracer labels: {duplicates}")
        for label, tracer in zip(self.labels, self.tracers):
            if not tracer.terms:
                raise ValueError(f"tracer {label!r} has no terms")
            unknown = sorted(set(tracer.terms) - set(TERMS))
            if unknown:
                raise ValueError(
                    f"tracer {label!r} has terms {unknown} missing from corrtracers.terms.TERMS"
                )

        self.slot_terms, self.slot_obs, self.slot_labels = _flatten_slots(self.tracers)
        self._terms = tuple(t.terms for t in self.tracers)

        self.k_range = k_range
        self.chi_range = self._chi_range()
        if _check_terms:
            self._check_term_keys()
            self._check_support()

    def _check_term_keys(self) -> None:
        """Raise if a tracer's ``windows``, ``ell_factors`` or ``transfers`` keys differ from its ``terms``."""
        cosmology = self.cosmology(self.fiducial)
        fiducial_tracers = self._tracer_params(self.default_params())
        chi = jnp.linspace(*self.chi_range, 8)
        k = jnp.geomspace(*self.k_range, 8)
        for label, t, p in zip(self.labels, self.tracers, fiducial_tracers):
            outputs = {
                "windows": jax.eval_shape(lambda: t.windows(chi, cosmology, p, 0.0)),
                "ell_factors": jax.eval_shape(lambda: t.ell_factors(2.0, p)),
                "transfers": jax.eval_shape(
                    lambda: t.transfers(
                        linear_fields(cosmology, k, self.k_range), cosmology
                    )
                ),
            }
            for method, out in outputs.items():
                if set(out) != set(t.terms):
                    raise ValueError(
                        f"tracer {label!r}: {method}() returned keys {sorted(out)}, "
                        f"expected its terms {list(t.terms)}"
                    )

    def _check_support(self) -> None:
        r"""Raise if a window has not vanished at ``zmax`` at the fiducial cosmology."""
        cosmology = self.cosmology(self.fiducial)
        chi = jnp.geomspace(*self.chi_range, 512)
        fiducial_tracers = self._tracer_params(self.default_params())
        for label, t, p in zip(self.labels, self.tracers, fiducial_tracers):
            windows = t.windows(chi, cosmology, p, 1.0)
            for name in t.terms:
                w = np.abs(np.asarray(windows[name]))
                if w[-1] > _EDGE_TOLERANCE * w.max():
                    raise ValueError(
                        f"tracer {label!r}, term {name!r}: the window is "
                        f"{w[-1] / w.max():.1e} of its maximum at "
                        f"zmax={self.integrator.zmax}; raise the integrator's zmax"
                    )

    def _chi_range(self) -> tuple[float, float]:
        r""":math:`(\chi_{\min}, \chi_{\max})` of the integrator's redshift range, at the fiducial."""
        bg = self.cosmology(self.fiducial).background
        z = jnp.asarray([self.integrator.zmin, self.integrator.zmax])
        chi_min, chi_max = (float(x) for x in bg.comoving_distance(z))
        return chi_min, chi_max

    def default_params(self) -> dict:
        """Fiducial parameters: ``{"cosmo": {...}, "fNL": 0.0, "tracers": ...}``."""
        return {
            "cosmo": dict(self.fiducial),
            "fNL": 0.0,
            "tracers": {t.label: t.default_params() for t in self.tracers},
        }

    def _tracer_params(self, params: Mapping[str, Any]) -> list[Any]:
        """Per-tracer entries of ``params["tracers"]``, in tracer order."""
        entries = params["tracers"]
        missing = [x for x in self.labels if x not in entries]
        extra = sorted(set(entries) - set(self.labels))
        if missing or extra:
            raise KeyError(
                f"params['tracers'] must be keyed by the tracer labels "
                f"{list(self.labels)}; missing {missing}, unexpected {extra}"
            )
        return [entries[x] for x in self.labels]

    def cl(self, params: Mapping[str, Any]) -> Cl:
        """Angular spectra for ``params`` (pure; jit/grad/vmap-safe)."""
        cosmology = self.cosmology(params["cosmo"])
        ells = jnp.asarray(self.ells)

        tracer_params = self._tracer_params(params)
        noise = [
            t.noise_spectrum(ells, cosmology, p)
            for t, p in zip(self.tracers, tracer_params)
        ]

        fnl = params["fNL"]
        edge = cosmology.background.comoving_distance(self.integrator.zmax)

        def windows(chi: Array) -> list[Array]:
            return [
                _supported_windows(t, chi, edge, cosmology, p, fnl)
                for t, p in zip(self.tracers, tracer_params)
            ]

        def transfers(fields: LinearFields) -> list[Array]:
            return [
                jnp.stack([out[name] for name in t.terms])
                for t in self.tracers
                for out in [t.transfers(fields, cosmology)]
            ]

        pref = self._ell_factors(tracer_params, ells)
        signal = self.integrator.spectra(
            self._terms,
            windows,
            transfers,
            pref,
            self.ells,
            self.chi_range,
            cosmology,
            self.k_range,
        )
        return Cl(
            signal=signal,
            noise=jnp.stack(noise, axis=1),
            ells=ells,
            labels=self.labels,
        )

    def _ell_factors(self, tracer_params: Sequence[Any], ells: Array) -> Array:
        r"""The terms' :math:`\ell` factors, ``(n_ell, n_slots)`` in slot order."""
        columns = []
        for t, p in zip(self.tracers, tracer_params):
            factors = jax.vmap(lambda ell, t=t, p=p: t.ell_factors(ell, p))(ells)
            columns += [factors[name] for name in t.terms]
        return jnp.stack(columns, axis=1)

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
                k_range=self.k_range,
                # Derived from validated tracers; the check cannot trace under compile-time eval.
                _check_terms=False,
            )
        assert slot.chi_range == self.chi_range
        assert np.array_equal(slot.slot_obs, np.arange(len(self.slot_labels)))
        return slot

    def _slot_params(self, params: Mapping[str, Any]) -> dict:
        """``params`` with each tracer's entry repeated once per term."""
        split = {
            _slot_label(t.label, name): p
            for t, p in zip(self.tracers, self._tracer_params(params))
            for name in t.terms
        }
        return {**params, "tracers": split}

    def cl_slots(self, params: Mapping[str, Any]) -> Cl:
        r"""Slot-level (per-term) spectra for ``params``.

        Each tracer's terms are kept apart instead of summed, so the result
        holds every term-by-term contribution (density, RSD, density-RSD, ...).
        Summed over the slots of each observable they give the signal of
        :meth:`cl`:

        .. math::

            \sum_{a \in i} \sum_{b \in j} C_\ell^{ab} = C_\ell^{ij}.

        The spectra are :meth:`cl` of a model with one single-term tracer per
        slot, so :math:`\ell` factors and integrators behave exactly as in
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
            :attr:`slot_labels` (``"lsst_3.rsd"``). Select slots by glob
            with :func:`corrtracers.select`.
        """
        cl = self._slot_model.cl(self._slot_params(params))
        return replace(cl, labels=self.slot_labels)

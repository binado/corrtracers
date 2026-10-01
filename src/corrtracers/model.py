"""``Model``: one pure function from a parameter pytree to angular spectra."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.tree_util import register_dataclass

from corrtracers.cosmology.state import PLANCK18, Cosmology
from corrtracers.grids import Z_MIN, Grids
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


class Model:
    r"""Angular-spectrum model over a set of tracers.

    ``Model`` holds structure and constants only and is not a pytree: close over
    it (``jax.jit(model.cl)``). Everything that depends on :math:`\theta` enters through
    ``params``.

    Parameters
    ----------
    tracers
        ``{group: [Tracer, ...]}``; one tracer per tomographic bin. Observables
        are labelled ``"{group}[{i}]"`` in insertion order.
    ells
        Multipoles.
    cosmology
        Static cosmology configuration (power-spectrum backend, ...).
    integrator
        :class:`~corrtracers.integrate.Limber` (or FFTLog).
    fiducial
        Cosmological parameters fixing the quadrature grids only.
    n_chi, n_lna
        Sizes of the :math:`\chi` and ``ln a`` grids; ``n_chi`` defaults to the integrator's.
    """

    def __init__(
        self,
        tracers: Mapping[str, Sequence[Tracer]],
        ells: Any,
        cosmology: Cosmology,
        integrator: Any,
        fiducial: Mapping[str, float] = PLANCK18,
        *,
        n_chi: int | None = None,
        n_lna: int = 2048,
    ) -> None:
        if not jax.config.jax_enable_x64:
            raise RuntimeError(
                "corrtracers requires 64-bit precision; call "
                "`jax.config.update('jax_enable_x64', True)` before building a Model."
            )
        if "cosmo" in tracers:
            raise ValueError('"cosmo" is reserved and cannot name a tracer group')

        self.tracers = {g: list(ts) for g, ts in tracers.items()}
        self.ells = np.asarray(ells, dtype=float)
        self.cosmology = cosmology
        self.integrator = integrator
        self.fiducial = dict(fiducial)

        observables: list[tuple[str, Tracer]] = [
            (f"{g}[{i}]", t) for g, ts in self.tracers.items() for i, t in enumerate(ts)
        ]
        self.labels = tuple(label for label, _ in observables)
        self._observables = [t for _, t in observables]
        self._groups = [g for g, ts in self.tracers.items() for _ in ts]
        self._indices = [i for ts in self.tracers.values() for i in range(len(ts))]

        slot_obs = [i for i, t in enumerate(self._observables) for _ in t.terms]
        self.slot_terms = tuple(term for t in self._observables for term in t.terms)
        self.mixing = np.zeros((len(self._observables), len(slot_obs)))
        self.mixing[slot_obs, np.arange(len(slot_obs))] = 1.0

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

        src, k, dlnk = self.integrator.sources(
            win, self.slot_terms, state, self.ells, self.grids
        )
        # Trapezoid weights on the uniform ln k grid.
        w = jnp.full(k.shape[-1], dlnk).at[jnp.array([0, -1])].multiply(0.5)
        weight = 4.0 * jnp.pi * state.primordial(k) * w
        pair = jnp.einsum("lak,lbk->lab", src * weight[:, None, :], src)

        mix = jnp.asarray(self.mixing)
        signal = jnp.einsum("ia,lab,jb->lij", mix, pair, mix)
        beam = jnp.stack(beams, axis=1)
        signal = signal * beam[:, :, None] * beam[:, None, :]
        return Cl(
            signal=signal,
            noise=jnp.stack(noise, axis=1),
            ells=ells,
            labels=self.labels,
        )

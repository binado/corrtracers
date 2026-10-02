"""Gaussian-covariance Fisher matrix via forward-mode autodiff."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from corrtracers.model import Cl
from corrtracers.params import path_names, select


def _group(label: str) -> str:
    return label.split("[", 1)[0]


@dataclass(frozen=True)
class GaussianCovariance:
    """Sky fractions and multipole ranges for a Gaussian-covariance Fisher matrix.

    Both are resolved against ``Cl.labels``, whose group is the label's prefix
    (``"g"`` for ``"g[2]"``).

    Parameters
    ----------
    f_sky
        One value for all observables or a ``{group: f_sky}`` mapping. A pair
        uses the smaller of its two observables' values.
    ell_ranges
        ``{key: (ell_min, ell_max)}``, inclusive, keyed by observable label
        (``"g[2]"``) or group (``"g"``). An observable uses its label's range,
        else its group's, else every multipole. Keys of groups absent from
        ``Cl.labels`` are ignored, so one instance serves spectra sliced to a
        subset of groups.

    Raises
    ------
    ValueError
        From :meth:`resolve_ell_ranges` (hence :meth:`pair_mask` and
        :func:`fisher`), if a key names a label that does not exist in a
        group that does (e.g. ``"g[5]"`` with five galaxy bins).
    """

    f_sky: float | Mapping[str, float]
    ell_ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def f_sky_vector(self, labels: tuple[str, ...]) -> np.ndarray:
        if isinstance(self.f_sky, Mapping):
            missing = sorted({_group(lbl) for lbl in labels} - set(self.f_sky))
            if missing:
                raise ValueError(f"f_sky has no entry for group(s) {missing}")
            f = np.array([self.f_sky[_group(lbl)] for lbl in labels], dtype=float)
        else:
            f = np.full(len(labels), float(self.f_sky))
        if not (np.all(np.isfinite(f)) and np.all((f > 0) & (f <= 1))):
            raise ValueError(f"f_sky must be finite and in (0, 1], got {f}")
        return f

    def f_sky_matrix(self, labels: tuple[str, ...]) -> np.ndarray:
        """``min(f_i, f_j)`` for every observable pair."""
        f = self.f_sky_vector(labels)
        return np.minimum(f[:, None], f[None, :])

    def resolve_ell_ranges(self, labels: tuple[str, ...]) -> list[tuple[float, float]]:
        """``(ell_min, ell_max)`` of each observable: by label, else group, else all."""
        groups = {_group(lbl) for lbl in labels}
        unknown = sorted(
            key
            for key in self.ell_ranges
            if key not in labels and key not in groups and _group(key) in groups
        )
        if unknown:
            raise ValueError(
                f"ell_ranges has no observable(s) {unknown}; labels are {labels}"
            )
        everything = (-np.inf, np.inf)
        return [
            self.ell_ranges.get(lbl, self.ell_ranges.get(_group(lbl), everything))
            for lbl in labels
        ]

    def pair_mask(self, ells: ArrayLike, labels: tuple[str, ...]) -> Array:
        r"""Boolean ``(n_ell, n_obs, n_obs)``: both observables active at :math:`\ell`."""
        ells = jnp.asarray(ells)
        active = []
        for lo, hi in self.resolve_ell_ranges(labels):
            active.append((ells >= lo) & (ells <= hi))
        act = jnp.stack(active, axis=1)
        return act[:, :, None] & act[:, None, :]


@dataclass(frozen=True)
class FisherResult:
    """Fisher matrix with parameter names."""

    matrix: np.ndarray
    names: tuple[str, ...]

    def covariance(self) -> np.ndarray:
        return np.linalg.inv(self.matrix)

    def errors(self) -> dict[str, float]:
        r"""Marginalised :math:`1\sigma` errors."""
        return dict(zip(self.names, np.sqrt(np.diag(self.covariance()))))

    def _subset(self, keep: np.ndarray) -> tuple[np.ndarray, tuple[str, ...]]:
        idx = np.flatnonzero(keep)
        return idx, tuple(self.names[i] for i in idx)

    def marginalize(self, *globs: str) -> FisherResult:
        """Marginalise over the parameters matching ``globs``."""
        idx, names = self._subset(~select(self.names, *globs))
        cov = self.covariance()[np.ix_(idx, idx)]
        return FisherResult(np.linalg.inv(cov), names)

    def fix(self, *globs: str) -> FisherResult:
        """Hold the parameters matching ``globs`` fixed (drop rows and columns)."""
        idx, names = self._subset(~select(self.names, *globs))
        return FisherResult(self.matrix[np.ix_(idx, idx)], names)

    def add_prior(self, sigmas: Mapping[str, float]) -> FisherResult:
        r"""Add independent Gaussian priors mapping names to :math:`\sigma`."""
        matrix = self.matrix.copy()
        for name, sigma in sigmas.items():
            matrix[self.names.index(name), self.names.index(name)] += 1.0 / sigma**2
        return FisherResult(matrix, self.names)

    def to_file(self, path: str | Path) -> None:
        np.savez(path, matrix=self.matrix, names=np.array(self.names))

    @classmethod
    def from_file(cls, path: str | Path) -> FisherResult:
        with np.load(path) as data:
            return cls(data["matrix"], tuple(str(n) for n in data["names"]))


def fisher(
    cl_fn: Callable[..., Cl],
    theta: Any,
    cov: GaussianCovariance,
    *,
    differentiate_noise: bool = True,
) -> FisherResult:
    r"""Fisher matrix

    .. math::

        F_{ab} = \sum_\ell (\ell+1/2) \sum_{rc} f_{rc}
            (C^{-1}\partial_a C)_{rc}\, (C^{-1}\partial_b C)_{cr}.

    The free parameters are exactly the leaves of ``theta``; everything else is a
    constant closed over by ``cl_fn``. Derivatives come from one ``jax.jacfwd``
    and the whole computation is a single ``jax.jit``.

    Observables outside their :math:`\ell` range are removed by identity padding of ``C``
    and zero padding of :math:`\partial C` so that shapes stay fixed.

    Parameters
    ----------
    cl_fn
        ``theta -> Cl``.
    theta
        Pytree of free parameters (the expansion point).
    cov
        Sky fractions and multipole ranges.
    differentiate_noise
        If ``False`` the noise is held constant under differentiation
        (``stop_gradient``), as in corrtracers v0.
    """
    flat, unravel = ravel_pytree(theta)
    names = path_names(theta)
    labels = jax.eval_shape(cl_fn, theta).labels
    f_sky = jnp.asarray(cov.f_sky_matrix(labels))
    n_obs = len(labels)

    def total_and_ells(x: Array) -> tuple[Array, tuple[Array, Array]]:
        cl = cl_fn(unravel(x))
        noise = cl.noise if differentiate_noise else jax.lax.stop_gradient(cl.noise)
        total = cl.signal + noise[:, :, None] * jnp.eye(n_obs)
        return total, (total, cl.ells)

    @jax.jit
    def compute(x: Array) -> Array:
        jac, (total, ells) = jax.jacfwd(total_and_ells, has_aux=True)(x)
        mask = cov.pair_mask(ells, labels)
        c = jnp.where(mask, total, jnp.eye(n_obs))
        dc = jnp.where(mask[..., None], jac, 0.0)
        a = jnp.einsum("lij,ljkp->likp", jnp.linalg.inv(c), dc)
        return jnp.einsum("l,rc,lrca,lcrb->ab", ells + 0.5, f_sky, a, a)

    return FisherResult(np.asarray(compute(flat)), names)

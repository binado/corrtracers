"""Gaussian-covariance Fisher matrix via forward-mode autodiff."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from corrtracers.model import Cl
from corrtracers.params import path_names, select


def _is_prefix(key: str, label: str) -> bool:
    """``key`` is ``label`` or a path prefix of it (``"lsst"`` of ``"lsst.g[0]"``)."""
    return label == key or label.startswith((key + ".", key + "["))


def _best_key(label: str, keys: Iterable[str]) -> str | None:
    """The longest of ``keys`` that is a path prefix of ``label``, if any."""
    matches = [key for key in keys if _is_prefix(key, label)]
    return max(matches, key=lambda key: len(key)) if matches else None


def _parent(key: str) -> str | None:
    """``key`` without its last path segment (``"lsst.g[5]"`` -> ``"lsst.g"``)."""
    cut = max(key.rfind("."), key.rfind("["))
    return key[:cut] if cut > 0 else None


@dataclass(frozen=True)
class GaussianCovariance:
    """Sky fractions and multipole ranges for a Gaussian-covariance Fisher matrix.

    Both are resolved against ``Cl.labels``, which are pytree paths of the
    tracers (``"g[2]"``, ``"lsst.g[0]"``, ``"cmb"``). A key applies to a label
    if it is the label or a path prefix of it (``"lsst"`` and ``"lsst.g"`` both
    cover ``"lsst.g[0]"``); the longest matching key wins.

    Parameters
    ----------
    f_sky
        One value for all observables or a ``{path prefix: f_sky}`` mapping. A pair
        uses the smaller of its two observables' values.
    ell_ranges
        ``{key: (ell_min, ell_max)}``, inclusive, keyed by observable label
        (``"g[2]"``) or path prefix (``"g"``). An observable uses the range of
        its longest matching key, else every multipole. Keys under a prefix
        absent from ``Cl.labels`` are ignored, so one instance serves spectra
        sliced to a subset of observables.

    Raises
    ------
    ValueError
        From :meth:`resolve_ell_ranges` (hence :meth:`pair_mask` and
        :func:`fisher`), if a key names a label that does not exist in a
        prefix that does (e.g. ``"g[5]"`` with five galaxy bins).
    """

    f_sky: float | Mapping[str, float]
    ell_ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)

    def f_sky_vector(self, labels: tuple[str, ...]) -> npt.NDArray:
        if isinstance(self.f_sky, (int, float, np.floating)):
            f = np.full(len(labels), float(self.f_sky))
        else:
            f_values = []
            missing = []
            for lbl in labels:
                key = _best_key(lbl, self.f_sky)
                if key is None:
                    missing.append(lbl)
                else:
                    f_values.append(self.f_sky[key])
            if missing:
                raise ValueError(f"f_sky has no entry for observable(s) {missing}")
            f = np.array(f_values, dtype=float)
        if not (np.all(np.isfinite(f)) and np.all((f > 0) & (f <= 1))):
            raise ValueError(f"f_sky must be finite and in (0, 1], got {f}")
        return f

    def f_sky_matrix(self, labels: tuple[str, ...]) -> npt.NDArray:
        """``min(f_i, f_j)`` for every observable pair."""
        f = self.f_sky_vector(labels)
        return np.minimum(f[:, None], f[None, :])

    def resolve_ell_ranges(self, labels: tuple[str, ...]) -> list[tuple[float, float]]:
        """``(ell_min, ell_max)`` of each observable: longest matching key, else all."""

        def present(prefix: str | None) -> bool:
            return prefix is not None and any(_is_prefix(prefix, lbl) for lbl in labels)

        unknown = sorted(
            key
            for key in self.ell_ranges
            if key not in labels
            and present(_parent(key))
            and not any(_is_prefix(key, lbl) for lbl in labels)
        )
        if unknown:
            raise ValueError(
                f"ell_ranges has no observable(s) {unknown}; labels are {labels}"
            )
        everything = (-np.inf, np.inf)
        ranges = []
        for lbl in labels:
            key = _best_key(lbl, self.ell_ranges)
            ranges.append(everything if key is None else self.ell_ranges[key])
        return ranges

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

    matrix: npt.NDArray
    names: tuple[str, ...]

    def covariance(self) -> npt.NDArray:
        return np.linalg.inv(self.matrix)

    def errors(self) -> dict[str, float]:
        r"""Marginalised :math:`1\sigma` errors."""
        return dict(zip(self.names, np.sqrt(np.diag(self.covariance()))))

    def _subset(self, keep: npt.NDArray) -> tuple[npt.NDArray, tuple[str, ...]]:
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


def observable_mask(
    labels: tuple[str, ...], observables: str | Sequence[str] | None
) -> npt.NDArray:
    """Boolean ``(n_obs,)``: the labels matching the ``observables`` globs.

    ``None`` keeps every label; a glob set matching none of them raises
    ``ValueError``.
    """
    if observables is None:
        return np.ones(len(labels), dtype=bool)
    globs = (observables,) if isinstance(observables, str) else tuple(observables)
    keep = select(labels, *globs)
    if not keep.any():
        raise ValueError(f"observables {globs} match none of the labels {labels}")
    return keep


_Jacobian = tuple[Array, Array, Array, tuple[str, ...], tuple[str, ...]]


def jacobian(
    cl_fn: Callable[..., Cl],
    theta: Any,
    *,
    differentiate_noise: bool = True,
) -> _Jacobian:
    r"""Total spectra and their derivatives with respect to the leaves of ``theta``.

    One ``jax.jacfwd`` in one ``jax.jit``. This is the expensive part of a Fisher
    forecast; pass the result to :func:`fisher_from_jacobian` once per observable
    subset instead of recomputing it.

    Parameters
    ----------
    cl_fn
        ``theta -> Cl``.
    theta
        Pytree of free parameters (the expansion point).
    differentiate_noise
        If ``False`` the noise is held constant under differentiation
        (``stop_gradient``), as in corrtracers v0.

    Returns
    -------
    total
        ``(n_ell, n_obs, n_obs)`` signal plus noise, :math:`C`.
    derivatives
        ``(n_ell, n_obs, n_obs, n_params)``, :math:`\partial_a C`.
    ells
        ``(n_ell,)`` multipoles.
    labels
        Observable labels (``Cl.labels``).
    names
        Parameter names (:func:`~corrtracers.path_names` of ``theta``), in the
        order of the last axis of ``derivatives``.
    """
    flat, unravel = ravel_pytree(theta)
    names = path_names(theta)
    labels = jax.eval_shape(cl_fn, theta).labels
    n_obs = len(labels)

    def total_and_ells(x: Array) -> tuple[Array, tuple[Array, Array]]:
        cl = cl_fn(unravel(x))
        noise = cl.noise if differentiate_noise else jax.lax.stop_gradient(cl.noise)
        total = cl.signal + noise[:, :, None] * jnp.eye(n_obs)
        return total, (total, cl.ells)

    @jax.jit
    def compute(x: Array) -> tuple[Array, Array, Array]:
        jac, (total, ells) = jax.jacfwd(total_and_ells, has_aux=True)(x)
        return total, jac, ells

    total, derivatives, ells = compute(flat)
    return total, derivatives, ells, labels, names


@jax.jit
def _trace_fisher(
    total: Array, derivatives: Array, ells: Array, mask: Array, f_sky: Array
) -> Array:
    """Gaussian trace over the pairs in ``mask`` (identity/zero padding elsewhere)."""
    c = jnp.where(mask, total, jnp.eye(total.shape[-1]))
    dc = jnp.where(mask[..., None], derivatives, 0.0)
    a = jnp.einsum("lij,ljkp->likp", jnp.linalg.inv(c), dc)
    return jnp.einsum("l,rc,lrca,lcrb->ab", ells + 0.5, f_sky, a, a)


def fisher_from_jacobian(
    jac: _Jacobian,
    cov: GaussianCovariance,
    *,
    observables: str | Sequence[str] | None = None,
) -> FisherResult:
    r"""Fisher matrix of a subset of observables from a precomputed :func:`jacobian`

    .. math::

        F_{ab} = \sum_\ell (\ell+1/2) \sum_{rc} f_{rc}
            (C^{-1}\partial_a C)_{rc}\, (C^{-1}\partial_b C)_{cr},

    with :math:`r, c` running over the selected observables active at :math:`\ell`.
    Observables outside the subset or their :math:`\ell` range are removed by
    identity padding of ``C`` and zero padding of :math:`\partial C`, so shapes stay
    fixed and one compiled assembly serves every subset.

    Parameters
    ----------
    jac
        Output of :func:`jacobian`.
    cov
        Sky fractions and multipole ranges. ``f_sky`` needs an entry covering
        every label, including excluded ones.
    observables
        ``fnmatch`` globs on the labels (``"g*"``); ``None`` keeps all of them.
        Brackets are character classes, so one bin is ``"g[[]0]"``.

    Returns
    -------
    FisherResult
        Over every parameter of ``jac``. Parameters that only affect excluded
        observables have zero rows; drop them with :meth:`FisherResult.fix`.

    Raises
    ------
    ValueError
        If ``observables`` matches no label.

    Examples
    --------
    >>> J = ct.jacobian(cl_fn, theta)
    >>> joint = ct.fisher_from_jacobian(J, cov)
    >>> gg = ct.fisher_from_jacobian(J, cov, observables="g*").fix("b_bbh*")
    >>> bb = ct.fisher_from_jacobian(J, cov, observables="bbh*").fix("b_g*")
    """
    total, derivatives, ells, labels, names = jac
    keep = observable_mask(labels, observables)
    mask = cov.pair_mask(ells, labels) & jnp.asarray(keep[:, None] & keep[None, :])
    f_sky = jnp.asarray(cov.f_sky_matrix(labels))
    matrix = _trace_fisher(total, derivatives, ells, mask, f_sky)
    return FisherResult(np.asarray(matrix), names)


def fisher(
    cl_fn: Callable[..., Cl],
    theta: Any,
    cov: GaussianCovariance,
    *,
    differentiate_noise: bool = True,
) -> FisherResult:
    r"""Fisher matrix of all observables of ``cl_fn``.

    ``fisher_from_jacobian(jacobian(cl_fn, theta, ...), cov)``; see those two to
    reuse one Jacobian for several observable subsets. The free parameters are
    exactly the leaves of ``theta``; everything else is a constant closed over by
    ``cl_fn``.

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
    jac = jacobian(cl_fn, theta, differentiate_noise=differentiate_noise)
    return fisher_from_jacobian(jac, cov)

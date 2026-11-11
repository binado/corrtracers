"""Gaussian-covariance Fisher matrix via forward-mode autodiff."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (
    Any,
    Callable,
    Iterable,
    Literal,
    Mapping,
    NamedTuple,
    Sequence,
    TypeVar,
)

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.flatten_util import ravel_pytree
from jax.typing import ArrayLike

from corrtracers.model import Cl
from corrtracers.params import path_names, select

_V = TypeVar("_V")


def _pairs(n_obs: int) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
    """Indices ``(a, b)`` of the unique pairs ``a <= b``, row by row."""
    return np.triu_indices(n_obs)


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


def _check_unknown_keys(
    keys: Iterable[str], labels: tuple[str, ...], setting_name: str
) -> None:
    """Raise ``ValueError`` if any key names an absent label under a present prefix."""

    def present(prefix: str | None) -> bool:
        return prefix is not None and any(_is_prefix(prefix, lbl) for lbl in labels)

    unknown = sorted(
        {
            key
            for key in keys
            if key not in labels
            and present(_parent(key))
            and not any(_is_prefix(key, lbl) for lbl in labels)
        }
    )
    if unknown:
        raise ValueError(
            f"{setting_name} has no observable(s) {unknown}; labels are {labels}"
        )


def _validate_pair_mapping(
    rules: Mapping[tuple[str, str], _V],
    labels: tuple[str, ...],
    setting_name: str,
) -> None:
    """Check key shape, reversed duplicate keys, and unknown keys under present prefixes."""
    seen_canonical: dict[tuple[str, str], tuple[str, str]] = {}
    endpoints: list[str] = []
    for key in rules:
        if (
            not isinstance(key, tuple)
            or len(key) != 2
            or not all(isinstance(k, str) for k in key)
        ):
            raise ValueError(
                f"{setting_name} keys must be (str, str) pairs, got {key!r}"
            )
        k1, k2 = key
        endpoints.extend((k1, k2))
        canon = (k1, k2) if k1 <= k2 else (k2, k1)
        if canon in seen_canonical:
            prev = seen_canonical[canon]
            raise ValueError(
                f"{setting_name} has duplicate reversed pair keys {prev!r} and {key!r}"
            )
        seen_canonical[canon] = key
    _check_unknown_keys(endpoints, labels, setting_name)


def _pair_orientations(
    rule: tuple[str, str], label_a: str, label_b: str
) -> list[tuple[int, int]]:
    """Endpoint specificity tuples ``(len_a, len_b)`` for valid orientations of ``rule``."""
    k1, k2 = rule
    orientations: list[tuple[int, int]] = []
    if _is_prefix(k1, label_a) and _is_prefix(k2, label_b):
        orientations.append((len(k1), len(k2)))
    if _is_prefix(k2, label_a) and _is_prefix(k1, label_b):
        rev = (len(k2), len(k1))
        if rev not in orientations:
            orientations.append(rev)
    return orientations


def _dominates(
    orient_r: list[tuple[int, int]], orient_other: list[tuple[int, int]]
) -> bool:
    """True iff every orientation of ``other`` is dominated by some orientation of ``r``."""
    return all(
        any(sa >= sa_o and sb >= sb_o for sa, sb in orient_r)
        for sa_o, sb_o in orient_other
    )


def _best_pair_key(
    label_a: str,
    label_b: str,
    rules: Mapping[tuple[str, str], _V],
    setting_name: str,
) -> tuple[str, str] | None:
    """Winning pair rule for ``(label_a, label_b)`` under product prefix specificity."""
    matches: list[tuple[tuple[str, str], list[tuple[int, int]]]] = []
    for key in rules:
        orient = _pair_orientations(key, label_a, label_b)
        if orient:
            matches.append((key, orient))
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0][0]

    for key, orient in matches:
        if all(
            _dominates(orient, other_orient) and not _dominates(other_orient, orient)
            for other_key, other_orient in matches
            if other_key != key
        ):
            return key

    # Collect maximal (undominated) rules for a clear error message.
    maximal = [
        key
        for key, orient in matches
        if not any(
            _dominates(other_orient, orient) and not _dominates(orient, other_orient)
            for other_key, other_orient in matches
            if other_key != key
        )
    ]
    raise ValueError(
        f"{setting_name} has conflicting incomparable rules {maximal} "
        f"for pair {(label_a, label_b)!r}"
    )


def _validate_range_bounds(lo: float, hi: float, context: str) -> tuple[float, float]:
    """Validate and return ``(float(lo), float(hi))`` with ``lo <= hi``."""
    lo_f, hi_f = float(lo), float(hi)
    if np.isnan(lo_f) or np.isnan(hi_f) or lo_f > hi_f:
        raise ValueError(f"{context} must have lo <= hi without NaNs, got {(lo, hi)!r}")
    return lo_f, hi_f


@dataclass(frozen=True)
class GaussianCovariance:
    r"""Sky fractions and multipole ranges for Gaussian-covariance forecasts.

    Both field-level and pair-level rules are resolved against ``Cl.labels``,
    which are pytree paths of the tracers (``"g[2]"``, ``"lsst.g[0]"``, ``"cmb"``).
    A key applies to a label if it is the label or a path prefix of it
    (``"lsst"`` and ``"lsst.g"`` both cover ``"lsst.g[0]"``).

    For pair mappings (``pair_ell_ranges`` and ``pair_f_sky``), keys are symmetric
    2-tuples ``(prefix_a, prefix_b)``. After accounting for pair symmetry, a
    matching rule takes precedence over another when it is at least as specific
    on both endpoints and strictly more specific on at least one. Incomparable
    matches or reversed duplicate keys raise ``ValueError``.

    Parameters
    ----------
    f_sky
        One value for all observables, a ``{path prefix: f_sky}`` mapping, or
        ``None`` when ``pair_f_sky`` covers every observable pair. When a pair
        is not overridden by ``pair_f_sky``, it falls back to the smaller of its
        two observables' ``f_sky`` values.
    ell_ranges
        ``{key: (ell_min, ell_max)}``, inclusive, keyed by observable label
        (``"g[2]"``) or path prefix (``"g"``). An observable uses the range of
        its longest matching key, else every multipole. Keys under a prefix
        absent from ``Cl.labels`` are ignored.
    pair_ell_ranges
        ``{(key_a, key_b): (ell_min, ell_max)}``, inclusive, overriding the
        field-level ``ell_ranges`` intersection for matching observable pairs.
    pair_f_sky
        ``{(key_a, key_b): f_sky}``, overriding the field-level ``min(f_a, f_b)``
        sky fraction for matching observable pairs. Requires
        ``footprint_model="nested"`` to be specified explicitly.
    footprint_model
        Prescription for the overlap :math:`f_{\alpha\beta}` between two spectrum
        estimator footprints :math:`\alpha = (a, b)` and :math:`\beta = (c, d)`.
        Currently only ``"nested"`` (:math:`f_{\alpha\beta} = \min(f_\alpha, f_\beta)`)
        is supported. Must be given explicitly when ``pair_f_sky`` is non-empty.
    """

    f_sky: float | Mapping[str, float] | None = None
    ell_ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    pair_ell_ranges: Mapping[tuple[str, str], tuple[float, float]] = field(
        default_factory=dict
    )
    pair_f_sky: Mapping[tuple[str, str], float] = field(default_factory=dict)
    footprint_model: Literal["nested"] | None = None

    @property
    def has_pair_settings(self) -> bool:
        """True if any pair-specific cuts, sky fractions, or footprint model are set."""
        return bool(
            self.pair_ell_ranges or self.pair_f_sky or self.footprint_model is not None
        )

    def _validate_footprint_model(self) -> None:
        if self.footprint_model not in (None, "nested"):
            raise ValueError(
                f"footprint_model must be 'nested' or None, got {self.footprint_model!r}"
            )
        if self.pair_f_sky and self.footprint_model is None:
            raise ValueError(
                "footprint_model='nested' must be specified explicitly when pair_f_sky is used"
            )

    def _resolve_field_f_sky(self, labels: tuple[str, ...]) -> list[float | None]:
        """Resolve per-observable ``f_sky`` values, returning ``None`` where missing."""
        if self.f_sky is None:
            return [None] * len(labels)
        if isinstance(self.f_sky, (int, float, np.floating)):
            val = float(self.f_sky)
            if not (np.isfinite(val) and 0.0 < val <= 1.0):
                raise ValueError(
                    f"f_sky must be finite and in (0, 1], got {self.f_sky}"
                )
            return [val] * len(labels)
        _check_unknown_keys(self.f_sky, labels, "f_sky")
        out: list[float | None] = []
        for lbl in labels:
            key = _best_key(lbl, self.f_sky)
            out.append(None if key is None else float(self.f_sky[key]))
        return out

    def f_sky_vector(self, labels: tuple[str, ...]) -> npt.NDArray[np.floating]:
        """Per-observable sky fractions ``(n_obs,)`` from ``f_sky``."""
        vals = self._resolve_field_f_sky(labels)
        missing = [lbl for lbl, v in zip(labels, vals) if v is None]
        if missing:
            raise ValueError(f"f_sky has no entry for observable(s) {missing}")
        f = np.array(vals, dtype=float)
        if not (np.all(np.isfinite(f)) and np.all((f > 0.0) & (f <= 1.0))):
            raise ValueError(f"f_sky must be finite and in (0, 1], got {f}")
        return f

    def f_sky_matrix(self, labels: tuple[str, ...]) -> npt.NDArray[np.floating]:
        """Symmetric ``(n_obs, n_obs)`` sky fractions for every observable pair."""
        self._validate_footprint_model()
        _validate_pair_mapping(self.pair_f_sky, labels, "pair_f_sky")
        if not self.pair_f_sky:
            f = self.f_sky_vector(labels)
            return np.minimum(f[:, None], f[None, :])

        field_f = self._resolve_field_f_sky(labels)
        n_obs = len(labels)
        mat = np.empty((n_obs, n_obs), dtype=float)
        missing_pairs: list[tuple[str, str]] = []
        for i in range(n_obs):
            for j in range(i, n_obs):
                key = _best_pair_key(
                    labels[i], labels[j], self.pair_f_sky, "pair_f_sky"
                )
                if key is not None:
                    val = float(self.pair_f_sky[key])
                else:
                    fi, fj = field_f[i], field_f[j]
                    if fi is None or fj is None:
                        missing_pairs.append((labels[i], labels[j]))
                        val = np.nan
                    else:
                        val = min(fi, fj)
                mat[i, j] = mat[j, i] = val
        if missing_pairs:
            raise ValueError(
                f"Neither pair_f_sky nor f_sky covers pair(s) {missing_pairs}"
            )
        if not (np.all(np.isfinite(mat)) and np.all((mat > 0.0) & (mat <= 1.0))):
            raise ValueError(
                f"Resolved pair f_sky must be finite and in (0, 1], got {mat}"
            )
        return mat

    def pair_f_sky_vector(self, labels: tuple[str, ...]) -> npt.NDArray[np.floating]:
        """Sky fraction ``(n_pair,)`` for each unique pair ``a <= b``."""
        mat = self.f_sky_matrix(labels)
        a, b = _pairs(len(labels))
        return mat[a, b]

    def pair_geometry(self, labels: tuple[str, ...]) -> npt.NDArray[np.floating]:
        r"""Static ``(n_pair, n_pair)`` sky-coverage ratio :math:`f_{\alpha\beta}/(f_\alpha f_\beta)`."""
        f_pair = self.pair_f_sky_vector(labels)
        overlap = np.minimum(f_pair[:, None], f_pair[None, :])
        _validate_overlap_matrix(f_pair, overlap)
        return overlap / np.outer(f_pair, f_pair)

    def resolve_ell_ranges(self, labels: tuple[str, ...]) -> list[tuple[float, float]]:
        """``(ell_min, ell_max)`` of each observable: longest matching key, else all."""
        _check_unknown_keys(self.ell_ranges, labels, "ell_ranges")
        everything = (-np.inf, np.inf)
        ranges: list[tuple[float, float]] = []
        for lbl in labels:
            key = _best_key(lbl, self.ell_ranges)
            if key is None:
                ranges.append(everything)
            else:
                lo, hi = self.ell_ranges[key]
                ranges.append(_validate_range_bounds(lo, hi, f"ell_ranges[{key!r}]"))
        return ranges

    def resolve_pair_ell_ranges(
        self, labels: tuple[str, ...]
    ) -> npt.NDArray[np.floating]:
        """Symmetric ``(n_obs, n_obs, 2)`` array of ``(ell_min, ell_max)`` per pair."""
        field_ranges = self.resolve_ell_ranges(labels)
        _validate_pair_mapping(self.pair_ell_ranges, labels, "pair_ell_ranges")
        n_obs = len(labels)
        out = np.empty((n_obs, n_obs, 2), dtype=float)
        for i in range(n_obs):
            lo_i, hi_i = field_ranges[i]
            for j in range(i, n_obs):
                lo_j, hi_j = field_ranges[j]
                key = _best_pair_key(
                    labels[i], labels[j], self.pair_ell_ranges, "pair_ell_ranges"
                )
                if key is not None:
                    lo, hi = self.pair_ell_ranges[key]
                    lo, hi = _validate_range_bounds(lo, hi, f"pair_ell_ranges[{key!r}]")
                else:
                    lo, hi = max(lo_i, lo_j), min(hi_i, hi_j)
                out[i, j, 0] = out[j, i, 0] = lo
                out[i, j, 1] = out[j, i, 1] = hi
        return out

    def pair_mask(self, ells: ArrayLike, labels: tuple[str, ...]) -> Array:
        r"""Boolean ``(n_ell, n_obs, n_obs)``: observable pair active at :math:`\ell`."""
        ells_arr = jnp.asarray(ells)
        if not self.pair_ell_ranges:
            active = []
            for lo, hi in self.resolve_ell_ranges(labels):
                active.append((ells_arr >= lo) & (ells_arr <= hi))
            act = jnp.stack(active, axis=1)
            return act[:, :, None] & act[:, None, :]

        pair_ranges = jnp.asarray(self.resolve_pair_ell_ranges(labels))
        lo = pair_ranges[:, :, 0]
        hi = pair_ranges[:, :, 1]
        return (ells_arr[:, None, None] >= lo[None, :, :]) & (
            ells_arr[:, None, None] <= hi[None, :, :]
        )

    def unique_pair_selection(
        self,
        ells: ArrayLike,
        labels: tuple[str, ...],
        observables: str | Sequence[str] | None = None,
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[np.bool_]]:
        """Unique-pair indices ``(a, b)`` and boolean active mask ``(n_ell, n_pair)``."""
        a, b = _pairs(len(labels))
        keep = observable_mask(labels, observables)
        mask_3d = np.asarray(self.pair_mask(ells, labels), dtype=bool)
        active = mask_3d[:, a, b] & (keep[a] & keep[b])[None, :]
        return a, b, active


def _validate_overlap_matrix(
    f_pair: npt.NDArray[np.floating], overlap: npt.NDArray[np.floating]
) -> None:
    """Validate physical consistency of pair fractions and pairwise overlaps."""
    n = f_pair.shape[0]
    if overlap.shape != (n, n):
        raise ValueError(
            f"overlap matrix must have shape {(n, n)}, got {overlap.shape}"
        )
    if not np.all(np.isfinite(overlap)):
        raise ValueError("overlap matrix must be finite")
    if not np.allclose(overlap, overlap.T, rtol=1e-12, atol=1e-15):
        raise ValueError("overlap matrix must be symmetric")
    if not np.allclose(np.diag(overlap), f_pair, rtol=1e-12, atol=1e-15):
        raise ValueError("diagonal of overlap matrix must equal pair f_sky")
    upper_bound = np.minimum(f_pair[:, None], f_pair[None, :])
    lower_bound = np.maximum(0.0, f_pair[:, None] + f_pair[None, :] - 1.0)
    tol = 1e-12
    if np.any(overlap > upper_bound + tol) or np.any(overlap < lower_bound - tol):
        raise ValueError(
            "overlap matrix violates physical bounds "
            "max(0, f_a + f_b - 1) <= overlap <= min(f_a, f_b)"
        )
    eigvals = np.linalg.eigvalsh(overlap)
    if np.any(eigvals < -1e-12 * max(1.0, float(np.max(f_pair)))):
        raise ValueError("overlap matrix is not positive semidefinite")


def to_fimx(F: ArrayLike, names: Sequence[str]) -> Any:
    """Label a Fisher matrix as a :func:`fimx.matrix` (an :class:`xarray.DataArray`).

    Conversion lives outside :func:`fisher` so the matrix stays a traceable
    ``jax.Array``; fimx is imported here, so it is only needed by callers of this
    function.

    Parameters
    ----------
    F
        ``(n_params, n_params)`` Fisher matrix, concrete (not traced).
    names
        Parameter names in matrix order: ``path_names(theta)`` for
        :func:`fisher`, ``jac.names`` for :func:`fisher_from_jacobian` or
        :func:`fisher_from_spectra`.

    Returns
    -------
    xarray.DataArray
        Matrix with dims ``row`` and ``col``, labelled by ``names``.

    Raises
    ------
    ImportError
        If fimx is not installed.
    ValueError
        From fimx, if the matrix is not finite, square and symmetric.
    """
    from fimx import matrix

    return matrix(np.asarray(F), names)


def observable_mask(
    labels: tuple[str, ...], observables: str | Sequence[str] | None
) -> npt.NDArray[np.bool_]:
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


class Jacobian(NamedTuple):
    r"""Jacobian of angular cross-spectra with respect to model parameters.

    Attributes
    ----------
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

    total: Array
    derivatives: Array
    ells: Array
    labels: tuple[str, ...]
    names: tuple[str, ...]


_Jacobian = Jacobian


def jacobian(
    cl_fn: Callable[..., Cl],
    theta: Any,
    *,
    differentiate_noise: bool = True,
) -> Jacobian:
    r"""Total spectra and their derivatives with respect to the leaves of ``theta``.

    One ``jax.jacfwd`` in one ``jax.jit``. This is the expensive part of a Fisher
    forecast; pass the result to :func:`fisher_from_spectra` or
    :func:`fisher_from_jacobian` once per selection or coverage configuration
    instead of recomputing it.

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
    Jacobian
        Named tuple containing ``total`` (:math:`C`), ``derivatives``
        (:math:`\partial_a C`), ``ells``, ``labels``, and parameter ``names``.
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
    return Jacobian(total, derivatives, ells, labels, names)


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
    jac: Jacobian,
    cov: GaussianCovariance,
    *,
    observables: str | Sequence[str] | None = None,
) -> Array:
    r"""Trace-based Fisher matrix of a subset of observables from :func:`jacobian`.

    .. math::

        F_{ab} = \sum_\ell (\ell+1/2) \sum_{rc} f_{rc}
            (C^{-1}\partial_a C)_{rc}\, (C^{-1}\partial_b C)_{cr},

    with :math:`r, c` running over the selected observables active at :math:`\ell`.
    Observables outside the subset or their :math:`\ell` range are removed by
    identity padding of ``C`` and zero padding of :math:`\partial C`, so shapes stay
    fixed and one compiled assembly serves every subset.

    For pair-specific multipole cuts or pair-specific sky fractions, use
    :func:`fisher_from_spectra` instead.

    Parameters
    ----------
    jac
        Output of :func:`jacobian`.
    cov
        Field-level sky fractions and multipole ranges. ``f_sky`` needs an entry
        covering every label, including excluded ones. Pair-specific settings
        (``pair_ell_ranges``, ``pair_f_sky``, ``footprint_model``) are rejected.
    observables
        ``fnmatch`` globs on the labels (``"g*"``); ``None`` keeps all of them.
        Brackets are character classes, so one bin is ``"g[[]0]"``.

    Returns
    -------
    Array
        ``(n_params, n_params)``, over every parameter of ``jac`` in the order of
        ``jac.names`` (:func:`to_fimx` attaches the names). Parameters that only
        affect excluded observables have zero rows; drop them with
        :func:`fimx.fix`.

    Raises
    ------
    ValueError
        If ``observables`` matches no label, or if ``cov`` specifies pair-level
        settings (``pair_ell_ranges``, ``pair_f_sky``, or ``footprint_model``).
    """
    if cov.has_pair_settings:
        raise ValueError(
            "fisher_from_jacobian uses the field-trace formula and does not support "
            "pair_ell_ranges, pair_f_sky, or footprint_model; use fisher_from_spectra"
        )
    total, derivatives, ells, labels, _ = jac
    keep = observable_mask(labels, observables)
    mask = cov.pair_mask(ells, labels) & jnp.asarray(keep[:, None] & keep[None, :])
    f_sky = jnp.asarray(cov.f_sky_matrix(labels))
    return _trace_fisher(total, derivatives, ells, mask, f_sky)


def _can_use_trace_fast_path(
    unique_patterns: npt.NDArray[np.bool_],
    geometry: npt.NDArray[np.floating],
    a: npt.NDArray[np.intp],
    b: npt.NDArray[np.intp],
    n_obs: int,
) -> bool:
    """True iff every active-pair group is a complete field subset with uniform sky fraction."""
    for pattern in unique_patterns:
        pair_idx = np.flatnonzero(pattern)
        if pair_idx.size == 0:
            continue
        # Reconstruct symmetric (n_obs, n_obs) active mask for this group.
        mat = np.zeros((n_obs, n_obs), dtype=bool)
        ia, ib = a[pair_idx], b[pair_idx]
        mat[ia, ib] = mat[ib, ia] = True
        diag = np.diag(mat)
        if not np.array_equal(mat, diag[:, None] & diag[None, :]):
            return False
        # Check that the static geometry matrix on the active pairs is constant.
        g_sub = geometry[np.ix_(pair_idx, pair_idx)]
        if not np.allclose(g_sub, g_sub[0, 0], rtol=1e-13, atol=1e-15):
            return False
    return True


def _selection_groups(
    active: npt.NDArray[np.bool_],
) -> tuple[npt.NDArray[np.bool_], list[npt.NDArray[np.intp]]]:
    """Group multipole indices by identical rows of ``active`` (preserving order)."""
    patterns: list[npt.NDArray[np.bool_]] = []
    groups: list[list[int]] = []
    lookup: dict[bytes, int] = {}
    for ell_i, row in enumerate(active):
        key = row.tobytes()
        grp_idx = lookup.get(key)
        if grp_idx is None:
            lookup[key] = len(patterns)
            patterns.append(row)
            groups.append([ell_i])
        else:
            groups[grp_idx].append(ell_i)
    if not patterns:
        return np.zeros((0, active.shape[1]), dtype=bool), []
    return np.stack(patterns, axis=0), [np.asarray(g, dtype=np.intp) for g in groups]


@jax.jit(static_argnames=("ell_batch_size",))
def _group_spectra_fisher(
    c_grp: Array,
    dc_grp: Array,
    ells_grp: Array,
    i_p: Array,
    j_p: Array,
    g_p: Array,
    ell_batch_size: int | None,
) -> tuple[Array, Array]:
    """Batched Cholesky + triangular solve Fisher accumulation for one selection group."""

    def per_ell(inputs: tuple[Array, Array, Array]) -> tuple[Array, Array]:
        c_ell, dc_ell, ell = inputs
        k_ell = (
            c_ell[i_p[:, None], i_p[None, :]] * c_ell[j_p[:, None], j_p[None, :]]
            + c_ell[i_p[:, None], j_p[None, :]] * c_ell[j_p[:, None], i_p[None, :]]
        ) * g_p
        j_ell = dc_ell[i_p, j_p, :]
        chol = jnp.linalg.cholesky(k_ell)
        ok = jnp.all(jnp.isfinite(chol))
        y_ell = jax.scipy.linalg.solve_triangular(chol, j_ell, lower=True)
        f_ell = (2.0 * ell + 1.0) * (y_ell.T @ y_ell)
        return f_ell, ok

    f_ells, ok_ells = jax.lax.map(
        per_ell, (c_grp, dc_grp, ells_grp), batch_size=ell_batch_size
    )
    return jnp.sum(f_ells, axis=0), ok_ells


def fisher_from_spectra(
    jac: Jacobian,
    cov: GaussianCovariance,
    *,
    observables: str | Sequence[str] | None = None,
    ell_batch_size: int | None = 32,
) -> Array:
    r"""Fisher matrix from selected unique-pair spectra and their Knox covariance.

    At each multipole :math:`\ell`, let :math:`\mathcal{S}_\ell` be the active set
    of unique observable pairs :math:`\alpha = (a, b)` with :math:`a \le b`. The
    Fisher matrix is assembled as

    .. math::

        F = \sum_\ell J_\ell^\mathsf{T} \Sigma_\ell^{-1} J_\ell
          = \sum_\ell (2\ell + 1) Y_\ell^\mathsf{T} Y_\ell,
        \qquad L_\ell Y_\ell = J_\ell,

    where :math:`\Sigma_{\ell,\alpha\beta} = K_{\ell,\alpha\beta} / (2\ell + 1)`
    with

    .. math::

        K_{\ell,(ab),(cd)} = \left(C_\ell^{ac} C_\ell^{bd} + C_\ell^{ad} C_\ell^{bc}\right)
            \frac{f_{(ab),(cd)}}{f_{ab}\, f_{cd}},

    and :math:`L_\ell = \mathrm{cholesky}(K_\ell)`. All fiducial total field
    spectra :math:`C_\ell` (including spectra excluded from the data vector at
    :math:`\ell`) are retained when forming :math:`K_\ell`.

    Multipoles are partitioned on the host into static selection groups sharing
    the same active pair set, and each group is reduced with
    :func:`jax.lax.map` using ``ell_batch_size`` so dense pair covariances are
    never materialized across all :math:`\ell` at once. When every selection
    group forms a complete field subset with a common sky fraction, and all
    active fiducial blocks are positive definite, this reduces to the trace
    formula.

    Parameters
    ----------
    jac
        Output of :func:`jacobian`.
    cov
        Sky fractions, multipole ranges, and footprint prescription.
    observables
        ``fnmatch`` globs on the labels (``"g*"``); ``None`` keeps all of them.
    ell_batch_size
        Number of multipoles processed per :func:`jax.lax.map` batch inside each
        static selection group (bounds peak workspace to :math:`O(B m^2)`).
        ``None`` maps sequentially without batching.

    Returns
    -------
    Array
        ``(n_params, n_params)`` Fisher matrix in the order of ``jac.names``.

    Raises
    ------
    ValueError
        If ``observables`` matches no label, ``ell_batch_size < 1``, any pair
        range or coverage rule is invalid or ambiguous, or the selected Knox
        covariance is not positive definite at one or more multipoles.
    """
    if ell_batch_size is not None and ell_batch_size < 1:
        raise ValueError(f"ell_batch_size must be >= 1 or None, got {ell_batch_size}")

    total, derivatives, ells, labels, _ = jac
    n_obs = len(labels)
    n_params = derivatives.shape[-1]
    ells_np = np.asarray(ells, dtype=float)
    a, b, active = cov.unique_pair_selection(ells_np, labels, observables)
    geometry = cov.pair_geometry(labels)

    unique_patterns, ell_groups = _selection_groups(active)
    out = jnp.zeros((n_params, n_params), dtype=derivatives.dtype)
    if not ell_groups or not np.any(unique_patterns):
        return out

    if _can_use_trace_fast_path(unique_patterns, geometry, a, b, n_obs):
        c_np = np.asarray(total, dtype=float)
        bad_fast: list[float] = []
        for pattern, ell_idx in zip(unique_patterns, ell_groups):
            pair_idx = np.flatnonzero(pattern)
            if pair_idx.size == 0:
                continue
            obs_idx = np.unique(a[pair_idx])
            c_sub = c_np[np.ix_(ell_idx, obs_idx, obs_idx)]
            try:
                np.linalg.cholesky(c_sub)
            except np.linalg.LinAlgError:
                for li, block in zip(ell_idx, c_sub):
                    try:
                        np.linalg.cholesky(block)
                    except np.linalg.LinAlgError:
                        bad_fast.append(float(ells_np[li]))
        if bad_fast:
            bad_fast.sort()
            raise ValueError(
                f"Knox covariance is not positive definite at ell = {bad_fast}"
            )
        keep = observable_mask(labels, observables)
        mask = cov.pair_mask(ells, labels) & jnp.asarray(keep[:, None] & keep[None, :])
        f_sky = jnp.asarray(cov.f_sky_matrix(labels))
        return _trace_fisher(total, derivatives, ells, mask, f_sky)

    bad_ells: list[float] = []
    for pattern, ell_idx in zip(unique_patterns, ell_groups):
        pair_idx = np.flatnonzero(pattern)
        if pair_idx.size == 0:
            continue
        i_p = jnp.asarray(a[pair_idx])
        j_p = jnp.asarray(b[pair_idx])
        g_p = jnp.asarray(geometry[np.ix_(pair_idx, pair_idx)])
        ell_idx_jnp = jnp.asarray(ell_idx)
        c_grp = total[ell_idx_jnp]
        dc_grp = derivatives[ell_idx_jnp]
        ells_grp = ells[ell_idx_jnp]

        f_grp, ok_grp = _group_spectra_fisher(
            c_grp, dc_grp, ells_grp, i_p, j_p, g_p, ell_batch_size
        )
        ok_np = np.asarray(ok_grp, dtype=bool)
        if not np.all(ok_np):
            bad_ells.extend(float(x) for x in ells_np[ell_idx][~ok_np])
        out = out + f_grp

    if bad_ells:
        bad_ells.sort()
        raise ValueError(
            f"Knox covariance is not positive definite at ell = {bad_ells}"
        )
    return out


def fisher(
    cl_fn: Callable[..., Cl],
    theta: Any,
    cov: GaussianCovariance,
    *,
    differentiate_noise: bool = True,
) -> Array:
    r"""Fisher matrix of all observables of ``cl_fn``.

    ``fisher_from_jacobian(jacobian(cl_fn, theta, ...), cov)``; see those two (and
    :func:`fisher_from_spectra` for pair-specific cuts and sky coverage) to reuse
    one Jacobian for several selections. The free parameters are exactly the
    leaves of ``theta``; everything else is a constant closed over by ``cl_fn``.
    The rows and columns follow ``path_names(theta)``.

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


__all__ = [
    "GaussianCovariance",
    "Jacobian",
    "fisher",
    "fisher_from_jacobian",
    "fisher_from_spectra",
    "jacobian",
    "observable_mask",
    "to_fimx",
]

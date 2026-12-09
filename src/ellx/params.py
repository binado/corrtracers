"""Parameter-tree naming and selection."""

from __future__ import annotations

import re
from fnmatch import fnmatchcase
from typing import Any, Sequence

import numpy as np
import numpy.typing as npt
from jax.tree_util import (
    DictKey,
    FlattenedIndexKey,
    GetAttrKey,
    SequenceKey,
    tree_flatten_with_path,
)

_VALID_KEY = re.compile(r"^[A-Za-z0-9_]+$")


def check_label(label: str) -> None:
    """Raise ``ValueError`` unless ``label`` is non-empty letters, digits and underscores."""
    if not isinstance(label, str) or not _VALID_KEY.match(label):
        raise ValueError(
            f"label {label!r} must be a non-empty string of letters, digits and "
            "underscores"
        )


def _format_key(key: Any) -> str:
    if isinstance(key, DictKey):
        if not isinstance(key.key, str):
            raise TypeError(f"pytree dict keys must be strings, got {key.key!r}")
        check_label(key.key)
        return f".{key.key}"
    if isinstance(key, SequenceKey):
        return f".{key.idx}"
    if isinstance(key, GetAttrKey):
        return f".{key.name}"
    if isinstance(key, FlattenedIndexKey):
        return f".{key.key}"
    return f".{key}"


def format_path(path: Sequence[Any]) -> str:
    """Format a pytree key path with ``.``-separated segments (``.key``, ``.i``).

    Examples: ``.cosmo.fNL``, ``.tracers.g_3.b``, ``.tracers.g_3.bphi``. Each segment starts
    with a leading dot.
    """
    return "".join(_format_key(k) for k in path)


def path_names(tree: Any) -> tuple[str, ...]:
    """Names of the scalar parameters of ``tree``, in ``ravel_pytree`` order.

    Dict keys, sequence indices and array indices are joined with ``.``
    (array leaves expand to ``b_g.0``, ``b_g.1``, ...).
    Examples: ``cosmo.fNL``, ``tracers.g_3.b``, ``b_bbh``.
    """
    leaves, _ = tree_flatten_with_path(tree)
    names: list[str] = []
    for path, leaf in leaves:
        base = format_path(path).lstrip(".")
        shape = np.shape(leaf)
        if not shape:
            names.append(base)
            continue
        for idx in np.ndindex(*shape):
            names.append((base + "".join(f".{i}" for i in idx)).lstrip("."))
    return tuple(names)


def select(names: tuple[str, ...], *globs: str) -> npt.NDArray:
    """Boolean mask of the ``names`` matching any of the ``fnmatch`` ``globs``."""
    return np.array([any(fnmatchcase(n, g) for g in globs) for n in names], dtype=bool)


def matching(names: Sequence[str], *globs: str) -> list[str]:
    """The ``names`` matching any of the ``fnmatch`` ``globs``, in order.

    Meant for :func:`fimx.fix` and :func:`fimx.marginalize`, which take explicit
    names: ``fimx.fix(F, ellx.matching(names, "b_bbh*"))``.
    """
    return [n for n, hit in zip(names, select(tuple(names), *globs)) if hit]


__all__ = ["check_label", "format_path", "matching", "path_names", "select"]

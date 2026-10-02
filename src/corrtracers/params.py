"""Parameter-tree naming and selection."""

from __future__ import annotations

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


def _format_key(key: Any) -> str:
    if isinstance(key, DictKey):
        return f".{key.key}"
    if isinstance(key, SequenceKey):
        return f"[{key.idx}]"
    if isinstance(key, GetAttrKey):
        return f".{key.name}"
    if isinstance(key, FlattenedIndexKey):
        return f"[{key.key}]"
    return f".{key}"


def format_path(path: Sequence[Any]) -> str:
    """Format a pytree key path: dict keys and attributes as ``.key``, indices as ``[i]``.

    Examples: ``.cosmo.fNL``, ``.g[3].b``, ``[3].terms.rsd``. A path that starts
    with a dict key keeps its leading dot.
    """
    return "".join(_format_key(k) for k in path)


def path_names(tree: Any) -> tuple[str, ...]:
    """Names of the scalar parameters of ``tree``, in ``ravel_pytree`` order.

    Dict keys are joined with ``.``, sequence indices written as ``[i]``, and
    array leaves expanded to one name per element (``b_g[0]``, ``b_g[1]``, ...).
    Examples: ``cosmo.fNL``, ``g[3].b``, ``b_bbh``.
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
            names.append(base + "".join(f"[{i}]" for i in idx))
    return tuple(names)


def select(names: tuple[str, ...], *globs: str) -> npt.NDArray:
    """Boolean mask of the ``names`` matching any of the ``fnmatch`` ``globs``."""
    return np.array([any(fnmatchcase(n, g) for g in globs) for n in names], dtype=bool)


def matching(names: Any, *globs: str) -> list[str]:
    """The ``names`` matching any of the ``fnmatch`` ``globs``, in order.

    ``names`` is a sequence of parameter names or a Fisher matrix
    (:class:`xarray.DataArray`), whose ``row`` labels are used. Meant for
    :func:`fimx.fix` and :func:`fimx.marginalize`, which take explicit names:
    ``fimx.fix(F, ct.matching(F, "b_bbh*"))``.
    """
    labels = tuple(names.row.values.tolist()) if hasattr(names, "row") else tuple(names)
    return [n for n, hit in zip(labels, select(labels, *globs)) if hit]


__all__ = ["format_path", "matching", "path_names", "select"]

from __future__ import annotations

from pathlib import Path
from typing import Any, Final

import h5py
import numpy as np
import numpy.typing as npt

from corrtracers.config import AppSettings

CONFIG_ATTR_KEY: Final[str] = "config"
STRING_DTYPE: Final = h5py.string_dtype(encoding="utf-8")


def _save_obj(parent: h5py.Group, name: str, obj: Any, **kwargs) -> None:
    if isinstance(obj, dict):
        grp = parent.require_group(name)
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(
                    f"HDF5 requires string keys; got {type(k)} at {name}/{k}"
                )
            _save_obj(grp, k, v)
    elif isinstance(obj, np.ndarray):
        parent.create_dataset(name, data=obj, **kwargs)
    elif np.isscalar(obj) or isinstance(obj, (bytes, str)):
        parent.create_dataset(name, data=obj)  # zero-dim dataset
    else:
        raise TypeError(f"Unsupported type at {parent.name}/{name}: {type(obj)}")


def save_dict_to_hdf5(
    d: dict[str, Any],
    filename: str | Path,
    *,
    root: str = "/",
    settings: AppSettings | None = None,
    attrs: dict[str, Any] | None = None,
    **kwargs,
) -> None:
    with h5py.File(filename, "w", libver="latest") as f:
        f.attrs["format"] = "dict-as-groups"
        f.attrs["version"] = "1"
        if settings is not None:
            data = settings.model_dump_json()
            f.create_dataset(CONFIG_ATTR_KEY, data=data, dtype=STRING_DTYPE)
        if isinstance(attrs, dict):
            for k, v in attrs.items():
                f.attrs[k] = v

        _save_obj(f, root, d, **kwargs)


def load_dict_from_hdf5(
    filename: str, *, root: str = "/"
) -> npt.NDArray | dict[str, Any]:
    with h5py.File(filename, "r") as f:
        if root not in f:
            return {}
        tree: dict[str, Any] = {}

        def ensure_path(container: dict[str, Any], parts: list[str]) -> dict[str, Any]:
            d = container
            for p in parts:
                d = d.setdefault(p, {})
            return d

        def visitor(name: str, obj: h5py.Group | h5py.Dataset) -> None:
            parts = name.split("/") if name else []
            if isinstance(obj, h5py.Group):
                # Ensure empty groups are preserved in the output dict
                ensure_path(tree, parts)
            elif isinstance(obj, h5py.Dataset):  # Dataset
                parent = ensure_path(tree, parts[:-1])
                parent[parts[-1]] = obj[()]  # ndarray or scalar

        g = f[root]
        if isinstance(g, h5py.Group):
            g.visititems(visitor)
        elif isinstance(g, h5py.Dataset):
            return g[()]
        else:
            raise ValueError(f"Could not parse root path {root}")
        return tree

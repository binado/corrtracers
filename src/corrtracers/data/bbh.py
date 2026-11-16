"""Tabulated BBH luminosity-distance distributions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from os import PathLike
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class BBHData:
    """Tabulated BBH inputs on a shared true-luminosity-distance grid.

    Parameters
    ----------
    dl
        Increasing true luminosity distance in Mpc, shape ``(n_dl,)``.
        Include tails introduced by distance measurement scatter.
    dndl
        Selected events per steradian per Mpc over the observing period,
        shape ``(n_bin, n_dl)``. Integrating a row over ``dl`` gives that
        bin's angular density for shot noise, not unity.
    lmin, lmax
        Minimum and maximum multipoles, each shape ``(n_bin,)``. Bounds
        are inclusive; integer modes satisfy ``lmin <= ell <= lmax``.
    localization_deg2
        Per-bin sky-localization areas in square degrees, shape
        ``(n_bin,)``. ``None`` means no localization beam.
    metadata
        JSON-serializable provenance, including network, observing duration,
        selection prescription and fiducial cosmology.

    Notes
    -----
    This is a host-side input container. Distribution generation belongs in
    the experiment workflow. NPZ archives require no pickle support; an
    absent localization beam is represented by an omitted array key.
    """

    dl: npt.NDArray
    dndl: npt.NDArray
    lmin: npt.NDArray
    lmax: npt.NDArray
    localization_deg2: npt.NDArray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_npz(self, path: str | PathLike[str]) -> None:
        """Write arrays and JSON provenance to a compressed NumPy archive."""
        arrays = (
            {}
            if self.localization_deg2 is None
            else {"localization_deg2": self.localization_deg2}
        )
        np.savez_compressed(
            path,
            dl=self.dl,
            dndl=self.dndl,
            lmin=self.lmin,
            lmax=self.lmax,
            metadata_json=json.dumps(self.metadata),
            **arrays,
        )

    @classmethod
    def from_npz(cls, path: str | PathLike[str]) -> BBHData:
        """Read an archive written by :meth:`to_npz`."""
        with np.load(path, allow_pickle=False) as data:
            return cls(
                dl=data["dl"],
                dndl=data["dndl"],
                lmin=data["lmin"],
                lmax=data["lmax"],
                localization_deg2=data["localization_deg2"]
                if "localization_deg2" in data
                else None,
                metadata=json.loads(data["metadata_json"].item()),
            )

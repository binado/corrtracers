"""Tabulated LSST lens and source redshift distributions."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from os import PathLike
from typing import Any

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class LSSTData:
    r"""LSST tomographic inputs on a shared true-redshift grid.

    Parameters
    ----------
    z
        Increasing true-redshift grid, shape ``(n_z,)``. Include the tails
        introduced by photo-z scatter beyond the photo-z selection limits.
    lens_dndz, source_dndz
        Surface densities per unit true redshift, in galaxies per square
        arcminute, with shapes ``(n_lens, n_z)`` and ``(n_source, n_z)``.
        Rows follow increasing photo-z bin order. Integrating a row over
        ``z`` gives that bin's surface density, not unity.
    lens_photoz_edges, source_photoz_edges
        Photo-z selection boundaries, shapes ``(n_lens + 1,)`` and
        ``(n_source + 1,)``. These are not true-redshift integration limits.
    lmax
        Maximum multipoles, shape ``(n_lens + n_source,)``, with lens bins
        first and source bins second, each in photo-z bin order. A real-valued
        bound includes integer multipoles up to its floor.
    metadata
        JSON-serializable provenance, such as survey release, parent
        distribution parameters, scatter model and normalization convention.

    Notes
    -----
    NPZ files use the array field names as keys and store ``metadata_json``
    as a scalar JSON string. Reading requires no pickle support. This is a
    host-side input container; generating distributions belongs in the
    experiment workflow.
    """

    z: npt.NDArray
    lens_dndz: npt.NDArray
    source_dndz: npt.NDArray
    lens_photoz_edges: npt.NDArray
    source_photoz_edges: npt.NDArray
    lmax: npt.NDArray
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_npz(self, path: str | PathLike[str]) -> None:
        """Write the arrays and metadata to a compressed NumPy archive.

        Parameters
        ----------
        path
            Destination filename. NumPy appends ``.npz`` if absent.
        """
        np.savez_compressed(
            path,
            z=self.z,
            lens_dndz=self.lens_dndz,
            source_dndz=self.source_dndz,
            lens_photoz_edges=self.lens_photoz_edges,
            source_photoz_edges=self.source_photoz_edges,
            metadata_json=json.dumps(self.metadata),
            lmax=self.lmax,
        )

    @classmethod
    def from_npz(cls, path: str | PathLike[str]) -> LSSTData:
        """Read an archive written by :meth:`to_npz`.

        Parameters
        ----------
        path
            Source NPZ filename.

        Returns
        -------
        LSSTData
            Arrays and provenance loaded into memory.
        """
        with np.load(path, allow_pickle=False) as data:
            return cls(
                z=data["z"],
                lens_dndz=data["lens_dndz"],
                source_dndz=data["source_dndz"],
                lens_photoz_edges=data["lens_photoz_edges"],
                source_photoz_edges=data["source_photoz_edges"],
                metadata=json.loads(data["metadata_json"].item()),
                lmax=data["lmax"],
            )

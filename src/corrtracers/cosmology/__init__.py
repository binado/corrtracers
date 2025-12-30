from typing import Literal

from corrtracers.cosmology.base import BaseCosmology, TransferFunction
from corrtracers.cosmology.camb import CAMBCosmology
from corrtracers.params import CosmologyParams


def get_cosmology(
    params: CosmologyParams,
    backend: Literal["camb", "class"] = "camb",
    *,
    zmin: float = 1e-4,
    zmax: float = 10.0,
    kmax: float = 10.0,
    lmax: int = 3000,
    npoints: int = 1024,
    **kwargs,
) -> BaseCosmology:
    if backend == "camb":
        return CAMBCosmology.from_params(
            params,
            zmin=zmin,
            zmax=zmax,
            kmax=kmax,
            lmax=lmax,
            npoints=npoints,
            **kwargs,
        )
    elif backend == "class":
        from corrtracers.cosmology.classy import CLASSCosmology

        return CLASSCosmology.from_params(
            params,
            zmin=zmin,
            zmax=zmax,
            kmax=kmax,
            lmax=lmax,
            npoints=npoints,
            **kwargs,
        )
    else:
        raise ValueError(f"Unknown backend: {backend}. Supported: 'camb', 'class'")


__all__ = [
    "BaseCosmology",
    "TransferFunction",
    "CAMBCosmology",
    "get_cosmology",
]

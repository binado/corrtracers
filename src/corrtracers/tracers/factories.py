"""Factory functions: the entry points for building tracers.

The factories validate and normalise their inputs on the host and return plain
frozen dataclasses, so the tracer classes themselves hold no setup logic.
"""

from __future__ import annotations

from corrtracers.beam import Beam
from corrtracers.bias import Bias
from corrtracers.noise import Noise, VelocityShot
from corrtracers.tracers.base import normalise_nz
from corrtracers.tracers.distance_counts import DistanceCounts
from corrtracers.tracers.lensing import CMBLensing, WeakLensing
from corrtracers.tracers.number_counts import NumberCounts
from corrtracers.tracers.velocity import PeculiarVelocity


def _require_term(
    density: bool, rsd: bool, magnification: float | None, png: float | None
) -> None:
    if not (density or rsd or magnification is not None or png is not None):
        raise ValueError(
            "a tracer needs at least one term: density, rsd, magnification or png"
        )


def galaxy_clustering(
    z,
    nz,
    bias: Bias,
    *,
    density: bool = True,
    rsd: bool = False,
    magnification: float | None = None,
    png: float | None = None,
    noise: Noise | None = None,
    beam: Beam | None = None,
) -> NumberCounts:
    r"""Number counts with redshift distribution ``n(z)`` (galaxies, binary black holes).

    Parameters
    ----------
    z, nz
        Redshift grid and (unnormalised) distribution; normalised to
        :math:`\int n\, dz = 1` here.
    bias
        Bias model.
    density, rsd
        Include intrinsic clustering and redshift-space distortions.
    magnification
        Slope :math:`s` of the cumulative counts; includes the magnification
        bias if given. Also the default of the runtime parameter ``s``.
    png
        Default response :math:`b_\phi`; includes local primordial
        non-Gaussianity if given. The runtime parameter is ``bphi``.
    noise, beam
        Optional noise spectrum and signal beam.
    """
    _require_term(density, rsd, magnification, png)
    z, nz = normalise_nz(z, nz)
    return NumberCounts(
        z,
        nz,
        bias,
        noise=noise,
        beam=beam,
        density=density,
        rsd=rsd,
        magnification=magnification,
        png=png,
    )


def distance_counts(
    dl,
    ndl,
    bias: Bias,
    *,
    density: bool = True,
    rsd: bool = False,
    magnification: float | None = None,
    png: float | None = None,
    noise: Noise | None = None,
    beam: Beam | None = None,
) -> DistanceCounts:
    r"""Number counts with a distribution ``ndl`` fixed in luminosity distance.

    Parameters
    ----------
    dl, ndl
        Luminosity-distance grid in Mpc (increasing) and (unnormalised)
        distribution; normalised to :math:`\int n\, dd_L = 1` here.
    bias, density, rsd, magnification, png, noise, beam
        As for :func:`galaxy_clustering`.
    """
    _require_term(density, rsd, magnification, png)
    dl, ndl = normalise_nz(dl, ndl)
    return DistanceCounts(
        dl,
        ndl,
        bias,
        noise=noise,
        beam=beam,
        density=density,
        rsd=rsd,
        magnification=magnification,
        png=png,
    )


def weak_lensing(
    z, nz, *, noise: Noise | None = None, beam: Beam | None = None
) -> WeakLensing:
    r"""Galaxy weak-lensing shear (E mode) for sources with ``n(z)``."""
    z, nz = normalise_nz(z, nz)
    return WeakLensing(z, nz, noise=noise, beam=beam)


def cmb_lensing(z_source: float = 1090.0, *, noise: Noise | None = None) -> CMBLensing:
    r"""CMB lensing convergence for a single source plane at ``z_source``."""
    return CMBLensing(z_source=z_source, noise=noise)


def peculiar_velocity(
    z, nz, *, noise: VelocityShot | None = None, beam: Beam | None = None
) -> PeculiarVelocity:
    r"""Radial peculiar velocities of sources with redshift distribution ``n(z)``."""
    z, nz = normalise_nz(z, nz)
    return PeculiarVelocity(z, nz, noise=noise, beam=beam)

"""Factory functions: the entry points for building tracers.

The factories validate and normalise their inputs on the host and return plain
frozen dataclasses, so the tracer classes themselves hold no setup logic.
"""

from __future__ import annotations

from corrtracers.bias import Bias
from corrtracers.noise import Noise, VelocityShot
from corrtracers.params import check_label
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
    label: str,
    z,
    nz,
    bias: Bias,
    *,
    density: bool = True,
    rsd: bool = False,
    magnification: float | None = None,
    png: float | None = None,
    noise: Noise | None = None,
) -> NumberCounts:
    r"""Number counts with redshift distribution ``n(z)`` (galaxies, binary black holes).

    Parameters
    ----------
    label
        Unique observable label (see :func:`~corrtracers.params.check_label`).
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
    noise
        Optional noise spectrum.
    """
    check_label(label)
    _require_term(density, rsd, magnification, png)
    z, nz = normalise_nz(z, nz)
    return NumberCounts(
        label,
        z,
        nz,
        bias,
        noise=noise,
        density=density,
        rsd=rsd,
        magnification=magnification,
        png=png,
    )


def gw_cbc_clustering(
    label: str,
    dl,
    ndl,
    bias: Bias,
    *,
    density: bool = True,
    rsd: bool = False,
    magnification: float | None = None,
    png: float | None = None,
    noise: Noise | None = None,
    area_deg2: float | None = None,
    evolution_bias: float = 0.0,
) -> DistanceCounts:
    r"""Gravitational-wave compact-binary coalescence counts binned in luminosity distance.

    Parameters
    ----------
    label
        Unique observable label.
    dl, ndl
        Luminosity-distance grid in Mpc (increasing) and (unnormalised)
        distribution; normalised to :math:`\int n\, dd_L = 1` here.
    bias, density, rsd, magnification, png, noise
        As for :func:`galaxy_clustering`. ``rsd`` and ``magnification`` evaluate
        the luminosity-distance-space expressions (LSD and LDS lensing), and
        ``magnification`` is the default of the gravitational-wave
        :math:`s = -\frac{1}{5}\, \partial\ln n / \partial\ln\sigma_{\mathrm{th}}`
        (signal-to-noise threshold :math:`\sigma_{\mathrm{th}}`; see
        :class:`~corrtracers.tracers.DistanceCounts`).
    area_deg2
        Typical sky-localisation area :math:`\Delta\Omega` in square degrees,
        damping each term's :math:`\ell` factor by
        :math:`\exp(-\ell(\ell+1)/\ell_d^2)` with
        :math:`\ell_d = \pi^{3/4}/\sqrt{\Delta\Omega}`.
    evolution_bias
        Default evolution bias :math:`b_e = \partial\ln n / \partial\ln a` when
        ``magnification`` is enabled; sets the default of runtime ``p["be"]``.
    """
    check_label(label)
    _require_term(density, rsd, magnification, png)
    if area_deg2 is not None and area_deg2 <= 0:
        raise ValueError("area_deg2 must be positive")
    dl, ndl = normalise_nz(dl, ndl)
    return DistanceCounts(
        label,
        dl,
        ndl,
        bias,
        noise=noise,
        area_deg2=area_deg2,
        density=density,
        rsd=rsd,
        magnification=magnification,
        png=png,
        evolution_bias=evolution_bias,
    )


def weak_lensing(label: str, z, nz, *, noise: Noise | None = None) -> WeakLensing:
    r"""Galaxy weak-lensing shear (E mode) for sources with ``n(z)``."""
    check_label(label)
    z, nz = normalise_nz(z, nz)
    return WeakLensing(label, z, nz, noise=noise)


def cmb_lensing(
    label: str, z_source: float = 1090.0, *, noise: Noise | None = None
) -> CMBLensing:
    r"""CMB lensing convergence for a single source plane at ``z_source``."""
    check_label(label)
    return CMBLensing(label, z_source=z_source, noise=noise)


def peculiar_velocity(
    label: str, z, nz, *, noise: VelocityShot | None = None
) -> PeculiarVelocity:
    r"""Radial peculiar velocities of sources with redshift distribution ``n(z)``."""
    check_label(label)
    z, nz = normalise_nz(z, nz)
    return PeculiarVelocity(label, z, nz, noise=noise)

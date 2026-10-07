r"""Integrators turning windows into per-:math:`\ell` angular spectra."""

from corrtracers.integrate.base import (
    Integrator,
    SourceFn,
    SpectraFn,
    spectra_from_sources,
)
from corrtracers.integrate.fftlog import FFTLog
from corrtracers.integrate.limber import Limber
from corrtracers.integrate.mellin import Mellin

__all__ = [
    "FFTLog",
    "Integrator",
    "Limber",
    "Mellin",
    "SourceFn",
    "SpectraFn",
    "spectra_from_sources",
]

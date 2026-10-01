r"""Integrators turning windows into source terms :math:`S(\ell, \mathrm{slot}, k)`."""

from corrtracers.integrate.fftlog import FFTLog
from corrtracers.integrate.limber import Limber

__all__ = ["FFTLog", "Limber"]

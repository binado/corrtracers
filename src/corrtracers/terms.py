r"""Term table: what the integrators need to know about each named term.

A *term* is one physical contribution to a tracer's kernel (``"density"``,
``"rsd"``, ``"magnification"``, ...). Tracers produce the radial window and the
:math:`\ell` factor of each term they carry (see :class:`~corrtracers.tracers.Tracer`);
this table holds the rest, which depends on the term name alone:

* ``bessel_derivative`` — order :math:`n` of the spherical Bessel derivative
  :math:`j_\ell^{(n)}(k\chi)` that projects the term;
* ``chi_power`` — the physical window carries a factor :math:`\chi^{p}` that FFTLog
  factors out (the transform kernel gets a power-law shift :math:`p`), as for the
  :math:`1/\chi` of lensing.

The wavenumber part of each term comes from
:func:`~corrtracers.transfers.compute_transfer_functions`.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Final, Mapping, NamedTuple


class TermRow(NamedTuple):
    """Integrator-facing description of one named term."""

    bessel_derivative: int
    chi_power: int


TERMS: Final[Mapping[str, TermRow]] = MappingProxyType(
    {
        "density": TermRow(0, 0),
        "rsd": TermRow(2, 0),
        "png": TermRow(0, 0),
        "velocity": TermRow(1, 0),
        "magnification": TermRow(0, -1),
        "lensing": TermRow(0, -1),
        "shear": TermRow(0, -1),
    }
)

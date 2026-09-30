"""CMB lensing convergence tracer."""

from __future__ import annotations

from dataclasses import dataclass, field

from jax.tree_util import register_dataclass

from corrtracers.noise import Noise
from corrtracers.terms import Lensing, Term
from corrtracers.tracers.base import Tracer


@register_dataclass
@dataclass(frozen=True)
class CMBLensing(Tracer):
    """CMB lensing convergence κ with the source plane at last scattering."""

    terms: tuple[Term, ...] = field(default_factory=lambda: (Lensing(),))
    noise: Noise | None = None
    beam: None = None

"""Galaxy-bias models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

from corrtracers.constants import DELTA_C
from corrtracers.cosmology.state import CosmoState


class Bias(Protocol):
    """Bias model ``b(z)``; parameters live in the tracer's ``p`` dict."""

    def default_params(self) -> dict[str, float]: ...

    def __call__(self, z: ArrayLike, state: CosmoState, p: dict) -> Array: ...


@register_dataclass
@dataclass(frozen=True)
class Linear:
    """Scale- and redshift-independent bias with free amplitude ``p["b"]``."""

    b0: float = 1.0

    def default_params(self) -> dict[str, float]:
        return {"b": self.b0}

    def __call__(self, z: ArrayLike, state: CosmoState, p: dict) -> Array:
        return p["b"] * jnp.ones_like(z)


def universal_bphi(b: ArrayLike, p: ArrayLike = 1.0) -> Array:
    r"""Return the universal response :math:`b_\phi = 2\delta_c(b-p)`.

    Parameters
    ----------
    b
        Eulerian density bias (scalar or array).
    p
        Formation-history parameter, used only to initialize the response.

    Returns
    -------
    Array
        Response bias, with the broadcast shape of ``b`` and ``p``.
    """
    return 2.0 * DELTA_C * (jnp.asarray(b) - jnp.asarray(p))

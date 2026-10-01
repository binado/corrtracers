"""Galaxy-bias models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import jax.numpy as jnp
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike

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

"""Constant power-spectrum tables, for validation against CAMB/CCL."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


@partial(register_dataclass, data_fields=["k", "pk"], meta_fields=["bounds"])
@dataclass(frozen=True)
class Tabulated:
    r"""Interpolate a fixed ``P(k, z=0)`` table in log-log space.

    The table does not depend on the cosmological parameters, so derivatives of
    the spectrum with respect to them vanish. Build it host-side with
    :meth:`from_ccl` or pass arrays from CAMB directly.

    Parameters
    ----------
    k
        Increasing wavenumbers in 1/Mpc.
    pk
        ``P_lin(k, z=0)`` in :math:`\mathrm{Mpc}^3`.
    bounds
        Trusted ``(k_min, k_max)``; defaults to the table ends.
    """

    k: Array
    pk: Array
    bounds: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        if np.ndim(self.k) != 1 or np.shape(self.k) != np.shape(self.pk):
            raise ValueError("k and pk must be one-dimensional arrays of equal length")
        if self.bounds is None:
            # Static metadata: fixed at construction so it survives tracing.
            k = np.asarray(self.k)
            object.__setattr__(self, "bounds", (float(k[0]), float(k[-1])))

    @property
    def k_range(self) -> tuple[float, float]:
        assert self.bounds is not None
        return self.bounds

    @classmethod
    def from_ccl(cls, cosmo: Any, k: npt.NDArray) -> Tabulated:
        """Tabulate ``pyccl`` linear P(k) at ``z = 0`` (``k`` in 1/Mpc)."""
        k = np.asarray(k, dtype=float)
        return cls(k=jnp.asarray(k), pk=jnp.asarray(cosmo.linear_power(k, 1.0)))

    def __call__(self, cosmo: Mapping[str, ArrayLike], k: ArrayLike) -> Array:
        del cosmo
        lnp = jnp.interp(jnp.log(k), jnp.log(self.k), jnp.log(self.pk))
        return jnp.exp(lnp)

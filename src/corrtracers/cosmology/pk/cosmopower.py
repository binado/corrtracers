"""CosmoPower-JAX emulator backend (optional extra ``corrtracers[emulator]``)."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Any, Mapping

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


@lru_cache(maxsize=None)
def _load(model: str) -> Any:
    try:
        from cosmopower_jax.cosmopower_jax import CosmoPowerJAX as _Emulator
    except ImportError as error:
        raise ImportError(
            "CosmoPowerJAX needs the optional emulator dependencies: "
            "`pip install corrtracers[emulator]`."
        ) from error
    return _Emulator(probe=model, verbose=False)


@lru_cache(maxsize=None)
def _modes(model: str) -> npt.NDArray:
    return np.asarray(_load(model).modes, dtype=float)


@partial(register_dataclass, data_fields=[], meta_fields=["model"])
@dataclass(frozen=True)
class CosmoPowerJAX:
    """Linear ``P(k, z=0)`` from the CosmoPower-JAX ``mpk_lin`` emulator.

    Inputs are the emulator-native ``omega_b, omega_cdm, h, n_s, ln10As`` at
    ``z = 0``; the output on the emulator's own ``modes`` (1/Mpc) is interpolated
    log-log onto the requested wavenumbers. The emulator is trained with massless
    neutrinos, so :class:`~corrtracers.Cosmology` must use ``m_nu = 0``.

    Parameters
    ----------
    model
        Emulator probe name understood by ``cosmopower_jax``.
    """

    model: str = "mpk_lin"

    #: Neutrino mass sum (eV) of the emulator's training set.
    m_nu = 0.0

    @property
    def k_range(self) -> tuple[float, float]:
        modes = _modes(self.model)
        return float(modes[0]), float(modes[-1])

    def __call__(self, cosmo: Mapping[str, ArrayLike], k: ArrayLike) -> Array:
        emulator = _load(self.model)
        x = jnp.stack(
            [
                jnp.asarray(cosmo["omega_b"]),
                jnp.asarray(cosmo["omega_cdm"]),
                jnp.asarray(cosmo["h"]),
                jnp.asarray(cosmo["n_s"]),
                jnp.asarray(cosmo["ln10As"]),
                jnp.zeros(()),
            ]
        )
        pk = emulator.predict(x).reshape(-1)
        modes = jnp.asarray(_modes(self.model))
        return jnp.exp(jnp.interp(jnp.log(k), jnp.log(modes), jnp.log(pk)))

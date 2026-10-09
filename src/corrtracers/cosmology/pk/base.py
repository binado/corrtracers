"""Protocol for linear power-spectrum backends."""

from __future__ import annotations

from typing import Mapping, Protocol

from jax import Array
from jax.typing import ArrayLike


class PowerSpectrum(Protocol):
    """Linear matter power spectrum at ``z = 0``.

    The redshift dependence is carried by the growth factor (rank-1 transfer),
    so backends only return the ``z = 0`` spectrum.

    Attributes
    ----------
    k_range
        ``(k_min, k_max)`` in 1/Mpc where the backend is trusted. Outside this
        range :class:`~corrtracers.cosmology.state.CosmoState` extrapolates the
        transfer function.
    """

    # Read-only, so backends may implement it as a field or a property.
    @property
    def k_range(self) -> tuple[float, float]: ...

    def __call__(self, cosmo: Mapping[str, ArrayLike], k: ArrayLike) -> Array:
        r"""Return ``P_lin(k, z=0)`` in :math:`\mathrm{Mpc}^3` for wavenumbers ``k`` in 1/Mpc."""
        ...

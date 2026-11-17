r"""Rank-1 angular-spectrum transfers from native cosmograd perturbations.

Projection assumes flat geometry and scale-independent growth. Distances are
in Mpc and Hubble rates and wavenumbers in 1/Mpc. CosmoPower growth is valid
only through z=5; CosmoPower with CMB lensing is unsupported.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.tree_util import register_dataclass
from jax.typing import ArrayLike


class Transfer(Enum):
    """Linear fields sourcing the tracer terms."""

    DENSITY = "density"
    WEYL = "weyl"
    VELOCITY = "velocity"
    CURVATURE = "curvature"


def density_transfer(
    state: Perturbations, k: ArrayLike, k_range: tuple[float, float]
) -> Array:
    r"""Return :math:`[k^3 P(k,0)/(2\pi^2\mathcal{P}_R(k))]^{1/2}`.

    Below the explicitly trusted range, hold the shape :math:`T/k^2` constant.
    Above it, continue the log slope measured between 0.9 k_max and k_max.
    """

    def raw(k: ArrayLike) -> Array:
        k = jnp.asarray(k)
        return jnp.sqrt(
            k**3
            * state.linear_matter_power_spectrum(k, 0.0)
            / (2.0 * jnp.pi**2 * state.primordial_power_spectrum(k))
        )

    lo, hi = k_range
    k = jnp.asarray(k)
    kc = jnp.clip(k, lo, hi)
    low = raw(kc) * (k / kc) ** 2
    top = raw(hi)
    slope = jnp.log(top / raw(0.9 * hi)) / jnp.log(1 / 0.9)
    return jnp.where(k > hi, top * (k / hi) ** slope, low)


def k_factor(
    state: Perturbations,
    kind: Transfer,
    k: ArrayLike,
    k_range: tuple[float, float],
) -> Array:
    """Wavenumber factor; density and potentials are dimensionless, velocity c=1."""
    k = jnp.asarray(k)
    if kind is Transfer.CURVATURE:
        return jnp.ones_like(k)
    density = density_transfer(state, k, k_range)
    if kind is Transfer.DENSITY:
        return density
    if kind is Transfer.WEYL:
        bg = state.background
        return (
            -1.5
            * bg.matter_density_parameter(0.0)
            * bg.hubble_constant**2
            * density
            / k**2
        )
    if kind is Transfer.VELOCITY:
        return density / k
    raise ValueError(f"unknown transfer {kind!r}")


def z_factor(state: Perturbations, kind: Transfer, z: ArrayLike) -> Array:
    """Redshift factor using the backend's native growth normalized at z=0."""
    z = jnp.asarray(z)
    if kind is Transfer.CURVATURE:
        return jnp.ones_like(z)
    growth = state.growth_function(z)
    if kind is Transfer.DENSITY:
        return growth
    if kind is Transfer.WEYL:
        return (1.0 + z) * growth
    if kind is Transfer.VELOCITY:
        return (
            state.background.hubble_parameter(z)
            * state.growth_rate(z)
            * growth
            / (1.0 + z)
        )
    raise ValueError(f"unknown transfer {kind!r}")


def transfer_factors(
    state: Perturbations,
    kind: Transfer,
    k_range: tuple[float, float],
) -> tuple[Callable[[ArrayLike], Array], Callable[[ArrayLike], Array]]:
    """Return the k and redshift functions whose product is the full transfer."""
    return lambda k: k_factor(state, kind, k, k_range), lambda z: z_factor(
        state, kind, z
    )


@register_dataclass
@dataclass(frozen=True)
class LinearFields:
    r"""Base linear transfer functions on one wavenumber grid.

    Computed once per grid by the integrator and shared by every tracer, since
    the matter transfer calls the linear power spectrum and is the only
    expensive piece of a term's k-part.

    Attributes
    ----------
    k
        Wavenumbers in 1/Mpc.
    matter
        Density transfer at :math:`z = 0`, :math:`[k^3 P(k, 0) / (2\pi^2 \mathcal{P}_R(k))]^{1/2}`,
        on ``k``.
    """

    k: Array
    matter: Array


def linear_fields(
    state: Perturbations, k: ArrayLike, k_range: tuple[float, float]
) -> LinearFields:
    """Base linear transfers of ``state`` on ``k`` (see :func:`density_transfer`)."""
    k = jnp.asarray(k)
    return LinearFields(k=k, matter=density_transfer(state, k, k_range))


def matter(fields: LinearFields, state: Perturbations) -> Array:
    r"""Matter density transfer :math:`T_\delta(k)`."""
    return fields.matter


def velocity(fields: LinearFields, state: Perturbations) -> Array:
    r"""Velocity transfer :math:`T_\delta(k) / k` (:math:`c = 1`)."""
    return fields.matter / fields.k


def weyl(fields: LinearFields, state: Perturbations) -> Array:
    r"""Weyl-potential transfer :math:`-\tfrac{3}{2}\Omega_m H_0^2\, T_\delta(k) / k^2`."""
    bg = state.background
    return (
        -1.5
        * bg.matter_density_parameter(0.0)
        * bg.hubble_constant**2
        * fields.matter
        / fields.k**2
    )


def unity(fields: LinearFields, state: Perturbations) -> Array:
    """Primordial-curvature transfer, identically one."""
    return jnp.ones_like(fields.k)

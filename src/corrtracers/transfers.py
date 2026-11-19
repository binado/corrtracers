r"""Wavenumber parts of the rank-1 linear transfers, from native cosmograd perturbations.

The redshift parts (growth) live in the radial windows of :mod:`corrtracers.physics`.
Projection assumes flat geometry and scale-independent growth. Distances are
in Mpc and Hubble rates and wavenumbers in 1/Mpc.

The linear spectrum is evaluated wherever the integrators place their
wavenumber grids, which may lie outside an emulator's trained range. Build
emulator backends with ``extrapolate=True`` for a controlled continuation;
otherwise their out-of-range behaviour applies. CosmoPower growth is valid only
through z=5; CosmoPower with CMB lensing is unsupported.
"""

import jax.numpy as jnp
from cosmograd import Perturbations
from jax import Array
from jax.typing import ArrayLike


def density_transfer(cosmology: Perturbations, k: ArrayLike) -> Array:
    r"""Return :math:`[k^3 P(k,0)/(2\pi^2\mathcal{P}_R(k))]^{1/2}`."""
    k = jnp.asarray(k)
    return jnp.sqrt(
        k**3
        * cosmology.linear_matter_power_spectrum(k, 0.0)
        / (2.0 * jnp.pi**2 * cosmology.primordial_power_spectrum(k))
    )


def compute_transfer_functions(
    cosmology: Perturbations, k: ArrayLike
) -> dict[str, Array]:
    r"""Wavenumber part :math:`T(k)` of every term in :data:`corrtracers.terms.TERMS`.

    The matter transfer, the only expensive piece (one linear power spectrum
    evaluation), is computed once and shared by every term.

    Parameters
    ----------
    cosmology
        Native cosmograd perturbations.
    k
        Wavenumbers in 1/Mpc.

    Returns
    -------
    dict
        ``{term: T(k)}``, each array with the shape of ``k``:

        - ``density``, ``rsd``: :math:`T_\delta(k)`;
        - ``velocity``: :math:`T_\delta(k) / k` (:math:`c = 1`);
        - ``magnification``, ``lensing``, ``shear``:
          :math:`-\tfrac{3}{2}\Omega_m H_0^2\, T_\delta(k) / k^2`;
        - ``png``: identically one.
    """
    k = jnp.asarray(k)
    matter = density_transfer(cosmology, k)
    bg = cosmology.background
    weyl = (
        -1.5 * bg.matter_density_parameter(0.0) * bg.hubble_constant**2 * matter / k**2
    )
    return {
        "density": matter,
        "rsd": matter,
        "png": jnp.ones_like(k),
        "velocity": matter / k,
        "magnification": weyl,
        "lensing": weyl,
        "shear": weyl,
    }

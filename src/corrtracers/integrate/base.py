r"""Integrator protocol (windows in, spectra out) and the helpers integrators share."""

from __future__ import annotations

from typing import Callable, Protocol, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from cosmograd import Perturbations
from jax import Array

from corrtracers.transfers import LinearFields

#: ``chi -> windows``: one ``(n_terms, n_chi)`` array per observable, on ``chi``,
#: with the observables' parameters and the cosmology closed over. The windows are
#: the physical radial windows, growth included.
WindowFn = Callable[[Array], Sequence[Array]]

#: ``fields -> transfers``: one ``(n_terms, n_k)`` array per observable, the
#: wavenumber part of each term's transfer on ``fields.k``.
TransferFn = Callable[[LinearFields], Sequence[Array]]


class Integrator(Protocol):
    r"""Turns the observables' windows into their signal spectra.

    Each integrator owns its :math:`\chi` grid, how it maps over :math:`\ell` and
    how it reduces sources to spectra; :class:`~corrtracers.Model` owns the
    tracers, parameters, noise and beams. Flat geometry and scale-independent
    growth are assumed.

    The redshift range ``[zmin, zmax]`` is part of the integrator: it fixes the
    extent of the :math:`\chi` grid (at the model's fiducial cosmology) and must
    cover the support of every window.
    """

    @property
    def zmin(self) -> float:
        r"""Lower redshift edge of the :math:`\chi` grid."""
        ...

    @property
    def zmax(self) -> float:
        r"""Upper redshift edge of the :math:`\chi` grid."""
        ...

    def spectra(
        self,
        terms: Sequence[Sequence[str]],
        windows: WindowFn,
        transfers: TransferFn,
        pref: npt.ArrayLike,
        ells: npt.NDArray,
        chi_range: tuple[float, float],
        cosmology: Perturbations,
        k_range: tuple[float, float],
    ) -> Array:
        r"""Signal spectra of every pair of observables.

        Parameters
        ----------
        terms
            The term names of each observable, in the order of its window rows
            (looked up in :data:`corrtracers.terms.TERMS`).
        windows
            Physical windows on a :math:`\chi` grid of the integrator's choosing.
        transfers
            Wavenumber parts of the transfers on a k grid of the integrator's
            choosing, from the shared :class:`~corrtracers.transfers.LinearFields`.
        pref
            The terms' :math:`\ell` factors, ``(n_ell, n_terms_total)`` in
            observable order.
        ells
            Multipoles. Static: host-side setup may need concrete values (FFTLog
            places its bias inside the Mellin strip at the smallest :math:`\ell`).
        chi_range
            :math:`(\chi_{\min}, \chi_{\max})` in Mpc covering every window, fixed
            at the fiducial cosmology.
        cosmology
            Native cosmograd perturbations for the current parameters.
        k_range
            Explicit trusted matter-power range in 1/Mpc.

        Returns
        -------
        Array
            ``(n_ell, n_obs, n_obs)`` signal spectra, beams and noise excluded,
            with the terms' :math:`\ell` factors applied.
        """
        ...


def validate_redshift_range(zmin: float, zmax: float) -> None:
    """Raise unless ``0 < zmin < zmax``."""
    if not 0.0 < zmin < zmax:
        raise ValueError(f"need 0 < zmin < zmax, got zmin={zmin}, zmax={zmax}")


def validate_batch_size(ell_batch_size: int) -> None:
    """Raise unless ``ell_batch_size`` is a positive number of multipoles."""
    if ell_batch_size < 1:
        raise ValueError(f"ell_batch_size must be positive, got {ell_batch_size}")


def flatten_terms(
    terms: Sequence[Sequence[str]],
) -> tuple[tuple[str, ...], npt.NDArray]:
    """All term names in observable order, and the observable index of each (sorted)."""
    flat = tuple(t for obs_terms in terms for t in obs_terms)
    obs_index = np.repeat(np.arange(len(terms)), [len(t) for t in terms])
    return flat, obs_index


def pair_spectra(
    src: Array, pref: Array, obs_index: npt.NDArray, n_obs: int, weight: Array
) -> Array:
    r"""Spectra :math:`\sum_k w_k\, S_i(k)\, S_j(k)` of one multipole.

    Each observable's terms are summed before the product: the k integral is
    bilinear, so this equals mixing the term-by-term spectra, at
    :math:`\mathcal{O}(n_\mathrm{obs}^2)` instead of :math:`\mathcal{O}(n_\mathrm{terms}^2)`.

    Parameters
    ----------
    src
        Sources of every term, ``(n_terms, n_k)``.
    pref
        The terms' :math:`\ell` factors at this multipole, ``(n_terms,)``.
    obs_index
        Observable index of each term, sorted (from :func:`flatten_terms`).
    n_obs
        Number of observables.
    weight
        Quadrature weights including the primordial spectrum, ``(n_k,)``.

    Returns
    -------
    Array
        ``(n_obs, n_obs)`` spectra.
    """
    obs = jax.ops.segment_sum(
        src * pref[:, None],
        jnp.asarray(obs_index),
        num_segments=n_obs,
        indices_are_sorted=True,
    )
    return jnp.einsum("ik,jk->ij", obs * weight, obs)


def trapezoid_weights(n: int, step: float) -> Array:
    """Trapezoid weights of ``n`` uniform nodes with spacing ``step``."""
    return jnp.full(n, step).at[jnp.array([0, -1])].multiply(0.5)


def map_ells(
    one_ell: Callable[[Array, Array], Array],
    ells: npt.ArrayLike,
    pref: npt.ArrayLike,
    ell_batch_size: int,
) -> Array:
    r"""``one_ell(ell, pref)`` over the multipoles, ``ell_batch_size`` at a time.

    Only each multipole's result leaves the map, never its sources. The body is
    checkpointed, so reverse mode stores only each batch's inputs and recomputes
    the body on the backward sweep instead of storing every batch's residuals.
    """
    ells = jnp.asarray(ells)
    return jax.lax.map(
        # lax.map passes the slice as one pytree
        jax.checkpoint(lambda xs: one_ell(*xs), prevent_cse=False),
        (ells, jnp.asarray(pref)),
        batch_size=min(ell_batch_size, ells.shape[0]),
    )

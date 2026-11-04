"""Gaussian log-likelihood of angular spectra with a fixed Knox covariance."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax import Array
from jax.typing import ArrayLike

from corrtracers.fisher import GaussianCovariance, _pairs
from corrtracers.model import Cl


def knox_covariance(
    total: ArrayLike,
    ells: ArrayLike,
    f_sky: ArrayLike | None = None,
    *,
    geometry: ArrayLike | None = None,
) -> npt.NDArray[np.floating]:
    r"""Gaussian (Knox) covariance of the unique-pair spectra.

    .. math::

        \mathrm{Cov}\left(C_\ell^{ab}, C_\ell^{cd}\right)
            = \frac{C_\ell^{ac} C_\ell^{bd} + C_\ell^{ad} C_\ell^{bc}}{2\ell + 1}
            \, \frac{f_{abcd}}{f_{ab}\, f_{cd}},

    with :math:`f_{ab} = \min(f_a, f_b)` and
    :math:`f_{abcd} = \min(f_a, f_b, f_c, f_d)` when ``f_sky`` is given per
    observable (nested footprints assumed), or using the static pair-geometry
    matrix ``geometry`` (:meth:`GaussianCovariance.pair_geometry`) directly.
    With one sky fraction it reduces to the usual
    :math:`1/((2\ell+1) f_\mathrm{sky})`.

    Parameters
    ----------
    total
        ``(n_ell, n_obs, n_obs)`` signal plus noise, :math:`C`.
    ells
        ``(n_ell,)`` multipoles.
    f_sky
        ``(n_obs,)`` sky fraction of each observable
        (:meth:`GaussianCovariance.f_sky_vector`), unless ``geometry`` is
        passed directly.
    geometry
        Optional ``(n_pair, n_pair)`` static geometry ratio
        :math:`f_{\alpha\beta} / (f_\alpha f_\beta)`
        (:meth:`GaussianCovariance.pair_geometry`), overriding ``f_sky``.

    Returns
    -------
    numpy.ndarray
        ``(n_ell, n_pair, n_pair)``, pairs ordered as ``numpy.triu_indices(n_obs)``
        (``(0, 0), (0, 1), ..., (1, 1), ...``).
    """
    c = np.asarray(total, dtype=float)
    ells_arr = np.asarray(ells, dtype=float)
    a, b = _pairs(c.shape[-1])
    ac = c[:, a[:, None], a[None, :]]
    bd = c[:, b[:, None], b[None, :]]
    ad = c[:, a[:, None], b[None, :]]
    bc = c[:, b[:, None], a[None, :]]
    if geometry is not None:
        scale = np.asarray(geometry, dtype=float)
    else:
        if f_sky is None:
            raise ValueError("Either f_sky or geometry must be provided")
        f = np.asarray(f_sky, dtype=float)
        f_pair = np.minimum(f[a], f[b])
        f_quad = np.minimum(f_pair[:, None], f_pair[None, :])
        scale = f_quad / (f_pair[:, None] * f_pair[None, :])
    return (ac * bd + ad * bc) / (2.0 * ells_arr + 1.0)[:, None, None] * scale


def _masked_precision(
    cov: npt.NDArray[np.floating],
    active: npt.NDArray[np.bool_],
    ells: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Inverse of ``cov`` on the active pairs of each multipole, zero elsewhere.

    Inactive rows and columns are replaced by the identity before the batched
    Cholesky factorisation, so every multipole keeps the same shape.
    """
    both = active[:, :, None] & active[:, None, :]
    padded = np.where(both, cov, np.eye(cov.shape[-1]))
    try:
        chol = np.linalg.cholesky(padded)
    except np.linalg.LinAlgError:
        bad = []
        for ell, block in zip(ells, padded):
            try:
                np.linalg.cholesky(block)
            except np.linalg.LinAlgError:
                bad.append(float(ell))
        raise ValueError(
            f"Knox covariance is not positive definite at ell = {bad}"
        ) from None
    inv_chol = np.linalg.inv(chol)
    precision = np.einsum("lki,lkj->lij", inv_chol, inv_chol)
    return np.where(both, precision, 0.0)


def gaussian_loglike(
    cl_fn: Callable[..., Cl],
    data: Cl,
    cov: GaussianCovariance,
    *,
    fiducial: Cl | None = None,
    observables: str | Sequence[str] | None = None,
) -> Callable[[Any], Array]:
    r"""Gaussian log-likelihood of the unique-pair spectra, Knox covariance fixed.

    .. math::

        \ln L(\theta) = -\frac{1}{2} \sum_\ell
            \left[d_\ell - C_\ell(\theta)\right]^\mathsf{T}
            \mathrm{Cov}_\ell^{-1}
            \left[d_\ell - C_\ell(\theta)\right],

    where :math:`d_\ell` and :math:`C_\ell(\theta)` stack the unique pairs
    :math:`C_\ell^{ab}`, :math:`a \le b`, of the total (signal plus noise)
    spectra of ``data`` and ``cl_fn(theta)``, and :math:`\mathrm{Cov}_\ell` is
    :func:`knox_covariance` at ``fiducial``. The covariance does not depend on
    :math:`\theta` and the normalisation constant is dropped, so
    :math:`\ln L = 0` on noiseless (Asimov) data at the true parameters, and
    :math:`-\partial^2 \ln L` there is the Fisher matrix of
    :func:`~corrtracers.fisher_from_spectra` (and of :func:`~corrtracers.fisher`
    when ``f_sky`` is uniform and selection forms complete field subsets).

    The precision is factorised once on the host when this function is called,
    and the returned function is pure: wrap it in ``jax.jit``,
    ``jax.value_and_grad`` (e.g. for NUTS) or ``jax.vmap``. It holds
    ``n_ell * n_pair**2`` floats, ``n_pair = n_obs (n_obs + 1) / 2``.

    Parameters
    ----------
    cl_fn
        ``theta -> Cl``, with the labels of ``data``. Noise is part of the model
        spectra, so :math:`\theta`-dependent noise is differentiated.
    data
        Observed spectra (concrete arrays). ``data.total`` is the data vector.
    cov
        Sky fractions and multipole ranges (field-level or pair-specific).
    fiducial
        Spectra at which the covariance is evaluated; defaults to ``data``.
        Pass the model at the fiducial parameters when ``data`` is noisy.
    observables
        ``fnmatch`` globs on the labels (``"g*"``); ``None`` keeps all of them.
        Pairs with an excluded observable are dropped, as in
        :func:`~corrtracers.fisher_from_spectra`.

    Returns
    -------
    Callable
        ``theta -> ln L`` (scalar).

    Raises
    ------
    ValueError
        If ``observables`` matches no label, the labels of ``fiducial`` differ
        from those of ``data``, or the covariance is not positive definite at
        some :math:`\ell` (the message lists them). The returned function raises
        at trace time if ``cl_fn`` returns other labels than ``data``.

    Examples
    --------
    >>> data = jax.jit(model.cl)(theta_fid)
    >>> loglike = jax.jit(ct.gaussian_loglike(model.cl, data, cov))
    >>> value, grad = jax.value_and_grad(loglike)(theta_fid)
    """
    labels = data.labels
    fiducial = data if fiducial is None else fiducial
    if fiducial.labels != labels:
        raise ValueError(
            f"fiducial labels {fiducial.labels} differ from data labels {labels}"
        )
    ells = np.asarray(data.ells, dtype=float)
    a, b, active = cov.unique_pair_selection(ells, labels, observables)
    geometry = cov.pair_geometry(labels)

    knox = knox_covariance(fiducial.total, ells, geometry=geometry)
    precision = jnp.asarray(_masked_precision(knox, active, ells))
    d = jnp.asarray(np.asarray(data.total)[:, a, b])
    mask = jnp.asarray(active)

    def loglike(theta: Any) -> Array:
        cl = cl_fn(theta)
        if cl.labels != labels:
            raise ValueError(
                f"cl_fn labels {cl.labels} differ from data labels {labels}"
            )
        r = jnp.where(mask, d - cl.total[:, a, b], 0.0)
        return -0.5 * jnp.einsum("li,lij,lj->", r, precision, r)

    return loglike

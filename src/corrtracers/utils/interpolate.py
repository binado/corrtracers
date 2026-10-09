"""JAX interpolation on uniform grids."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array, lax
from jax.typing import ArrayLike


def hermite_cubic_interpolator(t: Array, w: Array, dw: Array, h: float) -> Array:
    r"""Cubic Hermite interpolation of rows ``w`` on a uniform grid, zero outside.

    On the cell :math:`[x_i, x_{i+1}]` with :math:`s = t - i \in [0, 1]`,

    .. math::

        w(s) = h_{00}(s)\, w_i + h_{10}(s)\, h\, w'_i
            + h_{01}(s)\, w_{i+1} + h_{11}(s)\, h\, w'_{i+1},

    with the cubic Hermite basis :math:`h_{00} = 2s^3 - 3s^2 + 1`,
    :math:`h_{10} = s^3 - 2s^2 + s`, :math:`h_{01} = -2s^3 + 3s^2` and
    :math:`h_{11} = s^3 - s^2`. The interpolant is :math:`C^1`, so second
    differences on scales below ``h`` converge to the rows' curvature, unlike
    linear interpolation, whose second differences vanish inside cells and spike
    at nodes. A uniform grid locates the cell with one ``floor`` instead of a
    search over the knots.

    Parameters
    ----------
    t
        Fractional node indices :math:`(x - x_0)/h` of the query points, any shape.
    w
        Values at the nodes, shape ``(n_rows, n)``.
    dw
        Slopes :math:`dw/dx` at the nodes, shape ``(n_rows, n)``.
    h
        Grid step in :math:`x`.

    Returns
    -------
    Array
        Interpolated rows, shape ``(n_rows, *t.shape)``; zero for ``t`` outside
        :math:`[0, n - 1]`.
    """
    n = w.shape[-1]
    i = jnp.clip(jnp.floor(t).astype(int), 0, n - 2)
    s = t - i
    s2, s3 = s * s, s * s * s
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    out = (
        h00 * w[:, i] + h10 * h * dw[:, i] + h01 * w[:, i + 1] + h11 * h * dw[:, i + 1]
    )
    return jnp.where((t >= 0) & (t <= n - 1), out, 0.0)


def hermite_cubic_shift(
    w_padded: Array, dw_padded: Array, delta: ArrayLike, h: float, pad: int
) -> Array:
    r"""Rows of :func:`hermite_cubic_interpolator` read at every node shifted by ``delta``.

    Equals ``hermite_cubic_interpolator(arange(n) + delta, w, dw, h)``. A constant
    shift :math:`\delta = a + s`, with :math:`a = \lfloor\delta\rfloor`, puts every
    query in a cell at the same offset :math:`s`, so the Hermite weights are
    scalars and

    .. math::

        w(j + \delta) = h_{00}(s)\, w_{j+a} + h_{10}(s)\, h\, w'_{j+a}
            + h_{01}(s)\, w_{j+a+1} + h_{11}(s)\, h\, w'_{j+a+1}

    combines two contiguous slices of the rows instead of gathering each query.
    That matters under ``jax.jacfwd``, where per-element gathers act on rows with
    a leading tangent axis.

    Parameters
    ----------
    w_padded
        Values at the nodes, zero-padded by ``pad`` on the left and ``pad + 1`` on
        the right, shape ``(n_rows, n + 2 * pad + 1)``.
    dw_padded
        Slopes :math:`dw/dx` at the nodes, padded as ``w_padded``.
    delta
        Shift in nodes, a scalar with :math:`|\delta| \le` ``pad``.
    h
        Grid step in :math:`x`.
    pad
        Static pad width; shifts beyond it are clamped silently.

    Returns
    -------
    Array
        Shifted rows, shape ``(n_rows, n)``; zero where :math:`j + \delta` is
        outside :math:`[0, n - 1]`.
    """
    n = w_padded.shape[-1] - 2 * pad - 1
    delta = jnp.asarray(delta)
    a = jnp.floor(delta)
    s = delta - a
    s2, s3 = s * s, s * s * s
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    start = pad + a.astype(int)
    blk = lax.dynamic_slice_in_dim(w_padded, start, n + 1, axis=-1)
    dblk = lax.dynamic_slice_in_dim(dw_padded, start, n + 1, axis=-1)
    out = (
        h00 * blk[:, :-1]
        + h10 * h * dblk[:, :-1]
        + h01 * blk[:, 1:]
        + h11 * h * dblk[:, 1:]
    )
    # The boundary cells read the zero pad; mask as hermite_cubic_interpolator does.
    t = jnp.arange(n) + delta
    return jnp.where((t >= 0) & (t <= n - 1), out, 0.0)


def three_point_slopes(xp: ArrayLike, fp: ArrayLike) -> Array:
    r"""Second-order node slopes of ``fp`` on the increasing grid ``xp``.

    The interior slope is the derivative of the parabola through three neighbouring
    nodes, the secants :math:`\delta_{k-1}, \delta_k` weighted by the opposite
    steps,

    .. math::

        d_k = \frac{h_k\, \delta_{k-1} + h_{k-1}\, \delta_k}{h_{k-1} + h_k},

    which is their mean on a uniform grid. The end slopes are the end secants.

    Parameters
    ----------
    xp
        Increasing abscissae, shape ``(n,)`` with ``n >= 2``.
    fp
        Values at ``xp``, shape ``(n,)``.

    Returns
    -------
    Array
        Slopes :math:`df/dx` at ``xp``, shape ``(n,)``.
    """
    xp = jnp.asarray(xp)
    fp = jnp.asarray(fp)
    h = jnp.diff(xp)
    delta = jnp.diff(fp) / h
    interior = (h[1:] * delta[:-1] + h[:-1] * delta[1:]) / (h[:-1] + h[1:])
    return jnp.concatenate([delta[:1], interior, delta[-1:]])


def cubic_interp(
    x: ArrayLike,
    xp: ArrayLike,
    fp: ArrayLike,
    left: float = 0.0,
    right: float = 0.0,
) -> Array:
    r"""Local cubic Hermite interpolation; a :math:`C^1` ``jnp.interp``.

    Cubic Hermite interpolation with the slopes of :func:`three_point_slopes`, on
    any increasing grid. Unlike linear interpolation, :math:`df/dx` is continuous
    and second-order accurate, so the derivative with respect to a
    :math:`\theta`-dependent query point, :math:`f'(x)\, \partial_\theta x`, has
    no jumps at the nodes. With ``jnp.interp`` those jumps alias when ``x`` samples
    ``xp`` at a comparable or coarser step, and quadratures of
    :math:`\partial_\theta f` then depend on the phase of the two grids. The
    interpolant may overshoot slightly next to sharp features.

    Parameters
    ----------
    x
        Query points, any shape.
    xp
        Increasing abscissae, shape ``(n,)`` with ``n >= 2``.
    fp
        Values at ``xp``, shape ``(n,)``.
    left, right
        Values for ``x < xp[0]`` and ``x > xp[-1]``.

    Returns
    -------
    Array
        Interpolated values, shape of ``x``.
    """
    x = jnp.asarray(x)
    xp = jnp.asarray(xp)
    fp = jnp.asarray(fp)
    dp = three_point_slopes(xp, fp)
    i = jnp.clip(jnp.searchsorted(xp, x, side="right") - 1, 0, xp.shape[0] - 2)
    h = xp[i + 1] - xp[i]
    s = (x - xp[i]) / h
    s2, s3 = s * s, s * s * s
    h00, h10 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s
    h01, h11 = -2 * s3 + 3 * s2, s3 - s2
    out = h00 * fp[i] + h10 * h * dp[i] + h01 * fp[i + 1] + h11 * h * dp[i + 1]
    out = jnp.where(x < xp[0], left, out)
    return jnp.where(x > xp[-1], right, out)

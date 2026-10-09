"""JAX interpolation on uniform grids."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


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

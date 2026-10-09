"""Cubic Hermite interpolation."""

import interpax
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

from corrtracers.utils.interpolate import cubic_interp, hermite_cubic_interpolator


@pytest.fixture
def window_rows() -> tuple[npt.NDArray, npt.NDArray]:
    """Two windows on a uniform ``ln χ`` grid: a smooth bump and a sharp-edged bin."""
    x = np.linspace(np.log(10.0), np.log(9000.0), 300)
    bump = np.exp(-0.5 * ((x - 7.5) / 0.3) ** 2)
    edges = 1.0 / (1.0 + np.exp(-(x - 7.4) / 0.01)) / (1.0 + np.exp((x - 7.6) / 0.01))
    return x, np.stack([bump, edges])


def test_hermite_cubic_interpolator_matches_interpax_cubic(
    window_rows: tuple[npt.NDArray, npt.NDArray],
) -> None:
    x, w = window_rows
    h = float(x[1] - x[0])
    dw = np.gradient(w, h, axis=-1)
    xq = np.random.default_rng(0).uniform(x[0], x[-1], 2000)
    expected = interpax.interp1d(xq, x, w.T, method="cubic", fx=dw.T).T
    got = hermite_cubic_interpolator(
        jnp.asarray((xq - x[0]) / h), jnp.asarray(w), jnp.asarray(dw), h
    )
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-10)


def test_hermite_cubic_interpolator_outside_grid_is_zero(
    window_rows: tuple[npt.NDArray, npt.NDArray],
) -> None:
    x, w = window_rows
    t = jnp.array([-1.5, -1e-9, len(x) - 1 + 1e-9, len(x) + 3.0])
    got = hermite_cubic_interpolator(
        t, jnp.asarray(w), jnp.asarray(np.ones_like(w)), 0.1
    )
    np.testing.assert_array_equal(got, 0.0)


@pytest.fixture
def nonuniform_grid() -> npt.NDArray:
    return np.sort(np.random.default_rng(1).uniform(0.0, 3.0, 200))


def test_cubic_interp_uniform_grid_matches_interpax_cubic(
    window_rows: tuple[npt.NDArray, npt.NDArray],
) -> None:
    x, w = window_rows
    xq = np.random.default_rng(2).uniform(x[0], x[-1], 2000)
    expected = interpax.interp1d(xq, x, w[1], method="cubic")
    got = cubic_interp(jnp.asarray(xq), x, w[1])
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-12)


def test_cubic_interp_nonuniform_grid_is_exact_for_quadratics(
    nonuniform_grid: npt.NDArray,
) -> None:
    x = nonuniform_grid
    f = lambda t: 0.5 - 1.3 * t + 0.7 * t**2  # noqa: E731
    # Away from the end cells, whose end slopes are only secants.
    xq = np.random.default_rng(3).uniform(x[1], x[-2], 1000)
    np.testing.assert_allclose(cubic_interp(xq, x, f(x)), f(xq), rtol=0.0, atol=1e-12)


def test_cubic_interp_outside_grid_returns_fill_values(
    nonuniform_grid: npt.NDArray,
) -> None:
    x = nonuniform_grid
    xq = jnp.array([x[0] - 1.0, x[0] - 1e-9, x[-1] + 1e-9, x[-1] + 1.0])
    got = cubic_interp(xq, x, np.ones_like(x), left=-1.0, right=2.0)
    np.testing.assert_array_equal(got, [-1.0, -1.0, 2.0, 2.0])


def test_cubic_interp_derivative_is_continuous_at_nodes(
    nonuniform_grid: npt.NDArray,
) -> None:
    x = nonuniform_grid
    fp = np.sin(3.0 * x)
    slope = jax.vmap(jax.grad(lambda t: cubic_interp(t, x, fp)))
    nodes = x[1:-1]
    eps = 1e-9 * (x[-1] - x[0])
    np.testing.assert_allclose(
        slope(jnp.asarray(nodes - eps)), slope(jnp.asarray(nodes + eps)), atol=1e-6
    )

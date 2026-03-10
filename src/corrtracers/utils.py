from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from scipy.interpolate import CubicSpline


@njit(cache=True, parallel=True)
def batch_interp(
    x_grid: npt.NDArray, y_grid: npt.NDArray, x_new: npt.NDArray
) -> npt.NDArray:
    """
    Numba optimized batch linear interpolation.

    Parameters
    ----------
    x_grid : ndarray
        Grid x values, shape (n_batch, n_grid)
    y_grid : ndarray
        Grid y values, shape (n_batch, n_grid)
    x_new : ndarray
        Target x values, shape (n_batch, n_target)

    Returns
    -------
    out : ndarray
        Interpolated values, shape (n_batch, n_target)
    """
    n_batch = x_grid.shape[0]
    n_out = x_new.shape[1]
    out = np.empty((n_batch, n_out), dtype=y_grid.dtype)

    for i in prange(n_batch):  # type: ignore[misc]
        # np.interp is supported natively in Numba
        out[i, :] = np.interp(x_new[i], x_grid[i], y_grid[i])

    return out


def decompose_separable_projection(f: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Decomposes an array f into factors g and h using Marginalization and Projection.

    This method estimates the global shape of h(y) by summing (marginalizing)
    over all other dimensions, and then projects f onto this vector to find g(x).

    This is computationally cheaper than SVD but requires that the signal
    component g(x) does not sum to zero across the batch/x dimensions.

    Parameters
    ----------
    f : npt.NDArray
        Input array of shape (*batch_shape, nx, ny). Must be at least 2D.

    Returns
    -------
    g : npt.NDArray
        Array of shape (*batch_shape, nx). The x-dependent component.
    h : npt.NDArray
        Array of shape (ny,). The global y-dependent component.
        Normalized such that its L2 norm is 1.

    Raises
    ------
    ValueError
        If the input array `f` has fewer than 2 dimensions or if the
        marginalization results in a zero-vector (signal averages to zero).
    """
    if f.ndim < 2:
        raise ValueError(f"Input array must be at least 2D, got shape {f.shape}")

    # 1. Estimate h(y) via Marginalization (Summation)
    # We sum over all axes except the last one (y).
    # Mathematically: h_est(y) = Sum_{b, x} f(b, x, y)
    # This averages out noise effectively, assuming sum(g) != 0.
    axes_to_sum = tuple(range(f.ndim - 1))
    h_unscaled = np.sum(f, axis=axes_to_sum)

    # 2. Check for Signal Cancellation
    # If g(x) oscillates (e.g., sine wave) and sums to zero, h_unscaled will be noise.
    if np.allclose(h_unscaled, 0):
        raise ValueError(
            "Marginalization failed: The sum of the signal across batches/x is zero. "
            "Use the SVD method instead."
        )

    # 3. Enforce Positivity Constraint
    # If the total area of h is negative, flip the sign.
    if np.sum(h_unscaled) < 0:
        h_unscaled *= -1

    # 4. Normalize h
    # We use L2 normalization to keep the math consistent with SVD conventions.
    norm_h = np.linalg.norm(h_unscaled)
    h = h_unscaled / norm_h

    # 5. Calculate g(x) via Projection
    # Instead of dividing f / h (unstable), we project f onto h.
    # Mathematically: g = (f . h) / (h . h). Since h is normalized, (h . h) = 1.
    # We contract the last axis of f with the only axis of h.
    g = np.tensordot(f, h, axes=([f.ndim - 1], [0]))

    return g, h


def decompose_separable_batched(f: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Decomposes a multi-dimensional array f into two factors g and h using SVD,
    assuming f factorizes as f(..., x, y) ~ g(..., x) * h(y).

    This function treats the last dimension as the global shared coordinate 'y'
    and the second-to-last dimension as the local coordinate 'x'. All preceding
    dimensions are treated as batch dimensions.

    The sign ambiguity of the SVD is resolved by enforcing that the sum of h(y)
    is positive.

    Parameters
    ----------
    f : npt.NDArray
        Input array of shape (*batch_shape, nx, ny). Must be at least 2D.
        Represents the function values f(x, y) across multiple batches.

    Returns
    -------
    g : npt.NDArray
        Array of shape (*batch_shape, nx). Represents the x-dependent component
        combined with the amplitude of the signal.
    h : npt.NDArray
        Array of shape (ny,). Represents the normalized, global y-dependent
        component.

    Raises
    ------
    ValueError
        If the input array `f` has fewer than 2 dimensions.

    Notes
    -----
    This implementation reshapes the input into a "tall" matrix of shape
    (Batch * Nx, Ny) to perform a single SVD. This ensures that the extracted
    h(y) vector is the optimal least-squares fit across the entire dataset
    simultaneously.
    """
    if f.ndim < 2:
        raise ValueError(f"Input array must be at least 2D, got shape {f.shape}")

    # 1. Capture Dimensions
    *batch_shape, nx, ny = f.shape

    # 2. Stack dimensions for Global SVD
    # Reshape to (Batch * Nx, Ny). We merge all batch and x dimensions
    # to find the single best 'h' vector that satisfies all data.
    f_stacked = f.reshape(-1, ny)

    # 3. Perform SVD
    # full_matrices=False is optimized for non-square matrices
    U, S, Vt = np.linalg.svd(f_stacked, full_matrices=False)

    # 4. Extract Rank-1 Components
    sigma = S[0]  # The dominant singular value
    u_vec = U[:, 0]  # The combined batch+x variation
    v_vec = Vt[0, :]  # The global y variation (h)

    # 5. Enforce Positivity Constraint
    # We check if the integral (sum) of the vector is negative.
    # If so, we flip both vectors to maintain mathematical equality
    # while satisfying the physical constraint that h(y) > 0.
    if np.sum(v_vec) < 0:
        v_vec *= -1
        u_vec *= -1

    # 6. Reshape and Scale
    # Reshape g back to (*batch_shape, nx)
    g = u_vec.reshape(*batch_shape, nx)
    h = v_vec

    # Assign the amplitude (sigma) to g(x), leaving h(y) normalized.
    g = g * sigma

    return g, h


def decompose_separable_batched_low_rank(
    f: npt.NDArray,
    n_modes: int,
) -> tuple[npt.NDArray, npt.NDArray]:
    """
    Decompose a batched array into a truncated low-rank SVD expansion.

    This generalizes `decompose_separable_batched` by returning the first
    `n_modes` separable components of the global SVD of the reshaped array.

    Parameters
    ----------
    f : npt.NDArray
        Input array of shape (*batch_shape, nx, ny). Must be at least 2D.
    n_modes : int
        Number of separable modes to retain. Must be positive.

    Returns
    -------
    g_modes : npt.NDArray
        Array of shape (n_modes, *batch_shape, nx). Each slice along the first
        axis contains the x-dependent factor for one retained SVD mode, scaled
        by its singular value.
    h_modes : npt.NDArray
        Array of shape (n_modes, ny). Each row contains the corresponding
        y-dependent factor, with its sign fixed so that the row sum is positive.
    """
    if f.ndim < 2:
        raise ValueError(f"Input array must be at least 2D, got shape {f.shape}")
    if n_modes < 1:
        raise ValueError(f"n_modes must be positive, got {n_modes}")

    *batch_shape, nx, ny = f.shape
    f_stacked = f.reshape(-1, ny)
    u, s, vt = np.linalg.svd(f_stacked, full_matrices=False)

    n_modes = min(n_modes, s.shape[0])
    g_modes = (u[:, :n_modes] * s[:n_modes]).T.reshape(n_modes, *batch_shape, nx)
    h_modes = vt[:n_modes, :].copy()

    signs = np.where(np.sum(h_modes, axis=1) < 0.0, -1.0, 1.0)
    g_modes *= signs.reshape((n_modes,) + (1,) * (g_modes.ndim - 1))
    h_modes *= signs[:, None]

    return g_modes, h_modes


def create_array(
    xmin: float,
    xmax: float,
    num_points: int,
    spacing: Literal["linear", "geometric"] = "linear",
) -> npt.NDArray:
    array_fn = np.geomspace if spacing == "geometric" else np.linspace
    return array_fn(xmin, xmax, num_points)


def get_key_recursive(
    dictionary: dict,
    *keys: str,
    sep: str | None = None,
    silent: bool = False,
    fallback: Any | None = None,
) -> Any:
    iter = keys if sep is None else keys[0].split(sep)
    res = dictionary
    try:
        for key in iter:
            res = res[key]
        return res
    except (KeyError, TypeError) as err:
        if silent:
            return fallback

        raise err


def get_config_key(
    config: dict,
    key: str,
    sep: str = ".",
    default: Any | None = None,
) -> Any:
    silent = default is not None
    return get_key_recursive(config, key, sep=sep, silent=silent, fallback=default)


def get_required(config: dict[str, Any], key: str) -> Any:
    try:
        return config[key]
    except KeyError:
        raise KeyError(f"{key} is a required argument for setting the cosmology")


def get_either(config: dict[str, Any], key_1: str, key_2: str) -> tuple[str, Any]:
    value_1 = config.get(key_1)
    value_2 = config.get(key_2)
    if value_1 is None and value_2 is None:
        raise KeyError(
            f"One of {key_1} or {key_2} is required for setting the cosmology"
        )
    elif value_1 is not None:
        return key_1, value_1
    elif value_2 is not None:
        return key_2, value_2
    else:
        raise ValueError


def safe_interpolate(
    x: npt.NDArray, y: npt.NDArray, new_x: npt.NDArray, fill_value: float = 0, **kwargs
) -> npt.NDArray:
    """Safely interpolate y values at new_x positions.

    Defaults to using natural cubic spline interpolation. Out-of-bounds
    values are filled with `fill_value`. Extra keyword arguments are passed
    to `CubicSpline`.

    """
    bc_type = kwargs.get("bc_type", "natural")
    extrapolate = kwargs.get("extrapolate", False)
    interpolator = CubicSpline(x, y, bc_type=bc_type, extrapolate=extrapolate)
    new_y = interpolator(new_x)
    new_y = np.nan_to_num(new_y, nan=fill_value)
    return new_y


def configure_logging(level: int = logging.INFO) -> None:
    fmt = "%(asctime)s [%(levelname)s] (%(name)s): %(message)s"
    logging.basicConfig(level=level, format=fmt)


def get_figure_size(
    nrows: int = 1,
    ncols: int = 1,
    width: float | Literal["thesis", "beamer"] = 433.62,
    fraction: float = 1,
) -> tuple[float, float]:
    """Calculate figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    nrows : int, optional
        Number of rows in the subplot grid, by default 1.
    ncols : int, optional
        Number of columns in the subplot grid, by default 1.
    width : float or {"thesis", "beamer"}, optional
        The width of the figure. Can be a float in points, or a preset
        string for standard document widths ('thesis' or 'beamer'),
        by default 433.62, which is the column width for an article.
    fraction : float, optional
        The fraction of the `width` that the figure should occupy,
        by default 1.

    Returns
    -------
    tuple[float, float]
        The calculated figure size (width, height) in inches.
    """
    if width == "thesis":
        width_pt = 426.79135
    elif width == "beamer":
        width_pt = 307.28987
    else:
        width_pt = width

    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5**0.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (nrows / ncols)
    return fig_width_in, fig_height_in

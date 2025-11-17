import logging
from typing import Any, Dict, Optional, Literal

import numpy as np
from scipy.interpolate import CubicSpline
import numpy.typing as npt


def multipole_damping_factor_from_sky_area_uncertainty(
    sky_area_uncertainty: float, degrees: bool = False
):
    if degrees:
        sky_area_uncertainty *= (np.pi / 180) ** 2

    return np.pi**0.75 / np.sqrt(sky_area_uncertainty)


def create_array(
    xmin: float,
    xmax: float,
    num_points: int,
    spacing: Literal["linear", "geometric"] = "linear",
):
    array_fn = np.geomspace if spacing == "geometric" else np.linspace
    return array_fn(xmin, xmax, num_points)


def get_key_recursive(
    dictionary: dict,
    *keys: str,
    sep: Optional[str] = None,
    silent: bool = False,
    fallback: Optional[Any] = None,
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
    default: Optional[Any] = None,
):
    silent = default is not None
    return get_key_recursive(config, key, sep=sep, silent=silent, fallback=default)


def get_required(config: Dict[str, Any], key: str):
    try:
        return config[key]
    except KeyError:
        raise KeyError(f"{key} is a required argument for setting the cosmology")


def get_either(config: Dict[str, Any], key_1: str, key_2: str):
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
    bc_type = kwargs.get("bc_type", "natural")
    extrapolate = kwargs.get("extrapolate", False)
    """Safely interpolate y values at new_x positions."""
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

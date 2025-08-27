import argparse
import logging
from typing import Any, Dict, Sequence, Optional

import tomli
import numpy as np
from scipy.interpolate import CubicSpline
import numpy.typing as npt


def safe_interpolate(
    x: npt.NDArray, y: npt.NDArray, new_x: npt.NDArray, fill_value: float = 0
) -> npt.NDArray:
    """Safely interpolate y values at new_x positions."""
    interpolator = CubicSpline(x, y, bc_type="natural", extrapolate=False)
    new_y = interpolator(new_x)
    new_y = np.nan_to_num(new_y, nan=fill_value)
    return new_y


def configure_logging(level: int = logging.INFO) -> None:
    fmt = "%(asctime)s [%(levelname)s] (%(name)s): %(message)s"
    logging.basicConfig(level=level, format=fmt)


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("config_file", type=str, help="Path to .toml config file")
    return parser


def load_config(config_file: str) -> Dict[str, Any]:
    with open(config_file, mode="rb") as file:
        return tomli.load(file)


def get_config(args: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    parser = get_parser()
    parsed_args = parser.parse_args(args=args)
    return load_config(parsed_args.config_file)

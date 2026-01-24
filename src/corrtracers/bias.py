from typing import Literal

import numpy as np
import numpy.typing as npt

BiasType = Literal["constant", "power_law"]


def _constant_bias(redshift: npt.NDArray, const: float) -> npt.NDArray:
    return const * np.ones_like(redshift)


def _power_law_bias(
    redshift: npt.NDArray, const: float, exponent: float
) -> npt.NDArray:
    return const * (1 + redshift) ** exponent


def get_bias(
    redshift: npt.NDArray,
    bias_type: BiasType,
    const: float,
    exponent: float = 0,
) -> npt.NDArray:
    if bias_type == "constant":
        return _constant_bias(redshift, const)
    elif bias_type == "power_law":
        return _power_law_bias(redshift, const, exponent=exponent)
    else:
        raise ValueError(
            f"Unexpected bias type {bias_type}. Implemented types: constant and power_law."
        )

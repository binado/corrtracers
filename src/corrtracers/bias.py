from typing import Literal

import numpy as np

BiasType = Literal["constant", "power_law"]


def _constant_bias(redshift: np.ndarray, const: float) -> np.ndarray:
    return const * np.ones_like(redshift)


def _power_law_bias(redshift: np.ndarray, const: float, exponent: float) -> np.ndarray:
    return const * (1 + redshift) ** exponent


def get_bias(
    redshift: np.ndarray,
    bias_type: BiasType,
    const: float,
    exponent: float = 0,
) -> np.ndarray:
    if bias_type == "constant":
        return _constant_bias(redshift, const)
    elif bias_type == "power_law":
        return _power_law_bias(redshift, const, exponent=exponent)
    else:
        raise ValueError(
            f"Unexpected bias type {bias_type}. Implemented types: constant and power_law."
        )

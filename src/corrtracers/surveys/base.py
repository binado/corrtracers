import math
from abc import ABC
from dataclasses import dataclass
from pathlib import Path
from typing import Final

DATA_DIR: Final[Path] = Path(__file__).resolve().parent.parent.parent.parent / "inputs"
STERADIANS_IN_DEGREES_SQUARED: Final[float] = (math.pi / 180) ** 2


@dataclass
class Survey(ABC):
    """
    Abstract base class for survey observations.

    Surveys provide the redshift distribution n(z) and observational
    characteristics (sky coverage, etc.) needed for tracer computations.
    """

    name: str
    sky_area: float

    def __post_init__(self):
        if self.sky_area <= 0:
            raise ValueError("Sky area must be positive.")
        elif self.sky_area > 4 * math.pi:
            raise ValueError("Sky area cannot exceed 4\\pi steradians.")

    @property
    def sky_area_degrees_squared(self):
        return self.sky_area / STERADIANS_IN_DEGREES_SQUARED

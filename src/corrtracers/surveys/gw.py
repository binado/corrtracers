from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt


if TYPE_CHECKING:
    from corrtracers.cosmology.base import BaseCosmology

from corrtracers.surveys.base import DATA_DIR
from corrtracers.surveys.number_counts import NumberCountsSurvey

FULL_SKY_AREA: Final[float] = 4 * np.pi  # steradians
GWTC_FILEPATH: Final[str] = "gwtc-distance-pdf.dat"


def load_gravitational_wave_data(
    input_dir: Path = DATA_DIR,
) -> tuple[npt.NDArray, npt.NDArray]:
    """Load gravitational wave n(z) data."""
    filepath = input_dir / GWTC_FILEPATH
    if not filepath.exists():
        raise FileNotFoundError(f"File {filepath} not found for GW data")

    data = np.loadtxt(filepath, delimiter=",", skiprows=1)
    return data[:, 0], data[:, 1]


class GWSurvey(NumberCountsSurvey):
    """
    Gravitational Wave survey for Binary Black Holes.
    """

    def __init__(
        self,
        name: str,
        z: npt.ArrayLike,
        nz: npt.ArrayLike,
        n_events: float,
    ):
        # BBH are all-sky, so sky_area = 4pi
        super().__init__(name=name, z=z, nz=nz, sky_area=FULL_SKY_AREA)
        self.n_events = n_events
        # Override total_number with n_events for shot noise calculation
        self._total_number = n_events

    @classmethod
    def from_gwtc_file(
        cls,
        cosmology: "BaseCosmology",
        n_events: float = 1e6,
        input_dir: Path = DATA_DIR,
        z_min: float = 0.0,
        z_max: float = 2.0,
        n_z: int = 200,
    ) -> "GWSurvey":
        dl_data, pdf_data = load_gravitational_wave_data(input_dir)

        # Create a redshift grid
        z_arr = np.linspace(z_min, z_max, n_z)

        # Convert dL to z
        dl_of_z = cosmology.luminosity_distance(z_arr)

        # Interpolate pdf(dL) to get pdf(dL(z))
        # pdf_data is dP/d(dL)
        # We want dn/dz = N_events * dP/dz = N_events * dP/d(dL) * d(dL)/dz

        # Interpolate dP/d(dL) at dL(z)
        dp_ddl_at_z = np.interp(dl_of_z, dl_data, pdf_data, left=0, right=0)

        # Compute Jacobian d(dL)/dz
        chi = cosmology.comoving_radial_distance(z_arr)
        H = cosmology.hubble_parameter(z_arr, units="inverse_Mpc")
        # dL = (1+z) * chi
        # d(dL)/dz = chi + (1+z) * dchi/dz = chi + (1+z)/H
        ddl_dz = chi + (1 + z_arr) / H

        # dn/dz (unnormalized shape)
        dndz = dp_ddl_at_z * ddl_dz

        # Scale by n_events
        dndz *= n_events

        return cls(name="GWTC", z=z_arr, nz=dndz, n_events=n_events)

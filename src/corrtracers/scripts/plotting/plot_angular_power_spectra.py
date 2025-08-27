"""
This script reproduces Fig.3 of https://arxiv.org/pdf/2301.08381
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import CubicSpline, make_smoothing_spline

from corrtracers.surveys import load_survey_data
from corrtracers.utils import get_config

labels = {
    "SDSS": r"$\mathrm{SDSS\,(Howlett\!+\!22):\,}N=34,\!059$",
    "DESI": r"$\mathrm{DESI:\,}N \approx 186,\!000$",
    "4HS": r"$\mathrm{4HS:\,}N \approx 450,\!000$",
    "LSST": r"$\mathrm{LSST+J<19:\,}N \approx 161,\!000$",
    "Reconstruction": r"$\mathrm{Reconstruction}:\,z \leq 0.15$",
}

colors = {"DESI": "red", "4HS": "blue", "LSST": "green"}


def main() -> None:
    config = get_config()
    input_dir = Path(config["input_dir"])
    fig, ax = plt.subplots()
    smoothing = config["plotting"]["dndz"]["smoothing"]
    z_min = config["plotting"]["dndz"]["z_min"]
    z_max = config["plotting"]["dndz"]["z_max"]
    npoints = config["plotting"]["dndz"]["npoints"]
    z_arr = np.linspace(z_min, z_max, npoints)
    for survey in config["surveys"]:
        _, survey_data = load_survey_data(survey, input_dir)
        z_survey = survey_data["z"].to_numpy()
        nz = survey_data["cz_hist"].to_numpy()
        label = labels[survey]
        color = colors[survey]
        if smoothing:
            interpolator = make_smoothing_spline(z_survey, nz)
        else:
            interpolator = CubicSpline(
                z_survey, nz, bc_type="natural", extrapolate=False
            )

        nz_arr = interpolator(z_arr)
        nz_arr = np.nan_to_num(nz_arr, nan=0.0)
        # norm = np.sum(nz_arr) * dz
        norm = np.trapezoid(nz_arr, x=z_arr)
        if norm > 0:
            nz_arr /= norm

        ax.plot(z_arr, nz_arr, label=label, c=color)
        # else:
        #     mask = (z_survey >= z_min) & (z_survey <= z_max)
        #     ax.plot(z_survey[mask], nz[mask], label=label, c=color)

    ax_kwargs = {
        "xlabel": r"$z$",
        "ylabel": r"$dn/dz\,\,\mathrm{(Normalised)}$",
    }
    ax.set(**ax_kwargs)
    legend_loc = config["plotting"]["dndz"]["legend"]
    if legend_loc is not None:
        ax.legend(loc=legend_loc)

    tight_layout = config["plotting"]["tight_layout"]
    if tight_layout:
        fig.tight_layout()

    output_dir = Path(config["output_dir"])
    filename = config["plotting"]["dndz"]["filename"]
    figure_format = config["plotting"]["figure_format"]
    dpi = config["plotting"]["dpi"]
    filepath = (output_dir / filename).with_suffix(figure_format)
    fig.savefig(filepath, dpi=dpi)


if __name__ == "__main__":
    main()

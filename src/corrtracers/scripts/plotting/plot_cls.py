"""
Plot kernels and angular power spectra (Cls) saved by compute_angular_power_spectra.py.

The script mirrors the structure of plot_dndz.py: reads a config TOML via
get_config(), uses plotting settings from config, and writes figures to the
configured output directory.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import h5py
import matplotlib.pyplot as plt
import numpy as np
import json

from corrtracers.utils import get_config, get_figure_size


# Default styles
LINESTYLES = {
    "kk": "-",
    "uu": "-",
    "gg": "--",
    "uk": ":",
    "gk": "-.",
    "ug": (0, (1, 1)),
}


def _get_colors(config: Dict[str, Any]) -> Dict[str, str]:
    colors = {
        "DESI": "red",
        "4HS": "blue",
        "LSST": "green",
        "CMB_lensing": "black",
    }
    user_colors = config.get("plotting", {}).get("colors") or {}
    colors.update(user_colors)
    # Ensure CMB lensing has a color
    colors.setdefault("CMB_lensing", "black")
    return colors


def _reconstruct_k_arr(attrs: h5py.AttributeManager) -> np.ndarray:
    # Fallback for older files without an explicit 'k' dataset
    k_min = float(attrs.get("k_min", 1e-4))
    k_max = float(attrs.get("k_max", 1.0))
    npoints = int(attrs.get("npoints", 256))
    spacing = attrs.get("k_spacing") or "geometric"
    if isinstance(spacing, bytes):
        spacing = spacing.decode()
    return (
        np.geomspace(k_min, k_max, npoints)
        if spacing == "geometric"
        else np.linspace(k_min, k_max, npoints)
    )


def _read_hdf5(filepath: Path):
    with h5py.File(filepath, "r") as f:
        ells = f["ells"][()]
        cls = {}
        if "cls" in f:
            for survey in f["cls"].keys():
                cls[survey] = {
                    name: f["cls"][survey][name][...]
                    for name in f["cls"][survey].keys()
                }

        kernels = {}
        if "kernels" in f:
            for survey in f["kernels"].keys():
                kernels[survey] = {
                    name: f["kernels"][survey][name][...]
                    for name in f["kernels"][survey].keys()
                }

        # Prefer explicit 'k' dataset, fallback to reconstruction from attributes
        if "k" in f:
            k_arr = f["k"][()]
        else:
            k_arr = _reconstruct_k_arr(f.attrs)

        # Optional embedded config
        cfg: Optional[Dict[str, Any]] = None
        if "meta" in f and "config_json" in f["meta"]:
            raw = f["meta"]["config_json"][()]
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            cfg = json.loads(raw)
    return ells, cls, kernels, k_arr, cfg


def plot_cls(
    output_file: Path,
    ells: np.ndarray,
    cls: Dict[str, Dict[str, np.ndarray]],
    colors: Optional[Dict[str, str]] = None,
    colwidth: Optional[float] = None,
    xscale: str = "linear",
    yscale: str = "log",
    legend_loc: str = "best",
    tight_layout: bool = True,
    dpi: int = 300,
) -> None:
    if colors is None:
        colors = {}
    figsize_kwargs = {}
    if colwidth is not None:
        figsize_kwargs["colwidth"] = colwidth
    figsize = get_figure_size(1, 1, **figsize_kwargs)
    parent, stem, suffix = output_file.parent, output_file.stem, output_file.suffix

    # Plot CMB lensing auto if present
    fig, ax = plt.subplots(figsize=figsize)
    cmb = cls.get("CMB_lensing")
    if cmb and "kk" in cmb:
        ax.plot(
            ells,
            cmb["kk"],
            c=colors.get("CMB_lensing", "black"),
        )
    ax.set(
        xscale=xscale,
        yscale=yscale,
        xlabel=r"$\ell$",
        ylabel=r"$C_\ell^{\kappa \kappa}$",
    )
    if tight_layout:
        fig.tight_layout()
    fig.savefig((parent / f"{stem}_kk").with_suffix(suffix), dpi=300)

    # Plot survey-specific spectra
    surveys = [s for s in cls.keys() if s != "CMB_lensing"]
    for key in ("uu", "gg", "uk", "gk", "ug"):
        fig, ax = plt.subplots(figsize=figsize)
        for survey in surveys:
            survey_cls = cls.get(survey)
            if not survey_cls or key not in survey_cls:
                continue

            plot_kwargs = {"label": survey}
            if survey in colors:
                plot_kwargs["c"] = colors[survey]
            ax.plot(ells, survey_cls[key], **plot_kwargs)

        ax.set(
            xlabel=r"$\ell$",
            ylabel=rf"$C_\ell^{{{key}}}$",
            xscale=xscale,
            yscale=yscale,
        )
        ax.legend(loc=legend_loc)
        if tight_layout:
            fig.tight_layout()
        fig.savefig((parent / f"{stem}_{key}").with_suffix(suffix), dpi=dpi)


def plot_kernels(
    ells: np.ndarray,
    kernels: Dict[str, Dict[str, np.ndarray]],
    k_arr: np.ndarray,
    surveys: list[str],
    colors: Dict[str, str],
    ell_target: int,
    xlog: bool,
    ylog: bool,
    legend_loc: Optional[str],
    output_file: Path,
    tight_layout: bool = True,
    dpi: int = 300,
):
    if not kernels:
        return

    # Choose ell index
    idx = int(np.argmin(np.abs(ells - ell_target))) if len(ells) > 0 else 0

    fig, ax = plt.subplots()

    # Plot CMB lensing kernel if present
    cmb_kernels = kernels.get("CMB_lensing")
    if cmb_kernels and "k" in cmb_kernels:
        ax.plot(
            k_arr,
            cmb_kernels["k"][idx, :],
            label=rf"CMB κ kernel (ℓ={ells[idx]})",
            c=colors.get("CMB_lensing", "black"),
            linestyle="-",
        )

    # Plot survey kernels
    for survey in surveys:
        survey_kernels = kernels.get(survey)
        if not survey_kernels:
            continue
        color = colors.get(survey, None)
        if "u" in survey_kernels:
            ax.plot(
                k_arr,
                survey_kernels["u"][idx, :],
                label=f"{survey} u (ℓ={ells[idx]})",
                c=color,
                linestyle="-",
            )
        if "g" in survey_kernels:
            ax.plot(
                k_arr,
                survey_kernels["g"][idx, :],
                label=f"{survey} g (ℓ={ells[idx]})",
                c=color,
                linestyle="--",
            )

    ax.set(xlabel=r"$k\,[h\,\mathrm{Mpc}^{-1}]$", ylabel="Kernel amplitude")
    if xlog:
        ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")

    if legend_loc is not None:
        ax.legend(loc=legend_loc)
    else:
        ax.legend()

    if tight_layout:
        fig.tight_layout()

    # Save figure
    fig.savefig(output_file, dpi=dpi)


def main() -> None:
    # Use CLI config to locate the HDF5 file
    config_cli = get_config()
    output_dir = Path(config_cli.get("output_dir", "."))
    aps_output_file = config_cli.get("angular_power_spectra", {}).get(
        "output_file", "cls.hdf5"
    )
    hdf5_path = output_dir / aps_output_file
    if hdf5_path.suffix != ".hdf5":
        hdf5_path = hdf5_path.with_suffix(".hdf5")

    ells, cls, kernels, k_arr, cfg_h5 = _read_hdf5(hdf5_path)

    # Always take plotting configuration from CLI
    config = config_cli

    # Build explicit args for plot_cls and plot_kernels
    plotting_cfg = config.get("plotting", {})
    colors = _get_colors(config)
    colwidth = plotting_cfg.get("colwidth")
    figure_format = plotting_cfg.get("figure_format", ".pdf")
    dpi = plotting_cfg.get("dpi", 300)
    tight_layout = plotting_cfg.get("tight_layout", True)

    # Plot Cls
    cls_filename = plotting_cfg.get("angular_power_spectra", {}).get(
        "filename", "cls.pdf"
    )
    legend_loc_cls = plotting_cfg.get("angular_power_spectra", {}).get("legend", "best")
    cls_output = (Path(config.get("output_dir", ".")) / cls_filename).with_suffix(
        figure_format
    )
    plot_cls(
        output_file=cls_output,
        ells=ells,
        cls=cls,
        colors=colors,
        colwidth=colwidth,
        xscale="linear",
        yscale="log",
        legend_loc=legend_loc_cls,
        tight_layout=tight_layout,
        dpi=dpi,
    )

    # Optionally plot kernels
    if plotting_cfg.get("angular_power_spectra", {}).get("plot_kernels"):
        kernels_cfg = plotting_cfg.get("kernels", {})
        ell_target = kernels_cfg.get(
            "ell", int(ells[len(ells) // 2]) if len(ells) > 0 else 10
        )
        xlog = kernels_cfg.get("xlog", True)
        ylog = kernels_cfg.get("ylog", True)
        legend_loc = kernels_cfg.get("legend")
        kernels_filename = kernels_cfg.get("filename", "kernels.pdf")
        kernels_output = (
            Path(config.get("output_dir", ".")) / kernels_filename
        ).with_suffix(figure_format)
        surveys = config.get("surveys", [])
        plot_kernels(
            ells=ells,
            kernels=kernels,
            k_arr=k_arr,
            surveys=surveys,
            colors=colors,
            ell_target=ell_target,
            xlog=xlog,
            ylog=ylog,
            legend_loc=legend_loc,
            output_file=kernels_output,
            tight_layout=tight_layout,
            dpi=dpi,
        )


if __name__ == "__main__":
    main()

"""Configuration management using pydantic-settings.

Provides structured, validated configuration loaded from TOML files
with CLI support for specifying the config file path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Literal, Sequence

import tomli
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# --- Nested configuration models ---


class CAMBSettings(BaseModel):
    """CAMB backend-specific settings."""

    matter_power_spectrum: Literal["linear", "nonlinear"] = "linear"
    neutrino_hierarchy: str = "degenerate"
    accuracy_boost: int = 4


class CLASSSettings(BaseModel):
    """CLASS backend-specific settings."""

    matter_power_spectrum: Literal["linear", "nonlinear"] = "linear"
    accuracy_boost: float = 1.5


class CosmologySettings(BaseModel):
    """Cosmological parameters."""

    h: float
    n_s: float
    A_s: float
    Omega_c_h2: float | None = None
    Omega_b_h2: float | None = None
    Omega_c: float | None = None
    Omega_b: float | None = None
    Omega_k: float = 0.0
    m_nu: float = 0.0
    Neff: float = 3.046
    f_NL: float = 0.0
    universality_relation_p: float = 1.0

    camb: CAMBSettings = CAMBSettings()
    # Alias needed since "class" is a Python keyword
    class_settings: CLASSSettings = Field(default_factory=CLASSSettings, alias="class")

    model_config = {"populate_by_name": True}


class KernelsSettings(BaseModel):
    """Kernel computation settings."""

    output_file: str = "kernels.hdf5"
    ells: list[int] = [4, 45, 180]
    kmin: float = 1e-3
    kmax: float = 10.0
    k_spacing: str = "geometric"
    npoints: int = 1024
    plot: bool = True
    store_radial_kernels: bool = True
    store_transfer_functions: bool = False


class AngularPowerSpectraSettings(BaseModel):
    """Angular power spectra computation settings."""

    save_cls: bool = True
    save_kernels: bool = False
    lmin: int = 2
    lmax: int = 1000
    delta_l: int = 1
    zmin: float = 1e-3
    zmax_surveys: float = 1.0
    zmax_bbh: float = 3.0
    z_spacing: str = "linear"
    npoints: int = 1024
    nsparse: int = 256
    accuracy_boost: int = 4
    nthreads: int = 8
    methods: list[str] = ["fftlog", "limber"]
    kmin: float = 1e-4
    kmax: float = 100.0
    npoints_k: int = 1024
    npoints_chi: int = 1024
    save_window_functions: bool = False
    apply_bbh_damping: bool = True


class BiasSettings(BaseModel):
    """Bias model parameters."""

    type: str = "constant"
    const: float = 1.0
    exponent: float = 1.0
    f_NL: float = 0.0
    p: float = 1.0


class CMBLensingTracerSettings(BaseModel):
    """CMB lensing tracer settings."""

    zmin: float = 1e-1
    z_source: float = 1100.0
    include: bool = True
    survey: str = "PLANCK"


class PeculiarVelocityTracerSettings(BaseModel):
    """Peculiar velocity tracer settings."""

    include: bool = True
    zmin: float = 1e-3
    zmax: float = 0.5
    z_spacing: str = "linear"
    alpha: float = 0.2


class GalaxyClusteringTracerSettings(BaseModel):
    """Galaxy clustering tracer settings."""

    include: bool = True
    zmin: float = 1e-3
    zmax: float = 0.5
    z_spacing: str = "linear"
    has_rsd: bool = False
    bias: BiasSettings = BiasSettings(const=5.0)


class BBHTracerSettings(BaseModel):
    """Binary black hole clustering tracer settings."""

    include: bool = True
    zmin: float = 1e-2
    zmax: float = 1.5
    npoints: int = 512
    z_spacing: str = "linear"
    confidence_area_min: float = 50.0
    sky_area_uncertainty: float = 200.0
    n_events: int = 50
    bias: BiasSettings = BiasSettings()


class TracersSettings(BaseModel):
    """All tracer configurations."""

    cmb_lensing: CMBLensingTracerSettings = CMBLensingTracerSettings()
    peculiar_velocity: PeculiarVelocityTracerSettings = PeculiarVelocityTracerSettings()
    galaxy_clustering: GalaxyClusteringTracerSettings = GalaxyClusteringTracerSettings()
    binary_black_holes: BBHTracerSettings = BBHTracerSettings()


class FisherSettings(BaseModel):
    """Fisher matrix computation settings."""

    cosmology_params: list[str] = ["h", "Omega_c"]
    include_f_NL: bool = False
    include_bias: bool = False
    delta: float = 1e-3
    relative: bool = True
    tracers: list[str] = ["u", "g", "k"]


class PlotColorsSettings(BaseModel):
    """Per-survey plot colors."""

    model_config = {"extra": "allow"}

    DESI: str = "red"
    LSST: str = "green"


class DndzPlotSettings(BaseModel):
    """Redshift distribution plot settings."""

    filename: str = "dndz.pdf"
    smoothing: bool = False
    zmin: float = 0.0
    zmax: float = 0.5
    npoints: int = 300
    legend: str = "upper right"


class AngularPowerSpectraPlotSettings(BaseModel):
    """Angular power spectra plot settings."""

    filename: str = "cls.pdf"
    plot_noise: bool = False
    plot_kernels: bool = True
    filename_kernels: str = "kernels.pdf"


class PlottingSettings(BaseModel):
    """Plotting configuration."""

    figure_format: str = ".pdf"
    dpi: int = 300
    tight_layout: bool = True
    colwidth: float = 433.62
    colors: PlotColorsSettings = PlotColorsSettings()
    dndz: DndzPlotSettings = DndzPlotSettings()
    angular_power_spectra: AngularPowerSpectraPlotSettings = (
        AngularPowerSpectraPlotSettings()
    )


class IntegrationSettings(BaseModel):
    """Integration settings (used by f_nl_analysis)."""

    zmin: float = 0.001
    zmax: float = 6.0
    zmax_bbh: float = 6.0
    kmin: float = 1e-4
    kmax: float = 10.0
    lmin: int = 2
    lmax: int = 2000
    npoints: int = 512


# --- Top-level settings ---


class AppSettings(BaseSettings):
    """Top-level application settings loaded from a TOML config file."""

    model_config = SettingsConfigDict(
        extra="allow",
    )

    input_dir: str = "inputs"
    output_dir: str = "outputs"
    surveys: list[str] = ["DESI", "4HS", "LSST"]

    cosmology: CosmologySettings = CosmologySettings(h=0.7, n_s=0.96, A_s=2.145e-9)
    kernels: KernelsSettings = KernelsSettings()
    angular_power_spectra: AngularPowerSpectraSettings = AngularPowerSpectraSettings()
    tracers: TracersSettings = TracersSettings()
    fisher: FisherSettings = FisherSettings()
    plotting: PlottingSettings = PlottingSettings()
    integration: IntegrationSettings = IntegrationSettings()

    @classmethod
    def from_toml(cls, path: str | Path) -> AppSettings:
        """Load settings from a TOML file."""
        with open(path, "rb") as f:
            data = tomli.load(f)
        return cls.model_validate(data)

    @classmethod
    def from_cli(cls, args: Sequence[str] | None = None, **kwargs) -> AppSettings:
        """Load settings from a TOML file specified via CLI argument."""
        parser = argparse.ArgumentParser(
            formatter_class=argparse.RawDescriptionHelpFormatter,
            **kwargs,
        )
        parser.add_argument("config_file", type=Path, help="Path to .toml config file")
        parsed = parser.parse_args(args=args)
        return cls.from_toml(parsed.config_file)

    def dump_json_file(self, path: str | Path) -> None:
        """Write settings as JSON to a file."""
        Path(path).write_text(self.model_dump_json(indent=2))

    def dump_toml_dict(self) -> dict[str, Any]:
        """Return settings as a plain dict suitable for TOML serialization."""
        return self.model_dump(mode="python", by_alias=True)

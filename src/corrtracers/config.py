"""Configuration management using pydantic-settings.

Provides structured, validated configuration loaded from TOML files
with CLI support for specifying the config file path.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Annotated, Any, Literal, Sequence

import tomli
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Type aliases for common spacing/method choices
SpacingType = Literal["linear", "geometric"]
PowerSpectrumType = Literal["linear", "nonlinear"]
BiasType = Literal["constant", "power_law"]
IntegrationMethod = Literal["fftlog", "limber"]
LimberZMaxStrategy = Literal["min", "max"]


# --- Nested configuration models ---


class CAMBSettings(BaseModel):
    """CAMB backend-specific settings."""

    model_config = {"extra": "forbid"}

    matter_power_spectrum: PowerSpectrumType = "linear"
    neutrino_hierarchy: str = "degenerate"
    accuracy_boost: Annotated[int, Field(gt=0)] = 4


class CLASSSettings(BaseModel):
    """CLASS backend-specific settings."""

    model_config = {"extra": "forbid"}

    matter_power_spectrum: PowerSpectrumType = "linear"
    accuracy_boost: Annotated[float, Field(gt=0)] = 1.5


class CosmologySettings(BaseModel):
    """Cosmological parameters."""

    model_config = {"extra": "forbid", "populate_by_name": True}

    h: Annotated[float, Field(gt=0)]
    n_s: Annotated[float, Field(gt=0)]
    A_s: Annotated[float, Field(gt=0)]
    Omega_c_h2: float | None = None
    Omega_b_h2: float | None = None
    Omega_c: float | None = None
    Omega_b: float | None = None
    Omega_k: float = 0.0
    m_nu: Annotated[float, Field(ge=0)] = 0.0
    Neff: Annotated[float, Field(gt=0, alias="N_eff")] = 3.046
    f_NL: float = 0.0
    universality_relation_p: float = 1.0

    camb: CAMBSettings = Field(default_factory=CAMBSettings)
    # Alias needed since "class" is a Python keyword
    class_settings: CLASSSettings = Field(default_factory=CLASSSettings, alias="class")

    @model_validator(mode="after")
    def check_density_params(self) -> "CosmologySettings":
        """Validate that at least one of each density parameter pair is provided."""
        if self.Omega_b is None and self.Omega_b_h2 is None:
            raise ValueError("Must provide either Omega_b or Omega_b_h2")
        if self.Omega_c is None and self.Omega_c_h2 is None:
            raise ValueError("Must provide either Omega_c or Omega_c_h2")
        return self


class KernelsSettings(BaseModel):
    """Kernel computation settings."""

    model_config = {"extra": "forbid"}

    output_file: str = "kernels.hdf5"
    ells: list[int] = Field(default_factory=lambda: [4, 45, 180])
    kmin: Annotated[float, Field(gt=0)] = 1e-3
    kmax: Annotated[float, Field(gt=0)] = 10.0
    k_spacing: SpacingType = "geometric"
    npoints: Annotated[int, Field(gt=0)] = 1024
    plot: bool = True
    store_radial_kernels: bool = True
    store_transfer_functions: bool = False


class AngularPowerSpectraSettings(BaseModel):
    """Angular power spectra computation settings."""

    model_config = {"extra": "forbid"}

    save_cls: bool = True
    save_kernels: bool = False
    lmin: Annotated[int, Field(ge=0)] = 2
    lmax: Annotated[int, Field(gt=0)] = 1000
    delta_l: Annotated[int, Field(gt=0)] = 1
    zmin: Annotated[float, Field(gt=0)] = 1e-3
    zmax_surveys: Annotated[float, Field(gt=0)] = 1.0
    zmax_bbh: Annotated[float, Field(gt=0)] = 3.0
    z_spacing: SpacingType = "linear"
    npoints: Annotated[int, Field(gt=0)] = 1024
    nsparse: Annotated[int, Field(gt=0)] = 256
    accuracy_boost: Annotated[int, Field(gt=0)] = 4
    nthreads: Annotated[int, Field(ge=1)] = 8
    methods: list[IntegrationMethod] = Field(
        default_factory=lambda: ["fftlog", "limber"]
    )
    kmin: Annotated[float, Field(gt=0)] = 1e-4
    kmax: Annotated[float, Field(gt=0)] = 100.0
    npoints_k: Annotated[int, Field(gt=0)] = 1024
    npoints_chi: Annotated[int, Field(gt=0)] = 1024
    save_window_functions: bool = False
    apply_bbh_damping: bool = True

    @field_validator("methods", mode="before")
    @classmethod
    def coerce_methods_to_list(cls, v: str | list[str]) -> list[str]:
        """Accept both a single string and a list of strings."""
        if isinstance(v, str):
            return [v]
        return v


class BiasSettings(BaseModel):
    """Bias model parameters."""

    model_config = {"extra": "forbid"}

    type: BiasType = "constant"
    const: float = 1.0
    exponent: float = 1.0
    f_NL: float = 0.0
    p: float = 1.0


class CMBLensingTracerSettings(BaseModel):
    """CMB lensing tracer settings."""

    model_config = {"extra": "forbid"}

    zmin: Annotated[float, Field(gt=0)] = 1e-1
    z_source: Annotated[float, Field(gt=0)] = 1100.0
    include: bool = True
    survey: str = "PLANCK"


class PeculiarVelocityTracerSettings(BaseModel):
    """Peculiar velocity tracer settings."""

    model_config = {"extra": "forbid"}

    include: bool = True
    zmin: Annotated[float, Field(gt=0)] = 1e-3
    zmax: Annotated[float, Field(gt=0)] = 0.5
    z_spacing: SpacingType = "linear"
    alpha: float = 0.2


class GalaxyClusteringTracerSettings(BaseModel):
    """Galaxy clustering tracer settings."""

    model_config = {"extra": "forbid"}

    include: bool = True
    zmin: Annotated[float, Field(gt=0)] = 1e-3
    zmax: Annotated[float, Field(gt=0)] = 0.5
    z_spacing: SpacingType = "linear"
    has_rsd: bool = False
    bias: BiasSettings = Field(default_factory=lambda: BiasSettings(const=5.0))


class BBHTracerSettings(BaseModel):
    """Binary black hole clustering tracer settings."""

    model_config = {"extra": "forbid"}

    include: bool = True
    zmin: Annotated[float, Field(gt=0)] = 1e-2
    zmax: Annotated[float, Field(gt=0)] = 1.5
    npoints: Annotated[int, Field(gt=0)] = 512
    z_spacing: SpacingType = "linear"
    confidence_area_min: Annotated[float, Field(gt=0)] = 50.0
    sky_area_uncertainty: Annotated[float, Field(gt=0)] = 200.0
    n_events: Annotated[int, Field(gt=0)] = 50
    bias: BiasSettings = Field(default_factory=BiasSettings)


class TracersSettings(BaseModel):
    """All tracer configurations."""

    model_config = {"extra": "forbid"}

    cmb_lensing: CMBLensingTracerSettings = Field(
        default_factory=CMBLensingTracerSettings
    )
    peculiar_velocity: PeculiarVelocityTracerSettings = Field(
        default_factory=PeculiarVelocityTracerSettings
    )
    galaxy_clustering: GalaxyClusteringTracerSettings = Field(
        default_factory=GalaxyClusteringTracerSettings
    )
    binary_black_holes: BBHTracerSettings = Field(default_factory=BBHTracerSettings)


class FisherSettings(BaseModel):
    """Fisher matrix computation settings."""

    model_config = {"extra": "forbid"}

    cosmology_params: list[str] = Field(default_factory=lambda: ["h", "Omega_c"])
    include_f_NL: bool = False
    include_bias: bool = False
    delta: Annotated[float, Field(gt=0)] = 1e-3
    relative: bool = True
    tracers: list[str] = Field(default_factory=lambda: ["u", "g", "k"])
    integration_method: IntegrationMethod = "fftlog"
    zmax_bound_strategy: LimberZMaxStrategy = "min"


class PlotColorsSettings(BaseModel):
    """Per-survey plot colors."""

    model_config = {"extra": "allow"}

    DESI: str = "red"
    LSST: str = "green"


class DndzPlotSettings(BaseModel):
    """Redshift distribution plot settings."""

    model_config = {"extra": "forbid"}

    filename: str = "dndz.pdf"
    smoothing: bool = False
    zmin: Annotated[float, Field(ge=0)] = 0.0
    zmax: Annotated[float, Field(gt=0)] = 0.5
    npoints: Annotated[int, Field(gt=0)] = 300
    legend: str = "upper right"


class AngularPowerSpectraPlotSettings(BaseModel):
    """Angular power spectra plot settings."""

    model_config = {"extra": "forbid"}

    filename: str = "cls.pdf"
    plot_noise: bool = False
    plot_kernels: bool = True
    filename_kernels: str = "kernels.pdf"


class PlottingSettings(BaseModel):
    """Plotting configuration."""

    model_config = {"extra": "forbid"}

    figure_format: str = ".pdf"
    dpi: Annotated[int, Field(gt=0)] = 300
    tight_layout: bool = True
    colwidth: Annotated[float, Field(gt=0)] = 433.62
    colors: PlotColorsSettings = Field(default_factory=PlotColorsSettings)
    dndz: DndzPlotSettings = Field(default_factory=DndzPlotSettings)
    angular_power_spectra: AngularPowerSpectraPlotSettings = Field(
        default_factory=AngularPowerSpectraPlotSettings
    )


class IntegrationSettings(BaseModel):
    """Integration settings (used by f_nl_analysis)."""

    model_config = {"extra": "forbid"}

    zmin: Annotated[float, Field(gt=0)] = 0.001
    zmax: Annotated[float, Field(gt=0)] = 6.0
    zmax_bbh: Annotated[float, Field(gt=0)] = 6.0
    kmin: Annotated[float, Field(gt=0)] = 1e-4
    kmax: Annotated[float, Field(gt=0)] = 10.0
    lmin: Annotated[int, Field(ge=0)] = 2
    lmax: Annotated[int, Field(gt=0)] = 2000
    npoints: Annotated[int, Field(gt=0)] = 512


# --- Top-level settings ---


class AppSettings(BaseSettings):
    """Top-level application settings loaded from a TOML config file."""

    model_config = SettingsConfigDict(
        extra="allow",
    )

    input_dir: Path = Path("inputs")
    output_dir: Path = Path("outputs")
    surveys: list[str] = Field(default_factory=lambda: ["DESI", "4HS", "LSST"])

    cosmology: CosmologySettings = Field(
        default_factory=lambda: CosmologySettings(
            h=0.6766, n_s=0.9665, A_s=2.105e-9, Omega_b_h2=0.02242, Omega_c_h2=0.11933
        )
    )
    kernels: KernelsSettings = Field(default_factory=KernelsSettings)
    angular_power_spectra: AngularPowerSpectraSettings = Field(
        default_factory=AngularPowerSpectraSettings
    )
    tracers: TracersSettings = Field(default_factory=TracersSettings)
    fisher: FisherSettings = Field(default_factory=FisherSettings)
    plotting: PlottingSettings = Field(default_factory=PlottingSettings)
    integration: IntegrationSettings = Field(default_factory=IntegrationSettings)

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
        Path(path).write_text(self.model_dump_json(indent=2, by_alias=True))

    def dump_toml_dict(self) -> dict[str, Any]:
        """Return settings as a plain dict suitable for TOML serialization."""
        return self.model_dump(mode="python", by_alias=True)

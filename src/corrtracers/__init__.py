"""corrtracers: differentiable angular cross-spectra of cosmological tracers."""

from corrtracers import bias, noise
from corrtracers.fisher import (
    GaussianCovariance,
    Jacobian,
    fisher,
    fisher_from_jacobian,
    fisher_from_spectra,
    jacobian,
    to_fimx,
)
from corrtracers.integrate import FFTLog, Hybrid, Limber
from corrtracers.likelihood import gaussian_loglike, knox_covariance
from corrtracers.model import Cl, Model
from corrtracers.params import check_label, matching, path_names, select
from corrtracers.tabulated import Tabulated
from corrtracers.tracers import (
    CMBLensing,
    DistanceCounts,
    NumberCounts,
    PeculiarVelocity,
    Tracer,
    WeakLensing,
)
from corrtracers.tracers.factories import (
    cmb_lensing,
    galaxy_clustering,
    gw_cbc_clustering,
    peculiar_velocity,
    weak_lensing,
)

__all__ = [
    "CMBLensing",
    "Cl",
    "DistanceCounts",
    "FFTLog",
    "GaussianCovariance",
    "Hybrid",
    "Jacobian",
    "Limber",
    "Model",
    "NumberCounts",
    "PeculiarVelocity",
    "Tabulated",
    "Tracer",
    "WeakLensing",
    "bias",
    "check_label",
    "cmb_lensing",
    "fisher",
    "fisher_from_jacobian",
    "fisher_from_spectra",
    "galaxy_clustering",
    "gaussian_loglike",
    "gw_cbc_clustering",
    "jacobian",
    "knox_covariance",
    "noise",
    "path_names",
    "peculiar_velocity",
    "matching",
    "select",
    "to_fimx",
    "weak_lensing",
]

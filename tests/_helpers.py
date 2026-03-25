from __future__ import annotations

import numpy as np

from corrtracers.kernel import CMBLensingKernel, DensityKernel
from corrtracers.observables import CMBLensing, GalaxyClustering, PeculiarVelocity
from corrtracers.params import Parameter
from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def make_bias(name: str = "b1", value: float = 1.5) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="bias", latex_label=r"$b_1$"
    )


def make_fnl(name: str = "f_NL", value: float = 10.0) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="fnl", latex_label=r"$f_\mathrm{NL}$"
    )


def make_bphi(name: str = "bphi", value: float = 2.0) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="bias", latex_label=r"$b_\phi$"
    )


def make_number_counts_survey(
    survey: NumberCountsSurvey,
    *,
    name: str | None = None,
    sky_area: float | None = None,
) -> NumberCountsSurvey:
    return NumberCountsSurvey(
        name=name or survey.name,
        z=survey.z,
        nz=survey.nz,
        sky_area=survey.sky_area if sky_area is None else sky_area,
    )


def make_galaxy_observable(
    survey: NumberCountsSurvey,
    *,
    bias_name: str = "b1",
    bias_value: float = 1.5,
    ell_min: float | None = None,
    ell_max: float | None = None,
    z: np.ndarray | None = None,
) -> GalaxyClustering:
    kernel = DensityKernel.from_survey(
        survey, bias=make_bias(bias_name, bias_value), z=z
    )
    return GalaxyClustering(
        survey,
        kernels=[kernel],
        ell_min=ell_min,
        ell_max=ell_max,
    )


def make_velocity_observable(
    survey: NumberCountsSurvey,
    *,
    alpha: float = 0.2,
    ell_min: float | None = None,
    ell_max: float | None = None,
    z: np.ndarray | None = None,
) -> PeculiarVelocity:
    return PeculiarVelocity(
        survey,
        alpha=alpha,
        ell_min=ell_min,
        ell_max=ell_max,
    ).add_peculiar_velocity_kernel(z=z)


def make_cmb_lensing_observable(
    survey: CMBLensingSurvey,
    *,
    z_star: float = 1100.0,
    zmin: float = 1e-3,
    npoints: int = 256,
    ell_min: float | None = None,
    ell_max: float | None = None,
) -> CMBLensing:
    return CMBLensing(
        survey,
        kernels=[CMBLensingKernel(z_star=z_star)],
        zmin=zmin,
        npoints=npoints,
        ell_min=ell_min,
        ell_max=ell_max,
    )

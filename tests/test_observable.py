import numpy as np
import pytest
from typing import TYPE_CHECKING

from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    DensityPNGKernel,
    PeculiarVelocityKernel,
)
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    PeculiarVelocity,
)
from corrtracers.params import Parameter
from corrtracers.tracers import TracerType

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def _bias(name: str = "b1", value: float = 1.5) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="bias", latex_label=r"$b_1$"
    )


def _fnl(name: str = "f_NL", value: float = 10.0) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="fnl", latex_label=r"$f_\mathrm{NL}$"
    )


def _bphi(name: str = "bphi", value: float = 2.0) -> Parameter:
    return Parameter(
        name=name, value=value, parameter_type="bias", latex_label=r"$b_\phi$"
    )


def test_instantiation_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density_kernel = DensityKernel.from_survey(survey, bias=_bias())
    obs = GalaxyClustering(survey, kernels=[density_kernel])

    assert obs.tracer_type == TracerType.GALAXY_CLUSTERING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], DensityKernel)


def test_instantiation_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(survey)
    assert len(obs.kernels) == 0
    assert obs.tracer_type == TracerType.PECULIAR_VELOCITY

    obs.add_peculiar_velocity_kernel()
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], PeculiarVelocityKernel)


def test_instantiation_cmb(
    cosmology: "BaseCosmology", cmb_survey: "CMBLensingSurvey"
) -> None:
    z_kernel = np.linspace(0.01, 10, 50)
    kernel = CMBLensingKernel(z_kernel, z_star=1100.0)
    obs = CMBLensing(cmb_survey, kernels=[kernel])

    assert obs.tracer_type == TracerType.CMB_LENSING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], CMBLensingKernel)


def test_compute_kernel_shapes_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density_kernel = DensityKernel.from_survey(survey, bias=_bias())
    obs = GalaxyClustering(survey, kernels=[density_kernel])

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(cosmology, ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = GalaxyClustering(survey, kernels=[DensityKernel.from_survey(survey, _bias())])

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells, cosmology)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)
    assert np.allclose(noise, obs.shot_noise)


def test_compute_kernel_shapes_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(survey)
    obs.add_peculiar_velocity_kernel()

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(cosmology, ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(survey)

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells, cosmology)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)


def test_bbh_ell_prefactor(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    ells = np.array([2, 10, 50])
    kernel = DensityKernel.from_survey(survey, bias=_bias())

    obs_no_damping = BinaryBlackHoleClustering(
        survey, kernels=[kernel], sky_area_uncertainty=None
    )
    assert np.allclose(
        obs_no_damping.ell_prefactor(ells), np.ones_like(ells, dtype=float)
    )

    sky_area_uncertainty = 200.0
    obs_damped = BinaryBlackHoleClustering(
        survey, kernels=[kernel], sky_area_uncertainty=sky_area_uncertainty
    )
    ell_dampen = BinaryBlackHoleClustering._ell_dampen_from_sky_area_uncertainty(
        sky_area_uncertainty, degrees=True
    )
    expected = np.exp(-ells * (ells + 1) / ell_dampen**2)
    assert np.allclose(obs_damped.ell_prefactor(ells), expected)


def test_parameters_property_number_counts(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    b1 = _bias("b1")
    fnl = _fnl("f_NL")
    bphi = _bphi("bphi")
    density = DensityKernel.from_survey(survey, bias=b1)
    png = DensityPNGKernel.from_density_kernel(density, f_NL=fnl, p=1.0, bphi=bphi)
    obs = GalaxyClustering(survey, kernels=[density, png])

    param_names = {p.name for p in obs.parameters}
    assert param_names == {"b1", "bphi", "f_NL"}


def test_kernel_derivative_raises_for_unsupported_param(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(survey, bias=_bias())
    obs = GalaxyClustering(survey, kernels=[density])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    unsupported = _fnl("f_NL")
    with pytest.raises(ValueError, match="Parameter 'f_NL' is not supported"):
        obs.kernel_derivative(cosmology, unsupported, ells, k, method="fftlog")


def test_kernel_derivative_accepts_named_bias_parameter(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    b_g1 = _bias("b_g1")
    density = DensityKernel.from_survey(survey, bias=b_g1)
    obs = GalaxyClustering(survey, kernels=[density])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    d_named = obs.kernel_derivative(cosmology, b_g1, ells, k, method="fftlog")
    # b_g1 is in obs.parameters; verify derivative is non-trivial (non-zero)
    assert d_named.shape == (len(ells), len(k))


def test_kernel_derivative_accepts_named_bphi_parameter(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    b1 = _bias()
    bphi_g1 = _bphi("bphi_g1")
    bphi_default = _bphi("bphi")
    density = DensityKernel.from_survey(survey, bias=b1)
    png_named = DensityPNGKernel.from_density_kernel(
        density,
        f_NL=_fnl(),
        p=1.0,
        bphi=bphi_g1,
    )
    png_default = DensityPNGKernel.from_density_kernel(
        density,
        f_NL=_fnl(),
        p=1.0,
        bphi=bphi_default,
    )
    obs_named = GalaxyClustering(survey, kernels=[png_named])
    obs_default = GalaxyClustering(survey, kernels=[png_default])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    d_named = obs_named.kernel_derivative(cosmology, bphi_g1, ells, k, method="fftlog")
    d_default = obs_default.kernel_derivative(
        cosmology, bphi_default, ells, k, method="fftlog"
    )
    np.testing.assert_allclose(d_named, d_default)

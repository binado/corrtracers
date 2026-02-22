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
from corrtracers.params import BiasBinding, Parameter
from corrtracers.tracers import TracerType

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def test_instantiation_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    bias = 1.5
    density_kernel = DensityKernel.from_survey(survey, bias=bias)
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
    bias = 1.5
    density_kernel = DensityKernel.from_survey(survey, bias=bias)
    obs = GalaxyClustering(survey, kernels=[density_kernel])

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(cosmology, ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    bias = 1.5
    obs = GalaxyClustering(survey, kernels=[DensityKernel.from_survey(survey, bias)])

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
    kernel = DensityKernel.from_survey(survey, bias=1.5)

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


def test_supported_kernel_params_number_counts(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(survey, bias=1.5)
    png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0, p=1.0, bphi=2.0)
    obs = GalaxyClustering(survey, kernels=[density, png])

    assert set(obs.supported_kernel_params()) == {"b1", "bphi", "f_NL"}


def test_supported_kernel_params_include_named_bphi_binding(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(survey, bias=1.5)
    png = DensityPNGKernel.from_density_kernel(
        density, f_NL=10.0, p=1.0, bphi=BiasBinding(name="bphi_g1", value=2.0)
    )
    obs = GalaxyClustering(survey, kernels=[density, png])

    assert set(obs.supported_kernel_params()) == {"b1", "bphi", "bphi_g1", "f_NL"}


def test_kernel_derivative_raises_for_unsupported_param(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(survey, bias=1.5)
    obs = GalaxyClustering(survey, kernels=[density])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    with pytest.raises(ValueError, match="Parameter 'f_NL' is not supported"):
        obs.kernel_derivative(cosmology, "f_NL", ells, k, method="fftlog")


def test_supported_kernel_params_include_named_bias_binding(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(
        survey, bias=BiasBinding(name="b_g1", value=1.5)
    )
    obs = GalaxyClustering(survey, kernels=[density])

    assert set(obs.supported_kernel_params()) == {"b1", "b_g1"}


def test_kernel_derivative_accepts_named_bias_parameter(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(
        survey,
        bias=Parameter(
            name="b_g1",
            value=1.5,
            parameter_type="bias",
            latex_label=r"$b_{g,1}$",
        ),
    )
    obs = GalaxyClustering(survey, kernels=[density])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    d_named = obs.kernel_derivative(cosmology, "b_g1", ells, k, method="fftlog")
    d_legacy = obs.kernel_derivative(cosmology, "b1", ells, k, method="fftlog")
    np.testing.assert_allclose(d_named, d_legacy)


def test_kernel_derivative_accepts_named_bphi_parameter(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    density = DensityKernel.from_survey(survey, bias=1.5)
    png = DensityPNGKernel.from_density_kernel(
        density,
        f_NL=10.0,
        p=1.0,
        bphi=Parameter(
            name="bphi_g1",
            value=2.0,
            parameter_type="bias",
            latex_label=r"$b_{\phi,1}$",
        ),
    )
    obs = GalaxyClustering(survey, kernels=[png])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    d_named = obs.kernel_derivative(cosmology, "bphi_g1", ells, k, method="fftlog")
    d_legacy = obs.kernel_derivative(cosmology, "bphi", ells, k, method="fftlog")
    np.testing.assert_allclose(d_named, d_legacy)

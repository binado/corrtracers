import numpy as np
from typing import TYPE_CHECKING

from corrtracers.kernel import CMBLensingKernel, DensityKernel, PeculiarVelocityKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    CMBLensing,
    GalaxyClustering,
    PeculiarVelocity,
)
from corrtracers.tracers import TracerType

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def test_instantiation_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    bias = 1.5
    density_kernel = DensityKernel.from_survey(cosmology, survey, bias=bias)
    obs = GalaxyClustering(cosmology, survey, kernels=[density_kernel])

    assert obs.tracer_type == TracerType.GALAXY_CLUSTERING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], DensityKernel)


def test_instantiation_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(cosmology, survey)
    assert len(obs.kernels) == 0
    assert obs.tracer_type == TracerType.PECULIAR_VELOCITY

    obs.add_peculiar_velocity_kernel()
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], PeculiarVelocityKernel)


def test_instantiation_cmb(
    cosmology: "BaseCosmology", cmb_survey: "CMBLensingSurvey"
) -> None:
    z_kernel = np.linspace(0.01, 10, 50)
    kernel = CMBLensingKernel(cosmology, z_kernel)
    obs = CMBLensing(cosmology, cmb_survey, kernels=[kernel])

    assert obs.tracer_type == TracerType.CMB_LENSING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], CMBLensingKernel)


def test_compute_kernel_shapes_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    bias = 1.5
    density_kernel = DensityKernel.from_survey(cosmology, survey, bias=bias)
    obs = GalaxyClustering(cosmology, survey, kernels=[density_kernel])

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_galaxy(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    bias = 1.5
    obs = GalaxyClustering(
        cosmology, survey, kernels=[DensityKernel.from_survey(cosmology, survey, bias)]
    )

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)
    assert np.allclose(noise, obs.shot_noise)


def test_compute_kernel_shapes_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(cosmology, survey)
    obs.add_peculiar_velocity_kernel()

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_velocity(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    obs = PeculiarVelocity(cosmology, survey)

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)


def test_bbh_ell_prefactor(
    cosmology: "BaseCosmology", survey: "NumberCountsSurvey"
) -> None:
    ells = np.array([2, 10, 50])
    kernel = DensityKernel.from_survey(cosmology, survey, bias=1.5)

    obs_no_damping = BinaryBlackHoleClustering(
        cosmology, survey, kernels=[kernel], sky_area_uncertainty=None
    )
    assert np.allclose(
        obs_no_damping.ell_prefactor(ells), np.ones_like(ells, dtype=float)
    )

    sky_area_uncertainty = 200.0
    obs_damped = BinaryBlackHoleClustering(
        cosmology, survey, kernels=[kernel], sky_area_uncertainty=sky_area_uncertainty
    )
    ell_dampen = BinaryBlackHoleClustering._ell_dampen_from_sky_area_uncertainty(
        sky_area_uncertainty, degrees=True
    )
    expected = np.exp(-ells * (ells + 1) / ell_dampen**2)
    assert np.allclose(obs_damped.ell_prefactor(ells), expected)

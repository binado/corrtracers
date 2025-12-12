import numpy as np

from corrtracers.kernel import CMBLensingKernel, DensityKernel, PeculiarVelocityKernel
from corrtracers.observables import CMBLensing, GalaxyClustering, PeculiarVelocity
from corrtracers.tracers import TracerType


def test_instantiation_galaxy(cosmology, survey):
    bias = 1.5
    density_kernel = DensityKernel.from_survey(cosmology, survey, bias=bias)
    obs = GalaxyClustering(cosmology, survey, kernels=[density_kernel])

    assert obs.tracer_type == TracerType.GALAXY_CLUSTERING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], DensityKernel)


def test_instantiation_velocity(cosmology, survey):
    obs = PeculiarVelocity(cosmology, survey)
    assert len(obs.kernels) == 0
    assert obs.tracer_type == TracerType.PECULIAR_VELOCITY

    obs.add_peculiar_velocity_kernel()
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], PeculiarVelocityKernel)


def test_instantiation_cmb(cosmology, cmb_survey):
    z_kernel = np.linspace(0.01, 10, 50)
    kernel = CMBLensingKernel(cosmology, z_kernel)
    obs = CMBLensing(cosmology, cmb_survey, kernels=[kernel])

    assert obs.tracer_type == TracerType.CMB_LENSING
    assert len(obs.kernels) == 1
    assert isinstance(obs.kernels[0], CMBLensingKernel)


def test_compute_kernel_shapes_galaxy(cosmology, survey):
    bias = 1.5
    density_kernel = DensityKernel.from_survey(cosmology, survey, bias=bias)
    obs = GalaxyClustering(cosmology, survey, kernels=[density_kernel])

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_galaxy(cosmology, survey):
    bias = 1.5
    obs = GalaxyClustering(
        cosmology, survey, kernels=[DensityKernel.from_survey(cosmology, survey, bias)]
    )

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)
    assert np.allclose(noise, obs.shot_noise)


def test_compute_kernel_shapes_velocity(cosmology, survey):
    obs = PeculiarVelocity(cosmology, survey)
    obs.add_peculiar_velocity_kernel()

    ells = np.arange(2, 50)
    k = np.geomspace(1e-3, 1.0, 20)

    kernel_vals = obs.compute_kernel(ells, k)
    assert kernel_vals.shape == (len(ells), len(k))


def test_noise_spectrum_velocity(cosmology, survey):
    obs = PeculiarVelocity(cosmology, survey)

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells)
    assert noise.shape == ells.shape
    assert np.all(noise > 0)

import numpy as np
import pytest

from corrtracers.correlations import AngularClIntegrator
from corrtracers.kernel import DensityKernel, DensityPNGKernel
from corrtracers.observables import (
    BinaryBlackHoleClustering,
    GalaxyClustering,
    PeculiarVelocity,
)
from tests._helpers import (
    make_bias,
    make_bphi,
    make_cmb_lensing_observable,
    make_fnl,
    make_galaxy_observable,
)


def test_number_counts_observable_exposes_ell_limits_and_f_sky(survey) -> None:
    obs = make_galaxy_observable(survey, ell_min=10, ell_max=200)

    assert obs.ell_min == 10.0
    assert obs.ell_max == 200.0
    expected = survey.sky_area / (4.0 * np.pi)
    assert obs.f_sky == pytest.approx(expected)


def test_observable_ell_limits_invalid_range(survey) -> None:
    density_kernel = DensityKernel.from_survey(survey, bias=make_bias())
    with pytest.raises(ValueError, match="ell_min=200.0"):
        GalaxyClustering(survey, kernels=[density_kernel], ell_min=200, ell_max=10)


def test_number_counts_noise_spectrum_matches_shot_noise(cosmology, survey) -> None:
    obs = make_galaxy_observable(survey)

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells, cosmology)

    np.testing.assert_allclose(noise, np.full_like(ells, obs.shot_noise, dtype=float))


def test_peculiar_velocity_noise_matches_public_formula(cosmology, survey) -> None:
    obs = PeculiarVelocity(survey, alpha=0.35).add_peculiar_velocity_kernel()

    ells = np.arange(2, 50)
    noise = obs.noise_spectrum(ells, cosmology)

    hubble_parameter = cosmology.hubble_parameter(survey.z, units="inverse_Mpc")
    chi = cosmology.comoving_radial_distance(survey.z)
    dn_dchi = survey.normalized_nz * hubble_parameter
    integral = np.trapezoid(dn_dchi * chi, x=chi)
    expected = (cosmology.H0 / 299792.458 * obs.alpha * integral) ** 2 / (
        survey.total_number / survey.sky_area
    )

    np.testing.assert_allclose(noise, np.full_like(ells, expected, dtype=float))


def test_cmb_lensing_noise_spectrum_delegates_to_survey(cosmology, cmb_survey) -> None:
    obs = make_cmb_lensing_observable(cmb_survey, z_star=2.0)
    ells = np.array([100.0, 400.0, 900.0])

    np.testing.assert_allclose(
        obs.noise_spectrum(ells, cosmology), cmb_survey.noise_spectrum(ells)
    )


def test_bbh_ell_prefactor_matches_damping_formula(survey) -> None:
    ells = np.array([2, 10, 50])
    kernel = DensityKernel.from_survey(survey, bias=make_bias())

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


def test_parameters_property_number_counts_deduplicates_names(survey) -> None:
    b1 = make_bias("b1")
    fnl = make_fnl("f_NL")
    bphi = make_bphi("bphi")
    density = DensityKernel.from_survey(survey, bias=b1)
    png = DensityPNGKernel.from_density_kernel(density, f_NL=fnl, p=1.0, bphi=bphi)
    obs = GalaxyClustering(survey, kernels=[density, png])

    param_names = {p.name for p in obs.parameters}
    assert param_names == {"b1", "bphi", "f_NL"}


def test_density_amplitude_rescales_signal_cl(cosmology, survey) -> None:
    density_unit = DensityKernel.from_survey(
        survey, bias=make_bias("b_unit", value=1.0)
    )
    density_scaled = DensityKernel.from_survey(
        survey, bias=make_bias("b_scaled", value=2.5)
    )
    obs_unit = GalaxyClustering(survey, kernels=[density_unit])
    obs_scaled = GalaxyClustering(survey, kernels=[density_scaled])

    ells = np.array([10.0, 20.0, 30.0])
    k = np.array([0.01, 0.05, 0.1])
    kernel_unit = AngularClIntegrator(
        [obs_unit], ells, k, cosmology, integrator="fftlog"
    ).angular_cl_matrix(include_noise=False)[:, 0, 0]
    kernel_scaled = AngularClIntegrator(
        [obs_scaled], ells, k, cosmology, integrator="fftlog"
    ).angular_cl_matrix(include_noise=False)[:, 0, 0]

    np.testing.assert_allclose(kernel_scaled, (2.5**2) * kernel_unit, rtol=1e-10)

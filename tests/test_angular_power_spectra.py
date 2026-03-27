from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
import pytest
from numpy.testing import assert_allclose

from corrtracers.correlations import AngularClIntegrator, angular_cl_matrix
from corrtracers.cosmology import TransferFunction
from corrtracers.integrator import (
    FFTLogSourceTermIntegrator,
    LimberSourceTermIntegrator,
)
from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    DensityPNGKernel,
    GalaxyLensingKernel,
    PeculiarVelocityKernel,
    RSDKernel,
    WeakLensingKernel,
)
from corrtracers.observables import (
    CMBLensing,
    GalaxyClustering,
    PeculiarVelocity,
    WeakLensing,
)
from corrtracers.params import Parameter
from tests._helpers import make_bias, make_fnl

if TYPE_CHECKING:
    from corrtracers.cosmology import CAMBCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def _bias(value: float = 5.0) -> Parameter:
    return make_bias(value=value)


def _fnl(value: float = 100.0) -> Parameter:
    return make_fnl(value=value)


@pytest.fixture
def bias() -> Parameter:
    return make_bias(value=5.0)


@pytest.fixture
def fnl() -> Parameter:
    return make_fnl(value=100.0)


def test_cmb_lensing_spectra_agreement(
    cosmology: "CAMBCosmology",
    cmb_survey: "CMBLensingSurvey",
    ells: npt.NDArray,
    z: npt.NDArray,
    k: npt.NDArray,
) -> None:
    # Setup CMB Lensing - z_star set to max of z fixture (2.0), cosmology supports this range
    z_star = float(z[-1])
    kernel = CMBLensingKernel(z_star=z_star)
    cmb_lensing_obs = CMBLensing(
        cmb_survey, kernels=[kernel], zmin=float(z[0]), npoints=len(z)
    )

    # 1. Compute with FFTLog
    cl_matrix_fftlog = angular_cl_matrix(
        [cmb_lensing_obs], cosmology, ells, k, integrator="fftlog"
    )
    cl_fftlog = cl_matrix_fftlog[:, 0, 0]

    # 2. Compute with Limber
    cl_matrix_limber = angular_cl_matrix(
        [cmb_lensing_obs], cosmology, ells, k, integrator="limber"
    )
    cl_limber = cl_matrix_limber[:, 0, 0]

    # Test Limber accuracy at high-ell
    msg = "FFTLog x Limber mismatch at high-ell"
    low_ell = 20
    assert_allclose(
        cl_fftlog[ells > low_ell], cl_limber[ells > low_ell], rtol=5e-2, err_msg=msg
    )


def test_png_galaxy_clustering(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
    ells: npt.NDArray,
    k: npt.NDArray,
    bias: Parameter,
    fnl: Parameter,
) -> None:
    """
    Test that galaxy clustering with f_NL != 0 produces a non-zero power spectrum
    and that the PNG kernel is correctly added.
    """
    # Redshift array for kernels
    z_arr = np.linspace(0.01, 2.0, 100)

    # Always include DensityKernel
    density_kernel = DensityKernel.from_survey(survey, bias=bias, z=z_arr)

    # Add DensityPNGKernel via factory method
    png_kernel = DensityPNGKernel.from_density_kernel(density_kernel, f_NL=fnl, p=1.0)

    # Create GalaxyClustering observable with both kernels
    obs_g = GalaxyClustering(survey, kernels=[density_kernel, png_kernel])

    # Compute power spectrum using AngularClIntegrator
    integrator = AngularClIntegrator([obs_g], ells, k, cosmology, integrator="fftlog")
    cl_png = integrator.angular_cl_matrix()[:, 0, 0]

    # Assert that the power spectrum is not all zeros
    assert not np.allclose(cl_png, 0.0)
    # Further assert that the values are positive (as expected for auto-correlation)
    assert np.all(cl_png >= 0.0)

    # Test with f_NL = 0, should be different from PNG case
    density_kernel_no_png = DensityKernel.from_survey(survey, bias=bias, z=z_arr)
    obs_g_no_png = GalaxyClustering(survey, kernels=[density_kernel_no_png])
    integrator_no_png = AngularClIntegrator(
        [obs_g_no_png], ells, k, cosmology, integrator="fftlog"
    )
    cl_no_png = integrator_no_png.angular_cl_matrix()[:, 0, 0]

    assert not np.allclose(
        cl_png, cl_no_png, atol=1e-10
    )  # Should be significantly different


def test_angular_cl_kernel_matrix_reconstructs_observable_matrix(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
    k: npt.NDArray,
) -> None:
    ells = np.arange(5, 80)
    z_arr = np.linspace(0.01, 2.0, 128)

    obs_g = GalaxyClustering(
        survey,
        kernels=[
            DensityKernel.from_survey(survey, bias=_bias(1.5), z=z_arr),
            RSDKernel.from_survey(survey, z=z_arr),
            GalaxyLensingKernel.from_survey(survey, s=_bias(0.8), z=z_arr),
        ],
    )
    obs_w = WeakLensing(
        survey,
        kernels=[WeakLensingKernel.from_survey(survey)],
        shape_noise=0.0,
    )

    integrator = AngularClIntegrator(
        [obs_g, obs_w], ells, k, cosmology, integrator="limber"
    )
    cl_kernel = integrator.angular_cl_kernel_matrix()
    cl_obs = integrator.angular_cl_matrix(include_noise=False)

    assert cl_kernel.shape == (
        len(ells),
        len(integrator.kernels),
        len(integrator.kernels),
    )
    assert_allclose(cl_kernel, np.swapaxes(cl_kernel, 1, 2), rtol=0.0, atol=0.0)

    reconstructed = np.zeros_like(cl_obs)
    kernel_to_obs = integrator.kernel_to_observable_mapping
    for oi in range(len(integrator.observables)):
        mask_i = kernel_to_obs == oi
        for oj in range(len(integrator.observables)):
            mask_j = kernel_to_obs == oj
            reconstructed[:, oi, oj] = cl_kernel[:, mask_i][:, :, mask_j].sum(
                axis=(1, 2)
            )

    assert np.max(np.abs(cl_kernel)) > 0.0
    assert_allclose(reconstructed, cl_obs, rtol=1e-12, atol=0.0)


def test_weak_lensing_limber_matches_direct_chi_integration(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
) -> None:
    ells = np.arange(10, 400)
    k = np.geomspace(2e-3, 10.0, 256)

    kernel = WeakLensingKernel.from_survey(survey)
    weak_lensing_obs = WeakLensing(survey, kernels=[kernel], shape_noise=0.0)

    cl_limber = angular_cl_matrix(
        [weak_lensing_obs], cosmology, ells, k, integrator="limber"
    )[:, 0, 0]

    z_arr = survey.z
    chi_arr = cosmology.comoving_radial_distance(z_arr)
    k_limber = (ells[:, None] + 0.5) / chi_arr
    w = (
        kernel.amplitude()
        * kernel.window_function(cosmology, chi_arr)[None, :]
        * kernel.transfer_function(cosmology, k_limber, z_arr[None, :])
        * kernel.ell_prefactor(ells)[:, None]
    )
    pk = cosmology.primordial_power_spectrum(k_limber) / (k_limber**3 / (2 * np.pi**2))
    cl_ref = np.trapezoid(w * w * pk / chi_arr**2, x=chi_arr, axis=-1)
    cl_ref *= weak_lensing_obs.ell_prefactor(ells) ** 2

    assert_allclose(cl_limber, cl_ref, rtol=5e-4, atol=0.0)


def test_mixed_cmb_lensing_fftlog_cross_spectra_execute_and_match_limber(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
    cmb_survey: "CMBLensingSurvey",
) -> None:
    ells = np.arange(2, 220)
    k = np.geomspace(1e-3, 10.0, 256)
    z = np.linspace(0.01, 2.0, 256)

    obs_u = PeculiarVelocity(survey, alpha=0.2).add_peculiar_velocity_kernel(z=z)
    obs_g = GalaxyClustering(
        survey,
        kernels=[DensityKernel.from_survey(survey, bias=_bias(1.5), z=z)],
    )
    obs_k = CMBLensing(
        cmb_survey,
        kernels=[CMBLensingKernel(z_star=float(z[-1]))],
        zmin=float(z[0]),
        npoints=len(z),
    )

    cl_matrix_fftlog = angular_cl_matrix(
        [obs_u, obs_g, obs_k],
        cosmology,
        ells,
        k,
        integrator="fftlog",
    )
    cl_matrix_limber = angular_cl_matrix(
        [obs_u, obs_g, obs_k],
        cosmology,
        ells,
        k,
        integrator="limber",
    )

    assert np.all(np.isfinite(cl_matrix_fftlog))
    assert np.all(np.isfinite(cl_matrix_limber))
    assert_allclose(
        cl_matrix_fftlog[ells > 20, 1, 2],
        cl_matrix_limber[ells > 20, 1, 2],
        rtol=7e-2,
        atol=0.0,
    )
    assert np.max(np.abs(cl_matrix_fftlog[:, 0, 2])) > 1e-13


def test_limber_source_term_for_peculiar_velocity_includes_inverse_k(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
) -> None:
    ells = np.array([5.0, 15.0, 30.0])
    k = np.geomspace(1e-3, 1.0, 32)
    kernel = PeculiarVelocityKernel.from_survey(survey, z=np.linspace(0.01, 1.5, 128))

    source_terms = LimberSourceTermIntegrator()([kernel], cosmology, ells, k)[:, 0, :]

    chi = (ells[:, None] + 0.5) / k[None, :]
    z = cosmology.redshift_at_comoving_radial_distance(chi)
    expected = (
        kernel.ell_prefactor(ells)[:, None]
        * kernel.window_function(cosmology, chi)
        * kernel.transfer_function(cosmology, k[None, :], z)
    )
    expected = np.nan_to_num(expected)

    assert_allclose(source_terms, expected, rtol=1e-10, atol=0.0)


def test_peculiar_velocity_newtonian_transfer_matches_legacy_source_terms(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
) -> None:
    class LegacyPeculiarVelocityKernel(PeculiarVelocityKernel):
        transfer_function_type = TransferFunction.DENSITY_CONTRAST

        def window_function(
            self,
            cosmology: "CAMBCosmology",
            chi: npt.NDArray,
        ) -> npt.NDArray:
            z = cosmology.redshift_at_comoving_radial_distance(chi)
            hubble_parameter = cosmology.hubble_parameter(z, units="inverse_Mpc")
            growth_rate = cosmology.growth_rate(z)
            dn_dchi = self._normalized_dn_dchi(cosmology, chi)
            return np.nan_to_num(hubble_parameter * growth_rate * dn_dchi / (1 + z))

    ells = np.array([5.0, 15.0, 30.0, 60.0])
    k = np.geomspace(1e-3, 1.0, 40)
    z = np.linspace(0.01, 1.5, 128)

    kernel_new = PeculiarVelocityKernel.from_survey(survey, z=z)
    kernel_old = LegacyPeculiarVelocityKernel(kernel_new.z, kernel_new.nz)

    chi = (ells[:, None] + 0.5) / k[None, :]
    z_eval = cosmology.redshift_at_comoving_radial_distance(chi)

    source_new = np.nan_to_num(
        kernel_new.ell_prefactor(ells)[:, None]
        * kernel_new.window_function(cosmology, chi)
        * kernel_new.transfer_function(cosmology, k[None, :], z_eval)
    )
    source_old = np.nan_to_num(
        kernel_old.ell_prefactor(ells)[:, None]
        * kernel_old.window_function(cosmology, chi)
        * kernel_old.transfer_function(cosmology, k[None, :], z_eval)
    )
    mask = (np.abs(source_old) > 0.0) & (np.abs(source_new) > 0.0)
    ratio = source_new[mask] / source_old[mask]
    normalization = np.median(ratio)

    assert np.median(np.abs(ratio / normalization - 1.0)) < 1e-3
    assert_allclose(source_new / normalization, source_old, rtol=1e-3, atol=0.0)


def test_fftlog_source_term_honors_transfer_k_prefactor(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
) -> None:
    class PeculiarVelocityKernelNoPrefactor(PeculiarVelocityKernel):
        def transfer_k_prefactor(self, k: npt.NDArray) -> npt.NDArray:
            return np.ones_like(k, dtype=np.float64)

    class PeculiarVelocityKernelConstantPrefactor(PeculiarVelocityKernel):
        def transfer_k_prefactor(self, k: npt.NDArray) -> npt.NDArray:
            return 2.5 * np.ones_like(k, dtype=np.float64)

    ells = np.arange(2, 40)
    k = np.geomspace(1e-3, 1.0, 64)
    z = np.linspace(0.01, 1.5, 128)
    kernel = PeculiarVelocityKernel.from_survey(survey, z=z)
    kernel_no_prefactor = PeculiarVelocityKernelNoPrefactor(kernel.z, kernel.nz)
    kernel_constant_prefactor = PeculiarVelocityKernelConstantPrefactor(
        kernel.z, kernel.nz
    )

    integrator = FFTLogSourceTermIntegrator()
    with_prefactor = integrator([kernel_constant_prefactor], cosmology, ells, k)[
        :, 0, :
    ]
    without_prefactor = integrator([kernel_no_prefactor], cosmology, ells, k)[:, 0, :]

    assert_allclose(
        with_prefactor,
        2.5 * without_prefactor,
        rtol=1e-10,
        atol=0.0,
    )


def test_density_fftlog_is_stable_across_transfer_mode_counts(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
) -> None:
    ells = np.arange(2, 180)
    k = np.geomspace(1e-3, 10.0, 256)
    z = np.linspace(0.01, 2.0, 256)
    obs_g = GalaxyClustering(
        survey,
        kernels=[DensityKernel.from_survey(survey, bias=_bias(1.5), z=z)],
    )

    cl_modes_1 = angular_cl_matrix(
        [obs_g],
        cosmology,
        ells,
        k,
        integrator=FFTLogSourceTermIntegrator(transfer_n_modes=1),
    )[:, 0, 0]
    cl_modes_3 = angular_cl_matrix(
        [obs_g],
        cosmology,
        ells,
        k,
        integrator=FFTLogSourceTermIntegrator(transfer_n_modes=3),
    )[:, 0, 0]

    assert np.all(np.isfinite(cl_modes_1))
    assert np.all(np.isfinite(cl_modes_3))
    assert_allclose(cl_modes_1, cl_modes_3, rtol=1e-2, atol=0.0)

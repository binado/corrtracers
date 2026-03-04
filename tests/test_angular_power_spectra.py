from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from corrtracers.scripts.angular_power_spectra import BiasParams
from numpy.testing import assert_allclose

from corrtracers.correlations import angular_cl_matrix
from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    DensityPNGKernel,
    Kernel,
    WeakLensingKernel,
)
from corrtracers.observables import CMBLensing, GalaxyClustering, WeakLensing
from corrtracers.params import Parameter

if TYPE_CHECKING:
    from corrtracers.cosmology import CAMBCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def _bias(value: float = 5.0) -> Parameter:
    return Parameter(name="b1", value=value, parameter_type="bias", latex_label="b1")


def _fnl(value: float = 100.0) -> Parameter:
    return Parameter(name="f_NL", value=value, parameter_type="fnl", latex_label="f_NL")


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
) -> None:
    """
    Test that galaxy clustering with f_NL != 0 produces a non-zero power spectrum
    and that the PNG kernel is correctly added.
    """
    # Setup BiasParams with non-zero f_NL
    galaxy_bias_params = BiasParams(type="constant", const=5.0, f_NL=100.0, p=1.0)

    # Redshift array for kernels
    z_arr = np.linspace(0.01, 2.0, 100)

    b1 = _bias(galaxy_bias_params.const)
    f_NL_param = _fnl(galaxy_bias_params.f_NL)

    # Always include DensityKernel
    density_kernel = DensityKernel.from_survey(survey, bias=b1, z=z_arr)

    kernels: list[Kernel] = [density_kernel]

    # Add DensityPNGKernel if f_NL is non-zero
    if galaxy_bias_params.f_NL != 0.0:
        png_kernel = DensityPNGKernel.from_survey(
            survey,
            bias=b1,
            z=z_arr,
            f_NL=f_NL_param,
            p=galaxy_bias_params.p,
        )
        kernels.append(png_kernel)

    # Create GalaxyClustering observable with both kernels
    obs_g = GalaxyClustering(survey, kernels=kernels)

    # Compute power spectrum
    cl_matrix = angular_cl_matrix([obs_g], cosmology, ells, k, integrator="fftlog")
    cl_png = cl_matrix[:, 0, 0]

    # Assert that the power spectrum is not all zeros
    assert not np.allclose(cl_png, 0.0)
    # Further assert that the values are positive (as expected for auto-correlation)
    assert np.all(cl_png >= 0.0)

    # Test with f_NL = 0, should be different from PNG case
    b1_no_png = _bias(5.0)
    density_kernel_no_png = DensityKernel.from_survey(survey, bias=b1_no_png, z=z_arr)
    obs_g_no_png = GalaxyClustering(survey, kernels=[density_kernel_no_png])
    cl_matrix_no_png = angular_cl_matrix(
        [obs_g_no_png], cosmology, ells, k, integrator="fftlog"
    )
    cl_no_png = cl_matrix_no_png[:, 0, 0]

    assert not np.allclose(
        cl_png, cl_no_png, atol=1e-10
    )  # Should be significantly different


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
    w = weak_lensing_obs.limber_integrand(cosmology, z_arr, ells)
    k_limber = (ells[:, None] + 0.5) / chi_arr
    pk = cosmology.primordial_power_spectrum(k_limber) / (k_limber**3 / (2 * np.pi**2))
    cl_ref = np.trapezoid(w * w * pk / chi_arr**2, x=chi_arr, axis=-1)
    cl_ref *= weak_lensing_obs.ell_prefactor(ells) ** 2

    assert_allclose(cl_limber, cl_ref, rtol=5e-4, atol=0.0)

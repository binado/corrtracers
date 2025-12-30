from typing import TYPE_CHECKING

import numpy as np
from numpy.testing import assert_allclose

from corrtracers.correlations import (
    compute_angular_cl,
    compute_angular_cl_limber,
)
from corrtracers.kernel import (
    CMBLensingKernel,
    DensityKernel,
    DensityPNGKernel,
    Kernel,
)
from corrtracers.observables import CMBLensing, GalaxyClustering
from corrtracers.scripts.angular_power_spectra import BiasParams

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from corrtracers.cosmology import CAMBCosmology
    from corrtracers.surveys import CMBLensingSurvey, NumberCountsSurvey


def test_cmb_lensing_spectra_agreement(
    cosmology: "CAMBCosmology",
    cmb_survey: "CMBLensingSurvey",
    ells: "NDArray",
    z: "NDArray",
    k: "NDArray",
) -> None:
    # Setup CMB Lensing
    kernel = CMBLensingKernel(cosmology, z)
    cmb_lensing_obs = CMBLensing(cosmology, cmb_survey, kernels=[kernel])

    cmb_lensing_obs.compute_kernel(ells, k)

    # 1. Compute with FFTLog
    cl_fftlog = compute_angular_cl(cmb_lensing_obs, cmb_lensing_obs, ells, k)

    # 2. Compute with Limber (1024 points)
    # Integrate up to z_star
    cl_limber = compute_angular_cl_limber(
        cmb_lensing_obs,
        cmb_lensing_obs,
        cosmology,
        ells,
        cmb_lensing_obs.cmb_lensing_kernel.z,
    )

    # 3. Compute with CAMB directly
    lmin = ells[0]
    lmax = ells[-1]
    cl_camb = 0.5 * np.pi * cosmology.results.get_lens_potential_cls(lmax)[lmin:, 0]

    # Test Limber accuracy at high-ell
    msg = "FFTLog x Limber mismatch at high-ell"
    low_ell = 20
    assert_allclose(
        cl_fftlog[ells > low_ell], cl_limber[ells > low_ell], rtol=3e-2, err_msg=msg
    )
    # Test Limber accuracy at low-ell
    msg = "FFTLog x Limber mismatch at low-ell"
    assert_allclose(
        cl_fftlog[ells <= low_ell], cl_limber[ells <= low_ell], rtol=0.3, err_msg=msg
    )
    # Test CAMB accuracy
    assert_allclose(cl_fftlog, cl_camb, rtol=1e-2, err_msg="FFTLog x CAMB mismatch")
    msg = "CAMB x Limber mismatch at high-ell"
    assert_allclose(
        cl_limber[ells > low_ell], cl_camb[ells > low_ell], rtol=1e-2, err_msg=msg
    )


def test_png_galaxy_clustering(
    cosmology: "CAMBCosmology",
    survey: "NumberCountsSurvey",
    ells: np.ndarray,
    k: np.ndarray,
) -> None:
    """
    Test that galaxy clustering with f_NL != 0 produces a non-zero power spectrum
    and that the PNG kernel is correctly added.
    """
    # Use the provided 'survey' fixture
    # The survey is already a NumberCountsSurvey object
    # survey = NumberCountsSurvey(
    #     name="test_survey",
    #     z=generic_number_counts_survey_data["z"],
    #     nz=generic_number_counts_survey_data["nz"],
    #     n_eff=1e-3,  # Dummy value
    #     sky_area=1.0,  # Dummy value
    # )

    # Setup BiasParams with non-zero f_NL
    galaxy_bias_params = BiasParams(type="constant", const=5.0, f_NL=100.0, p=1.0)

    # Redshift array for kernels
    z_arr = np.linspace(0.01, 2.0, 100)

    # Always include DensityKernel
    density_kernel = DensityKernel.from_survey(
        cosmology, survey, bias=galaxy_bias_params.const, z=z_arr
    )

    kernels: list[Kernel] = [density_kernel]

    # Add DensityPNGKernel if f_NL is non-zero
    if galaxy_bias_params.f_NL != 0.0:
        png_kernel = DensityPNGKernel.from_survey(
            cosmology,
            survey,
            bias=galaxy_bias_params.const,
            z=z_arr,
            f_NL=galaxy_bias_params.f_NL,
            p=galaxy_bias_params.p,
        )
        kernels.append(png_kernel)

    # Create GalaxyClustering observable with both kernels
    obs_g = GalaxyClustering(cosmology, survey, kernels=kernels)

    # Compute power spectrum
    cl_png = compute_angular_cl(obs_g, obs_g, ells, k)

    # Assert that the power spectrum is not all zeros
    assert not np.allclose(cl_png, 0.0)
    # Further assert that the values are positive (as expected for auto-correlation)
    assert np.all(cl_png >= 0.0)

    # Test with f_NL = 0, should be different from PNG case
    galaxy_bias_params_no_png = BiasParams(type="constant", const=5.0, f_NL=0.0, p=1.0)
    density_kernel_no_png = DensityKernel.from_survey(
        cosmology, survey, bias=galaxy_bias_params_no_png.const, z=z_arr
    )
    obs_g_no_png = GalaxyClustering(cosmology, survey, kernels=[density_kernel_no_png])
    cl_no_png = compute_angular_cl(obs_g_no_png, obs_g_no_png, ells, k)

    assert not np.allclose(
        cl_png, cl_no_png, atol=1e-10
    )  # Should be significantly different

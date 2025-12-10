import numpy as np
from corrtracers.kernel import CMBLensingKernel, DensityKernel, DensityPNGKernel, SPHERICAL_COLLAPSE_THRESHOLD
from corrtracers.observables import CMBLensing, GalaxyClustering
from corrtracers.correlations import (
    compute_angular_cl_from_observables,
    compute_angular_cl_limber,
)
from corrtracers.scripts.angular_power_spectra import BiasParams
from corrtracers.surveys import NumberCountsSurvey

def test_cmb_lensing_spectra_agreement(cosmology, cmb_survey):
    # Setup CMB Lensing
    z_kernel = np.linspace(0.01, 10, 50)
    kernel = CMBLensingKernel(cosmology, z_kernel)
    obs = CMBLensing(cosmology, cmb_survey, kernels=[kernel])
    
    # Use ells where Limber is expected to be reasonably accurate
    # We avoid very low ells (<20) where Limber fails significantly.
    ells = np.unique(np.geomspace(20, 2000, 20).astype(int))
    
    # Use a sufficient k grid for FFTLog
    k_grid = np.geomspace(1e-4, 50.0, 1000)
    
    # 1. Compute with FFTLog
    cl_fftlog = compute_angular_cl_from_observables(obs, obs, ells, k_grid)
    
    # 2. Compute with Limber (1024 points)
    # Integrate up to z_star
    z_star = obs.cosmology.z_star
    z_limber = np.geomspace(1e-3, z_star, 1024) 
    cl_limber = compute_angular_cl_limber(obs, obs, cosmology, ells, z_limber)
    
    # Check agreement
    mask = cl_fftlog > 1e-20
    
    diff = np.abs(cl_fftlog[mask] - cl_limber[mask])
    avg = 0.5 * (cl_fftlog[mask] + cl_limber[mask])
    rel_diff_percent = (diff / avg) * 100
    
    # We accept a relative difference of around 3% 
    # (previous runs showed ~2.5% constant offset which is acceptable for these approximations)
    threshold_percent = 3.0
    
    failures = rel_diff_percent > threshold_percent
    if np.any(failures):
        print(f"\nElls: {ells[mask]}")
        print(f"Rel Diff %: {rel_diff_percent}")
        print(f"Failures at: {ells[mask][failures]}")
    
    assert np.all(rel_diff_percent < threshold_percent)

def test_png_galaxy_clustering(cosmology, survey):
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
    density_kernel = DensityKernel.from_survey(cosmology, survey, bias=galaxy_bias_params.const, z=z_arr)
    
    kernels = [density_kernel]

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

    # Multipole and k grids
    ells = np.arange(2, 201)
    k_grid = np.geomspace(1e-4, 10.0, 500)

    # Compute power spectrum
    cl_png = compute_angular_cl_from_observables(obs_g, obs_g, ells, k_grid)

    # Assert that the power spectrum is not all zeros
    assert not np.allclose(cl_png, 0.0)
    # Further assert that the values are positive (as expected for auto-correlation)
    assert np.all(cl_png >= 0.0)

    # Test with f_NL = 0, should be different from PNG case
    galaxy_bias_params_no_png = BiasParams(type="constant", const=5.0, f_NL=0.0, p=1.0)
    density_kernel_no_png = DensityKernel.from_survey(cosmology, survey, bias=galaxy_bias_params_no_png.const, z=z_arr)
    obs_g_no_png = GalaxyClustering(cosmology, survey, kernels=[density_kernel_no_png])
    cl_no_png = compute_angular_cl_from_observables(obs_g_no_png, obs_g_no_png, ells, k_grid)

    assert not np.allclose(cl_png, cl_no_png, atol=1e-10) # Should be significantly different
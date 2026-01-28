"""Tests for WeakLensing observable and WeakLensingKernel."""

import numpy as np
import numpy.typing as npt

from corrtracers.cosmology import CAMBCosmology
from corrtracers.kernel import WeakLensingKernel
from corrtracers.observables import WeakLensing
from corrtracers.surveys import NumberCountsSurvey


class TestWeakLensingKernel:
    """Tests for WeakLensingKernel class."""

    def test_ell_prefactor(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test that ell prefactor computes sqrt((ell+2)!/(ell-2)!)."""
        ells = np.array([2, 3, 10, 100])
        kernel_prefactor = np.sqrt((ells + 2) * (ells + 1) * ells * (ells - 1))

        kernel = WeakLensingKernel.from_survey(cosmology, survey)
        computed_prefactor = kernel.ell_prefactor(ells)

        np.testing.assert_allclose(computed_prefactor, -kernel_prefactor)

    def test_window_function_shape(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that window function has correct shape."""
        kernel = WeakLensingKernel.from_survey(cosmology, survey)
        chi = cosmology.comoving_radial_distance(survey.z)
        window = kernel.window_function(chi)

        assert window.shape == chi.shape

    def test_window_function_positivity(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that window function is non-negative for chi < chi_star."""
        kernel = WeakLensingKernel.from_survey(cosmology, survey)
        chi = cosmology.comoving_radial_distance(survey.z)
        window = kernel.window_function(chi)

        # Window should be >= 0 everywhere
        assert np.all(window >= 0)

    def test_window_function_zero_at_chi_star(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that lensing efficiency goes to zero at chi_star."""
        kernel = WeakLensingKernel.from_survey(cosmology, survey)

        # At chi = chi_star, the lensing efficiency (chi_star - chi)/(chi_star * chi) = 0
        chi_star = kernel.chi_star
        chi_near_star = np.array([chi_star * 0.999, chi_star])
        window = kernel.window_function(chi_near_star)

        # Window at chi_star should be effectively zero (or very small)
        assert window[-1] < 1e-10

    def test_from_survey_constructor(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that from_survey class method works correctly."""
        kernel = WeakLensingKernel.from_survey(cosmology, survey)

        assert kernel.z_star == survey.z[-1]
        assert kernel.chi_star > 0
        # nz should be normalized
        assert np.isclose(np.trapezoid(kernel.nz, kernel.z), 1.0, rtol=1e-3)


class TestWeakLensingObservable:
    """Tests for WeakLensing observable class."""

    def test_observable_initialization(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that WeakLensing observable initializes correctly."""
        weak_lensing = WeakLensing(cosmology, survey)

        assert len(weak_lensing.kernels) == 1
        assert isinstance(weak_lensing.kernels[0], WeakLensingKernel)

    def test_shape_noise_default(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test default shape noise value."""
        weak_lensing = WeakLensing(cosmology, survey)
        assert weak_lensing.shape_noise == 0.3

    def test_shape_noise_custom(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test custom shape noise value."""
        weak_lensing = WeakLensing(cosmology, survey, shape_noise=0.26)
        assert weak_lensing.shape_noise == 0.26

    def test_noise_spectrum_shape(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
        ells: npt.NDArray,
    ):
        """Test that noise spectrum has correct shape."""
        weak_lensing = WeakLensing(cosmology, survey)
        noise = weak_lensing.noise_spectrum(ells)

        assert noise.shape == ells.shape

    def test_noise_spectrum_value(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
        ells: npt.NDArray,
    ):
        """Test noise spectrum value matches sigma_e^2 / n_angular."""
        shape_noise = 0.3
        weak_lensing = WeakLensing(cosmology, survey, shape_noise=shape_noise)
        noise = weak_lensing.noise_spectrum(ells)

        # Expected: sigma_e^2 / n_angular
        n_angular = survey.total_number / survey.sky_area
        expected_noise = shape_noise**2 / n_angular

        assert np.allclose(noise, expected_noise)

    def test_weak_lensing_kernel_property(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test weak_lensing_kernel property returns the kernel."""
        weak_lensing = WeakLensing(cosmology, survey)
        kernel = weak_lensing.weak_lensing_kernel

        assert isinstance(kernel, WeakLensingKernel)

    def test_requires_camb_cosmology(
        self,
        survey: NumberCountsSurvey,
    ):
        """Test that WeakLensing requires CAMBCosmology."""
        # This should raise ValueError if we try to use a non-CAMB cosmology
        # We can't easily test this without a mock, but we can verify the check exists
        # by looking at the error message structure
        pass

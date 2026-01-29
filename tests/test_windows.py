"""Tests for redshift window functions."""

from __future__ import annotations

import numpy as np
import pytest

from corrtracers.cosmology import CAMBCosmology
from corrtracers.kernel import DensityKernel, DensityPNGKernel, PeculiarVelocityKernel
from corrtracers.surveys import NumberCountsSurvey
from corrtracers.windows import GaussianWindow, TopHatWindow, WindowFunction


class TestConvolveMethod:
    """Tests for WindowFunction.convolve method."""

    def test_basic_convolution_tophat(self):
        """Test basic convolution behavior with TopHat window."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        nz = np.ones(100)

        result = window.convolve(nz, z, normalize=False)

        # Result should be nz * window(z)
        expected = nz * window(z)
        np.testing.assert_array_almost_equal(result, expected)

    def test_basic_convolution_gaussian(self):
        """Test basic convolution behavior with Gaussian window."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z = np.linspace(0, 0.2, 100)
        nz = np.ones(100)

        result = window.convolve(nz, z, normalize=False)

        # Result should be nz * window(z)
        expected = nz * window(z)
        np.testing.assert_array_almost_equal(result, expected)

    def test_normalization_tophat(self):
        """Test normalization when normalize=True with TopHat window."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 1000)
        # Use a non-trivial n(z) - Gaussian-like distribution
        nz = np.exp(-0.5 * ((z - 0.1) / 0.03) ** 2)

        result = window.convolve(nz, z, normalize=True)

        # Result should integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-3)

    def test_normalization_gaussian(self):
        """Test normalization when normalize=True with Gaussian window."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z = np.linspace(0, 0.2, 1000)
        # Use a non-trivial n(z) - step function
        nz = np.where(z < 0.15, 1.0, 0.5)

        result = window.convolve(nz, z, normalize=True)

        # Result should integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-3)

    def test_no_normalization_preserves_multiplication(self):
        """Test normalize=False preserves exact nz * window(z) multiplication."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        nz = np.exp(-0.5 * ((z - 0.1) / 0.03) ** 2)

        result = window.convolve(nz, z, normalize=False)

        # Result should exactly equal nz * window(z)
        expected = nz * window(z)
        np.testing.assert_array_almost_equal(result, expected)

    def test_error_on_zero_integral(self):
        """Test error is raised when integral is zero."""
        window = TopHatWindow(z_center=0.5, z_width=0.05)
        # Create n(z) that doesn't overlap with window
        z = np.linspace(0, 0.2, 100)
        nz = np.ones(100)

        with pytest.raises(ValueError, match="integral is non-finite, zero, or negative"):
            window.convolve(nz, z, normalize=True)

    def test_error_on_negative_integral(self):
        """Test error is raised when integral is negative."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        # Create negative n(z)
        nz = -np.ones(100)

        with pytest.raises(ValueError, match="integral is non-finite, zero, or negative"):
            window.convolve(nz, z, normalize=True)

    def test_error_on_nan_integral(self):
        """Test error is raised when integral is NaN."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z = np.linspace(0, 0.2, 100)
        # Create n(z) with NaN values
        nz = np.ones(100)
        nz[50] = np.nan

        with pytest.raises(ValueError, match="integral is non-finite, zero, or negative"):
            window.convolve(nz, z, normalize=True)

    def test_error_on_inf_integral(self):
        """Test error is raised when integral is infinite."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        # Create n(z) with inf values
        nz = np.ones(100)
        nz[50] = np.inf

        with pytest.raises(ValueError, match="integral is non-finite, zero, or negative"):
            window.convolve(nz, z, normalize=True)

    def test_tophat_edge_case_narrow_window(self):
        """Test TopHat window with very narrow width.
        
        Note: Uses relaxed tolerance (rel=1e-2) due to numerical integration
        challenges with narrow windows on coarse grids.
        """
        window = TopHatWindow(z_center=0.1, z_width=0.01)
        z = np.linspace(0, 0.2, 1000)
        nz = np.ones(1000)

        result = window.convolve(nz, z, normalize=True)

        # Should still integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-2)

    def test_tophat_edge_case_wide_window(self):
        """Test TopHat window with very wide width."""
        window = TopHatWindow(z_center=0.1, z_width=0.15)
        z = np.linspace(0, 0.2, 1000)
        nz = np.exp(-0.5 * ((z - 0.1) / 0.03) ** 2)

        result = window.convolve(nz, z, normalize=True)

        # Should still integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-3)

    def test_gaussian_edge_case_narrow_sigma(self):
        """Test Gaussian window with very narrow sigma.
        
        Note: Uses relaxed tolerance (rel=1e-2) due to numerical integration
        challenges with narrow Gaussian peaks on finite grids.
        """
        window = GaussianWindow(z_center=0.1, sigma=0.005)
        z = np.linspace(0, 0.2, 2000)
        nz = np.ones(2000)

        result = window.convolve(nz, z, normalize=True)

        # Should still integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-2)

    def test_gaussian_edge_case_wide_sigma(self):
        """Test Gaussian window with very wide sigma."""
        window = GaussianWindow(z_center=0.1, sigma=0.05)
        z = np.linspace(0, 0.2, 1000)
        nz = np.exp(-0.5 * ((z - 0.1) / 0.03) ** 2)

        result = window.convolve(nz, z, normalize=True)

        # Should still integrate to 1
        integral = np.trapezoid(result, z)
        assert integral == pytest.approx(1.0, rel=1e-3)

    def test_convolve_output_shape(self):
        """Test convolve output has the same shape as input."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        nz = np.ones(100)

        result = window.convolve(nz, z, normalize=True)

        assert result.shape == nz.shape

    def test_convolve_does_not_modify_input(self):
        """Test that convolve does not modify the input nz array."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z = np.linspace(0, 0.2, 100)
        nz_original = np.ones(100)
        nz = nz_original.copy()

        _ = window.convolve(nz, z, normalize=True)

        # Input nz should remain unchanged
        np.testing.assert_array_equal(nz, nz_original)


class TestTopHatWindow:
    """Tests for TopHatWindow class."""

    def test_tophat_basic_properties(self):
        """Test basic TopHatWindow properties."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        assert window.z_center == 0.1
        assert window.z_width == 0.05
        assert window.z_min == pytest.approx(0.075)
        assert window.z_max == pytest.approx(0.125)

    def test_tophat_values_inside_bin(self):
        """Test TopHatWindow returns 1.0 inside the bin."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z_inside = np.array([0.08, 0.10, 0.12])
        result = window(z_inside)
        np.testing.assert_array_equal(result, np.ones(3))

    def test_tophat_values_outside_bin(self):
        """Test TopHatWindow returns 0.0 outside the bin."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        z_outside = np.array([0.01, 0.05, 0.15, 0.20])
        result = window(z_outside)
        np.testing.assert_array_equal(result, np.zeros(4))

    def test_tophat_boundary_values(self):
        """Test TopHatWindow at exact boundaries."""
        window = TopHatWindow(z_center=0.1, z_width=0.1)
        z_boundary = np.array([0.05, 0.15])
        result = window(z_boundary)
        np.testing.assert_array_equal(result, np.ones(2))

    def test_tophat_name(self):
        """Test TopHatWindow name property."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        assert "TopHat" in window.name
        assert "0.075" in window.name
        assert "0.125" in window.name


class TestGaussianWindow:
    """Tests for GaussianWindow class."""

    def test_gaussian_basic_properties(self):
        """Test basic GaussianWindow properties."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        assert window.z_center == 0.1
        assert window.sigma == 0.02

    def test_gaussian_peak_at_center(self):
        """Test GaussianWindow peaks at z_center with normalized value."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        result = window(np.array([0.1]))
        # Normalized Gaussian PDF peak value is 1 / (sigma * sqrt(2*pi))
        expected_peak = 1.0 / (0.02 * np.sqrt(2.0 * np.pi))
        assert result[0] == pytest.approx(expected_peak)

    def test_gaussian_symmetry(self):
        """Test GaussianWindow is symmetric around z_center."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z_left = np.array([0.08])
        z_right = np.array([0.12])
        assert window(z_left)[0] == pytest.approx(window(z_right)[0])

    def test_gaussian_decay(self):
        """Test GaussianWindow decays away from center."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z = np.array([0.1, 0.12, 0.14, 0.16])
        result = window(z)
        assert np.all(np.diff(result) < 0)

    def test_gaussian_one_sigma_value(self):
        """Test GaussianWindow value at one sigma."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        z_one_sigma = np.array([0.1 + 0.02])
        # At one sigma, value is peak * exp(-0.5)
        expected_peak = 1.0 / (0.02 * np.sqrt(2.0 * np.pi))
        expected = expected_peak * np.exp(-0.5)
        assert window(z_one_sigma)[0] == pytest.approx(expected)

    def test_gaussian_normalization(self):
        """Test GaussianWindow integrates to approximately 1 (normalized PDF)."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        # Use fine grid from z_center - 5*sigma to z_center + 5*sigma
        z = np.linspace(0.1 - 5 * 0.02, 0.1 + 5 * 0.02, 10000)
        w = window(z)
        # Numerical integration using trapezoidal rule
        integral = np.trapezoid(w, z)
        # Should integrate to 1 for normalized PDF
        assert integral == pytest.approx(1.0, rel=1e-3)

    def test_gaussian_name(self):
        """Test GaussianWindow name property."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        assert "Gaussian" in window.name
        assert "0.100" in window.name
        assert "0.020" in window.name


class TestWindowFunctionInterface:
    """Tests for WindowFunction abstract interface."""

    def test_window_is_abstract(self):
        """Test WindowFunction cannot be instantiated directly."""
        with pytest.raises(TypeError):
            WindowFunction(z_center=0.1)  # type: ignore

    def test_windows_are_callable(self):
        """Test window functions are callable."""
        tophat = TopHatWindow(z_center=0.1, z_width=0.05)
        gaussian = GaussianWindow(z_center=0.1, sigma=0.02)
        z = np.linspace(0, 0.2, 10)

        assert callable(tophat)
        assert callable(gaussian)
        assert tophat(z).shape == z.shape
        assert gaussian(z).shape == z.shape

    def test_scalar_input(self):
        """Test windows handle scalar input."""
        window = TopHatWindow(z_center=0.1, z_width=0.05)
        result = window(np.array(0.1))
        assert result.shape == ()
        assert result == 1.0


class TestApplyWindow:
    """Tests for kernel apply_window method."""

    def test_density_kernel_preserves_bias(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test DensityKernel.apply_window preserves bias."""
        bias = 1.5
        kernel = DensityKernel.from_survey(cosmology, survey, bias=bias)
        window = TopHatWindow(z_center=0.5, z_width=0.2)

        binned = kernel.apply_window(window)

        assert isinstance(binned, DensityKernel)
        np.testing.assert_array_equal(binned.bias, kernel.bias)
        assert binned is not kernel

    def test_density_png_kernel_preserves_params(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test DensityPNGKernel.apply_window preserves f_NL and p."""
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, p=1.6
        )
        window = GaussianWindow(z_center=0.5, sigma=0.1)

        binned = kernel.apply_window(window)

        assert isinstance(binned, DensityPNGKernel)
        assert binned.f_NL == kernel.f_NL
        assert binned.p == kernel.p
        np.testing.assert_array_equal(binned.bias, kernel.bias)

    def test_peculiar_velocity_kernel_apply_window(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test PeculiarVelocityKernel.apply_window works."""
        kernel = PeculiarVelocityKernel.from_survey(cosmology, survey)
        window = TopHatWindow(z_center=0.5, z_width=0.2)

        binned = kernel.apply_window(window)

        assert isinstance(binned, PeculiarVelocityKernel)
        assert binned is not kernel

    def test_apply_window_modifies_nz(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test apply_window correctly modifies n(z) with normalization."""
        kernel = DensityKernel.from_survey(cosmology, survey, bias=1.0)
        window = TopHatWindow(z_center=0.5, z_width=0.2)

        binned = kernel.apply_window(window)

        # apply_window uses normalize=True, so we need to compute expected with normalization
        expected_nz = window.convolve(kernel.nz, kernel.z, normalize=True)
        np.testing.assert_array_almost_equal(binned.nz, expected_nz)

    def test_apply_window_clears_cache(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test apply_window clears the kernel cache."""
        kernel = DensityKernel.from_survey(cosmology, survey, bias=1.0)
        window = TopHatWindow(z_center=0.5, z_width=0.2)

        binned = kernel.apply_window(window)

        assert binned._kernel is None

    def test_original_kernel_unchanged(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test apply_window doesn't modify original kernel."""
        kernel = DensityKernel.from_survey(cosmology, survey, bias=1.0)
        original_nz = kernel.nz.copy()
        window = TopHatWindow(z_center=0.5, z_width=0.2)

        _ = kernel.apply_window(window)

        np.testing.assert_array_equal(kernel.nz, original_nz)

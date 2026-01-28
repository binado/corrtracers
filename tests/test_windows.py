"""Tests for redshift window functions."""

from __future__ import annotations

import numpy as np
import pytest

from corrtracers.windows import GaussianWindow, TopHatWindow, WindowFunction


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
        """Test GaussianWindow peaks at z_center with value 1.0."""
        window = GaussianWindow(z_center=0.1, sigma=0.02)
        result = window(np.array([0.1]))
        assert result[0] == pytest.approx(1.0)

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
        expected = np.exp(-0.5)
        assert window(z_one_sigma)[0] == pytest.approx(expected)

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

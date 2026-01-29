"""Comprehensive tests for all Kernel implementations.

This module tests:
- WeakLensingKernel: window functions, ell prefactors, factory methods
- DensityPNGKernel: bphi parameter, universal relation, factory methods
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from corrtracers.cosmology import CAMBCosmology
from corrtracers.kernel import (
    SPHERICAL_COLLAPSE_THRESHOLD,
    DensityKernel,
    DensityPNGKernel,
    WeakLensingKernel,
)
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


class TestDensityPNGKernelBphi:
    """Test bphi parameter functionality."""

    def test_bphi_none_uses_universal_relation(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """When bphi=None, should compute from universal relation."""
        bias = 1.5
        p = 1.0
        f_NL = 10.0
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=bias, f_NL=f_NL, p=p, bphi=None
        )

        window = kernel.window_function()

        # Manually compute expected b_phi from universal relation
        expected_bphi = 2 * (bias - p) * SPHERICAL_COLLAPSE_THRESHOLD
        dn_dchi = kernel._normalized_dn_dchi(kernel.chi)
        expected_window = expected_bphi * f_NL * dn_dchi

        np.testing.assert_allclose(window, expected_window, rtol=1e-10)

    def test_bphi_scalar_bypasses_universal_relation(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """When bphi is provided as scalar, should use it directly."""
        bphi_value = 3.5
        f_NL = 10.0
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=f_NL, p=1.0, bphi=bphi_value
        )

        window = kernel.window_function()

        # Expected window using provided bphi
        dn_dchi = kernel._normalized_dn_dchi(kernel.chi)
        expected_window = bphi_value * f_NL * dn_dchi

        np.testing.assert_allclose(window, expected_window, rtol=1e-10)

    def test_bphi_array_with_matching_shape(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Array bphi with matching shape should work."""
        z = survey.z
        bphi_array = 2.0 + 0.5 * z  # Redshift-dependent

        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, bphi=bphi_array
        )

        np.testing.assert_array_equal(kernel.bphi, bphi_array)

    def test_bphi_array_wrong_shape_raises_error(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Array bphi with wrong shape should raise ValueError."""
        bphi_wrong = np.array([1.0, 2.0, 3.0])  # Wrong length

        with pytest.raises(ValueError, match="bphi array shape.*does not match"):
            DensityPNGKernel.from_survey(
                cosmology, survey, bias=1.5, f_NL=10.0, bphi=bphi_wrong
            )

    def test_bphi_zero(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test bphi=0.0 produces zero window function."""
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, bphi=0.0
        )

        window = kernel.window_function()

        np.testing.assert_allclose(window, 0.0, atol=1e-15)

    def test_negative_bphi(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test negative bphi values work (physically allowed)."""
        bphi_value = -2.5
        f_NL = 10.0
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=f_NL, bphi=bphi_value
        )

        window = kernel.window_function()

        # Expected window using provided bphi
        dn_dchi = kernel._normalized_dn_dchi(kernel.chi)
        expected_window = bphi_value * f_NL * dn_dchi

        np.testing.assert_allclose(window, expected_window, rtol=1e-10)
        # Verify it's actually negative
        assert np.all(window <= 0.0)

    def test_f_NL_zero_with_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test f_NL=0.0 with non-zero bphi produces zero window."""
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=0.0, bphi=3.5
        )

        window = kernel.window_function()

        np.testing.assert_allclose(window, 0.0, atol=1e-15)

    def test_bphi_interpolation_with_custom_chi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test bphi is properly interpolated when evaluating at custom chi."""
        z = survey.z
        bphi_array = 2.0 + 0.5 * z  # Redshift-dependent

        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, bphi=bphi_array
        )

        # Evaluate at different chi points
        chi_custom = kernel.chi[::10]  # Subsample
        window = kernel.window_function(chi_custom)

        # Window should have same length as custom chi
        assert window.shape == chi_custom.shape
        # Should be non-zero where there's signal
        assert np.any(window != 0.0)

    def test_bphi_scalar_broadcasts_to_array(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test scalar bphi is broadcast to match z array shape."""
        bphi_scalar = 2.5
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, bphi=bphi_scalar
        )

        # bphi should be converted to array matching z shape
        assert kernel.bphi.shape == kernel.z.shape
        np.testing.assert_array_equal(kernel.bphi, bphi_scalar * np.ones_like(kernel.z))


class TestDensityPNGKernelFromDensityKernel:
    """Test from_density_kernel factory method."""

    def test_copies_all_density_kernel_attributes(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should copy cosmology, z, nz, and bias from density kernel."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.8)

        png = DensityPNGKernel.from_density_kernel(density, f_NL=15.0, p=1.2)

        # Check that attributes match
        assert png.cosmology is density.cosmology
        np.testing.assert_array_equal(png.z, density.z)
        np.testing.assert_array_equal(png.nz, density.nz)
        np.testing.assert_array_equal(png.bias, density.bias)

    def test_sets_png_specific_parameters(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should set f_NL, p, and bphi correctly."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)

        png = DensityPNGKernel.from_density_kernel(density, f_NL=20.0, p=1.3, bphi=2.5)

        assert png.f_NL == 20.0
        assert png.p == 1.3
        np.testing.assert_array_equal(png.bphi, 2.5 * np.ones_like(png.z))

    def test_default_png_parameters(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should use default values for PNG parameters if not provided."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)

        png = DensityPNGKernel.from_density_kernel(density)

        assert png.f_NL == 0.0
        assert png.p == 1.0
        assert png.bphi is None

    def test_modification_independence(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Modifying PNG kernel should not affect original density kernel."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
        original_z = density.z.copy()
        original_nz = density.nz.copy()
        original_bias = density.bias.copy()

        png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0)

        # Verify the original kernel attributes are unchanged
        # Note: The arrays may or may not be the same objects due to np.asarray()
        # behavior, but the values should match
        np.testing.assert_array_equal(density.z, original_z)
        np.testing.assert_array_equal(density.nz, original_nz)
        np.testing.assert_array_equal(density.bias, original_bias)

        # PNG kernel should have same values
        np.testing.assert_array_equal(png.z, density.z)
        np.testing.assert_array_equal(png.nz, density.nz)
        np.testing.assert_array_equal(png.bias, density.bias)

    def test_with_redshift_dependent_bias(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test factory method with redshift-dependent bias."""
        z = survey.z
        bias_array = 1.0 + 0.5 * z  # Redshift-dependent bias

        density = DensityKernel.from_survey(cosmology, survey, bias=bias_array)
        png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0, p=1.0)

        # Should preserve the redshift-dependent bias
        np.testing.assert_array_equal(png.bias, bias_array)

    def test_with_bphi_array(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test factory method with array bphi."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
        bphi_array = 2.0 + 0.3 * survey.z

        png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0, bphi=bphi_array)

        np.testing.assert_array_equal(png.bphi, bphi_array)

    def test_window_function_consistency(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test that window function works correctly after factory creation."""
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)
        png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0, p=1.0)

        # Should be able to compute window function
        window = png.window_function()

        # Should have correct shape
        assert window.shape == png.chi.shape

        # Should be non-zero where there's signal
        assert np.any(window != 0.0)


class TestDensityPNGKernelIntegration:
    """Integration tests combining multiple features."""

    def test_apply_window_preserves_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test that apply_window preserves bphi parameter."""
        from corrtracers.windows import TopHatWindow

        bphi_value = 2.5
        kernel = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=10.0, p=1.3, bphi=bphi_value
        )

        window = TopHatWindow(z_center=0.5, z_width=0.2)
        binned = kernel.apply_window(window)

        # Should preserve PNG parameters
        assert isinstance(binned, DensityPNGKernel)
        assert binned.f_NL == kernel.f_NL
        assert binned.p == kernel.p

        # Should preserve bphi
        if kernel.bphi is not None:
            np.testing.assert_array_equal(binned.bphi, kernel.bphi)

    def test_equivalence_universal_relation_vs_explicit_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test universal relation gives same result as explicit bphi."""
        bias = 1.5
        p = 1.0
        f_NL = 10.0

        # Create with universal relation
        kernel_universal = DensityPNGKernel.from_survey(
            cosmology, survey, bias=bias, f_NL=f_NL, p=p, bphi=None
        )

        # Create with explicit bphi matching universal relation
        bphi_explicit = 2 * (bias - p) * SPHERICAL_COLLAPSE_THRESHOLD
        kernel_explicit = DensityPNGKernel.from_survey(
            cosmology, survey, bias=bias, f_NL=f_NL, p=p, bphi=bphi_explicit
        )

        # Window functions should be identical
        window_universal = kernel_universal.window_function()
        window_explicit = kernel_explicit.window_function()

        np.testing.assert_allclose(window_universal, window_explicit, rtol=1e-10)

    def test_from_density_kernel_then_apply_window(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test combining factory method with apply_window."""
        from corrtracers.windows import GaussianWindow

        # Create density kernel
        density = DensityKernel.from_survey(cosmology, survey, bias=1.5)

        # Create PNG kernel from it
        png = DensityPNGKernel.from_density_kernel(density, f_NL=10.0, bphi=2.5)

        # Apply window
        window = GaussianWindow(z_center=0.5, sigma=0.1)
        binned = png.apply_window(window)

        # Should work and preserve parameters
        assert isinstance(binned, DensityPNGKernel)
        assert binned.f_NL == 10.0
        assert binned.p == 1.0  # Default value

    def test_different_bphi_produces_different_windows(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test different bphi values produce different window functions."""
        f_NL = 10.0

        kernel1 = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=f_NL, bphi=2.0
        )
        kernel2 = DensityPNGKernel.from_survey(
            cosmology, survey, bias=1.5, f_NL=f_NL, bphi=3.0
        )

        window1 = kernel1.window_function()
        window2 = kernel2.window_function()

        # Windows should be different
        assert not np.allclose(window1, window2)

        # Ratio should be constant and equal to bphi ratio
        ratio = window2 / (window1 + 1e-30)  # Avoid division by zero
        expected_ratio = 3.0 / 2.0

        # Where signal exists, ratio should match
        mask = np.abs(window1) > 1e-10
        np.testing.assert_allclose(ratio[mask], expected_ratio, rtol=1e-10)

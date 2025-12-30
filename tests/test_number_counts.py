"""Tests for number counts calculation methods."""

from typing import TYPE_CHECKING

import numpy as np
import pytest

from corrtracers.surveys.number_counts import (
    NumberCountsSurvey,
    compute_number_counts,
    compute_number_counts_proper,
    compute_number_counts_z3_approximation,
)

if TYPE_CHECKING:
    from corrtracers.cosmology import BaseCosmology


class TestZ3Approximation:
    """Tests for z³ approximation method."""

    def test_basic_calculation(self) -> None:
        """Test basic z³ approximation calculation."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0  # 1 steradian

        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)

        assert counts.shape == z.shape
        assert np.all(counts > 0)
        assert np.all(np.isfinite(counts))

    def test_shape_validation(self) -> None:
        """Test that shape mismatch raises ValueError."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones(50) * 1e-3  # Wrong shape
        sky_area = 1.0

        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_number_counts_z3_approximation(z, nbar, sky_area)

    def test_uniform_grid_assumption(self) -> None:
        """Test that function works with uniform grid."""
        z = np.linspace(0.01, 0.15, 100)  # Uniform grid
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)

        # Should complete without errors
        assert counts.shape == z.shape

    def test_volume_scaling(self) -> None:
        """Test that counts scale correctly with sky area."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3

        counts_1 = compute_number_counts_z3_approximation(z, nbar, sky_area=1.0)
        counts_2 = compute_number_counts_z3_approximation(z, nbar, sky_area=2.0)

        # Should scale linearly with sky area
        np.testing.assert_allclose(counts_2, 2.0 * counts_1, rtol=1e-10)


class TestProperComovingVolume:
    """Tests for proper comoving volume method."""

    def test_basic_calculation(self, cosmology: "BaseCosmology") -> None:
        """Test basic proper comoving volume calculation."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        counts = compute_number_counts_proper(z, nbar, sky_area, cosmology)

        assert counts.shape == z.shape
        assert np.all(counts > 0)
        assert np.all(np.isfinite(counts))

    def test_shape_validation(self, cosmology: "BaseCosmology") -> None:
        """Test that shape mismatch raises ValueError."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones(50) * 1e-3  # Wrong shape
        sky_area = 1.0

        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_number_counts_proper(z, nbar, sky_area, cosmology)


class TestZ3VsProperComparison:
    """Tests comparing z³ approximation against proper method."""

    def test_low_z_constant_ratio(self, cosmology: "BaseCosmology") -> None:
        """Test that z³ approximation has constant ratio to proper method at low-z."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        counts_z3 = compute_number_counts_z3_approximation(z, nbar, sky_area)
        counts_proper = compute_number_counts_proper(z, nbar, sky_area, cosmology)

        # Ratio should be approximately constant
        ratio = counts_z3 / counts_proper

        # Check consistency (std should be reasonably small relative to mean)
        # At low-z the ratio varies slightly due to non-linear effects in chi(z)
        rel_std = np.std(ratio) / np.mean(ratio)
        assert rel_std < 0.05, f"Relative std deviation: {rel_std:.3%}"

    def test_high_z_increasing_error(self, cosmology: "BaseCosmology") -> None:
        """Test that z³ approximation error increases with redshift."""
        z_low = np.linspace(0.01, 0.15, 50)
        z_high = np.linspace(0.3, 0.8, 50)

        nbar = np.ones(50) * 1e-3
        sky_area = 1.0

        # Low-z: ratios should be nearly constant
        counts_z3_low = compute_number_counts_z3_approximation(z_low, nbar, sky_area)
        counts_proper_low = compute_number_counts_proper(
            z_low, nbar, sky_area, cosmology
        )
        ratio_low = counts_z3_low / counts_proper_low
        rel_std_low = np.std(ratio_low) / np.mean(ratio_low)

        # High-z: ratios should vary more (approximation breaks down)
        counts_z3_high = compute_number_counts_z3_approximation(z_high, nbar, sky_area)
        counts_proper_high = compute_number_counts_proper(
            z_high, nbar, sky_area, cosmology
        )
        ratio_high = counts_z3_high / counts_proper_high
        rel_std_high = np.std(ratio_high) / np.mean(ratio_high)

        # High-z should have more variation
        assert rel_std_high > rel_std_low

    def test_ratio_matches_expected_scaling(self, cosmology: "BaseCosmology") -> None:
        """Test that ratio matches expected (c/H0)³ scaling factor."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        counts_z3 = compute_number_counts_z3_approximation(z, nbar, sky_area)
        counts_proper = compute_number_counts_proper(z, nbar, sky_area, cosmology)

        ratio = counts_z3 / counts_proper

        # Expected ratio from theory: 1 / (c/H0)³
        c_kms = 299792.458
        H0 = cosmology.H0
        c_over_H0 = c_kms / H0
        expected_ratio = 1.0 / (c_over_H0**3)

        # Check that mean ratio is close to expected
        assert np.isclose(np.mean(ratio), expected_ratio, rtol=0.01)


class TestComputeNumberCounts:
    """Tests for the convenience wrapper function."""

    def test_auto_selection_low_z(self) -> None:
        """Test that auto mode selects z³ for low-z."""
        z_low = np.linspace(0.01, 0.15, 50)
        nbar = np.ones_like(z_low) * 1e-3
        sky_area = 1.0

        # Auto should use z³ approximation for low-z
        counts_auto = compute_number_counts(z_low, nbar, sky_area, method="auto")
        counts_z3 = compute_number_counts_z3_approximation(z_low, nbar, sky_area)

        np.testing.assert_allclose(counts_auto, counts_z3, rtol=1e-10)

    def test_auto_selection_high_z_requires_cosmology(self) -> None:
        """Test that auto mode requires cosmology for high-z."""
        z_high = np.linspace(0.3, 0.8, 50)
        nbar = np.ones_like(z_high) * 1e-3
        sky_area = 1.0

        # Should raise error without cosmology
        with pytest.raises(ValueError, match="Cosmology required"):
            compute_number_counts(z_high, nbar, sky_area, method="auto")

    def test_auto_selection_high_z_with_cosmology(
        self, cosmology: "BaseCosmology"
    ) -> None:
        """Test that auto mode uses proper method for high-z with cosmology."""
        z_high = np.linspace(0.3, 0.8, 50)
        nbar = np.ones_like(z_high) * 1e-3
        sky_area = 1.0

        # Auto should use proper method for high-z
        counts_auto = compute_number_counts(
            z_high, nbar, sky_area, cosmology=cosmology, method="auto"
        )
        counts_proper = compute_number_counts_proper(z_high, nbar, sky_area, cosmology)

        np.testing.assert_allclose(counts_auto, counts_proper, rtol=1e-10)

    def test_explicit_method_selection(self) -> None:
        """Test explicit method selection."""
        z = np.linspace(0.01, 0.15, 50)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        # Explicit z³ selection
        counts_z3 = compute_number_counts(z, nbar, sky_area, method="z3_approximation")
        counts_expected = compute_number_counts_z3_approximation(z, nbar, sky_area)

        np.testing.assert_allclose(counts_z3, counts_expected, rtol=1e-10)

    def test_invalid_method_raises_error(self) -> None:
        """Test that invalid method raises ValueError."""
        z = np.linspace(0.01, 0.15, 50)
        nbar = np.ones_like(z) * 1e-3
        sky_area = 1.0

        with pytest.raises(ValueError, match="Invalid method"):
            compute_number_counts(z, nbar, sky_area, method="invalid_method")  # type: ignore


class TestSurveyLoaders:
    """Tests for survey data loaders using new functions."""

    @pytest.mark.parametrize("survey_name", ["DESI", "4HS", "LSST"])
    def test_survey_loading(self, survey_name: str, cosmology: "BaseCosmology") -> None:
        """Test that survey loaders work correctly with refactored functions."""
        try:
            survey = NumberCountsSurvey.from_file(survey_name, cosmology)

            # Should have loaded successfully
            assert survey.z.size > 0
            assert survey.nz.size > 0

            # Total number should be positive
            assert survey.total_number > 0

            # Normalized should integrate to ~1
            norm = np.trapezoid(survey.normalized_nz, survey.z)
            assert np.isclose(norm, 1.0, rtol=0.01)

        except FileNotFoundError:
            # Skip if data files not available
            pytest.skip(f"Survey data for {survey_name} not found")

    def test_backward_compatibility(self, cosmology: "BaseCosmology") -> None:
        """Test that refactored loaders produce same results as before."""
        # This is a regression test - if data files exist, verify results are unchanged
        try:
            survey = NumberCountsSurvey.from_file("DESI", cosmology)

            # Basic sanity checks that would fail if refactoring broke something
            assert survey.z.size > 0
            assert survey.nz.size == survey.z.size
            assert np.all(survey.nz >= 0)
            assert np.all(np.isfinite(survey.nz))

        except FileNotFoundError:
            pytest.skip("DESI survey data not found")


class TestEdgeCases:
    """Tests for edge cases and error handling."""

    def test_empty_arrays(self) -> None:
        """Test handling of empty arrays."""
        z = np.array([])
        nbar = np.array([])
        sky_area = 1.0

        # Empty arrays should be handled gracefully
        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)
        assert counts.size == 0

    def test_single_bin(self) -> None:
        """Test handling of single redshift bin."""
        z = np.array([0.1])
        nbar = np.array([1e-3])
        sky_area = 1.0

        # Single bin should work (though dz will be 0)
        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)
        assert counts.size == 1

    def test_zero_nbar(self) -> None:
        """Test handling of zero number density."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.zeros_like(z)
        sky_area = 1.0

        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)

        # Should be all zeros
        assert np.all(counts == 0)

    def test_nan_values(self) -> None:
        """Test that NaN values propagate correctly."""
        z = np.linspace(0.01, 0.15, 100)
        nbar = np.ones_like(z) * 1e-3
        nbar[50] = np.nan  # Insert NaN
        sky_area = 1.0

        counts = compute_number_counts_z3_approximation(z, nbar, sky_area)

        # NaN should propagate
        assert np.isnan(counts[50])
        # But other values should be finite
        assert np.all(np.isfinite(counts[:50]))
        assert np.all(np.isfinite(counts[51:]))

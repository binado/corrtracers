"""Tests for redshift window functions."""

from __future__ import annotations

import numpy as np
import pytest

from corrtracers.kernel import DensityKernel, DensityPNGKernel, PeculiarVelocityKernel
from corrtracers.windows import (
    GaussianWindow,
    TopHatWindow,
    WindowFunction,
    get_distribution_bins,
)
from tests._helpers import make_bias, make_fnl


def test_tophat_window_support_includes_exact_boundaries() -> None:
    window = TopHatWindow(z_center=0.1, z_width=0.1)
    z = np.array([0.049, 0.05, 0.10, 0.15, 0.151])

    np.testing.assert_array_equal(window(z), np.array([0.0, 1.0, 1.0, 1.0, 0.0]))
    assert window.name == "TopHat(z=[0.050, 0.150])"


def test_gaussian_window_is_symmetric_and_normalized() -> None:
    window = GaussianWindow(z_center=0.1, sigma=0.02)
    z = np.linspace(0.0, 0.2, 20001)

    np.testing.assert_allclose(window(np.array([0.08])), window(np.array([0.12])))
    assert np.trapezoid(window(z), z) == pytest.approx(1.0, rel=1e-4)


def test_window_function_interface_handles_scalar_and_array_inputs() -> None:
    with pytest.raises(TypeError):
        WindowFunction(z_center=0.1)  # type: ignore

    tophat = TopHatWindow(z_center=0.1, z_width=0.05)
    gaussian = GaussianWindow(z_center=0.1, sigma=0.02)
    z = np.linspace(0.0, 0.2, 9)

    assert callable(tophat)
    assert callable(gaussian)
    assert tophat(np.array(0.1)).shape == ()
    np.testing.assert_array_equal(tophat(z).shape, z.shape)
    np.testing.assert_array_equal(gaussian(z).shape, z.shape)


def test_apply_window_multiplies_nz_and_leaves_original_kernel_unchanged(
    survey,
) -> None:
    kernel = DensityKernel.from_survey(survey, bias=make_bias(value=1.0))
    original_nz = kernel.nz.copy()
    window = TopHatWindow(z_center=0.5, z_width=0.2)

    binned = kernel.apply_window(window)

    np.testing.assert_allclose(binned.nz, kernel.nz * window(kernel.z))
    np.testing.assert_allclose(kernel.nz, original_nz)
    assert binned.bias is kernel.bias
    assert binned is not kernel


def test_apply_window_preserves_png_and_velocity_kernel_parameters(survey) -> None:
    png_kernel = DensityPNGKernel.from_survey(
        survey,
        bias=make_bias(),
        f_NL=make_fnl(),
        p=1.6,
    )
    png_windowed = png_kernel.apply_window(GaussianWindow(z_center=0.5, sigma=0.1))
    velocity_kernel = PeculiarVelocityKernel.from_survey(survey)
    velocity_windowed = velocity_kernel.apply_window(
        TopHatWindow(z_center=0.5, z_width=0.2)
    )

    assert isinstance(png_windowed, DensityPNGKernel)
    assert png_windowed.f_NL is png_kernel.f_NL
    assert png_windowed.bias is png_kernel.bias
    assert png_windowed.p == png_kernel.p
    assert isinstance(velocity_windowed, PeculiarVelocityKernel)
    np.testing.assert_allclose(
        velocity_windowed.nz,
        velocity_kernel.nz * TopHatWindow(z_center=0.5, z_width=0.2)(velocity_kernel.z),
    )


# ---------------------------------------------------------------------------
# get_distribution_bins
# ---------------------------------------------------------------------------


def test_get_distribution_bins_uniform_pdf_gives_evenly_spaced_edges() -> None:
    z = np.linspace(0.0, 3.0, 10_000)
    pdf = np.ones_like(z)
    edges = get_distribution_bins(z, pdf, n_bins=5)

    np.testing.assert_allclose(edges, np.linspace(0.0, 3.0, 6), atol=1e-3)


def test_get_distribution_bins_returns_correct_shape_and_bounds() -> None:
    z = np.linspace(0.0, 2.0, 500)
    pdf = np.exp(-z)
    n_bins = 4
    edges = get_distribution_bins(z, pdf, n_bins=n_bins)

    assert edges.shape == (n_bins + 1,)
    assert edges[0] == pytest.approx(0.0)
    assert edges[-1] == pytest.approx(2.0)
    assert np.all(np.diff(edges) > 0), "edges must be strictly increasing"


def test_get_distribution_bins_equal_mass_property() -> None:
    """Each bin should contain the same fraction 1/n_bins of the total probability."""
    z = np.linspace(0.0, 3.0, 10_000)
    pdf = np.exp(-z)  # exponential — non-uniform mass distribution
    n_bins = 5
    edges = get_distribution_bins(z, pdf, n_bins=n_bins)

    total = np.trapezoid(pdf, z)
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (z >= lo) & (z <= hi)
        bin_mass = np.trapezoid(pdf[mask], z[mask])
        assert bin_mass / total == pytest.approx(1.0 / n_bins, rel=1e-2)


def test_get_distribution_bins_unnormalized_pdf_gives_same_result() -> None:
    """Scaling the PDF by a constant should not change the bin edges."""
    z = np.linspace(0.0, 2.0, 1000)
    pdf = 1.0 + np.sin(z)
    edges_1 = get_distribution_bins(z, pdf, n_bins=3)
    edges_100 = get_distribution_bins(z, 100.0 * pdf, n_bins=3)

    np.testing.assert_allclose(edges_1, edges_100)


def test_get_distribution_bins_raises_on_invalid_n_bins() -> None:
    z = np.linspace(0.0, 1.0, 100)
    pdf = np.ones_like(z)

    with pytest.raises(ValueError, match="n_bins must be positive"):
        get_distribution_bins(z, pdf, n_bins=0)


def test_get_distribution_bins_raises_on_invalid_z_range() -> None:
    z = np.linspace(0.0, 1.0, 100)
    pdf = np.ones_like(z)

    with pytest.raises(ValueError, match="z_min must be smaller than z_max"):
        get_distribution_bins(z, pdf, n_bins=2, z_min=0.5, z_max=0.5)


def test_get_distribution_bins_raises_on_zero_integral_pdf() -> None:
    z = np.linspace(0.0, 1.0, 100)
    pdf = np.zeros_like(z)

    with pytest.raises(ValueError, match="zero-integral PDF"):
        get_distribution_bins(z, pdf, n_bins=2)

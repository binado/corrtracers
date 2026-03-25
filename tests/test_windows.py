"""Tests for redshift window functions."""

from __future__ import annotations

import numpy as np
import pytest

from corrtracers.kernel import DensityKernel, DensityPNGKernel, PeculiarVelocityKernel
from corrtracers.windows import GaussianWindow, TopHatWindow, WindowFunction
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

"""Comprehensive tests for all Kernel implementations.

This module tests:
- WeakLensingKernel: window functions, ell prefactors, factory methods
- DensityPNGKernel: bphi parameter, universal relation, factory methods
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest

from corrtracers.cosmology import CAMBCosmology, TransferFunction
from corrtracers.kernel import (
    SPHERICAL_COLLAPSE_THRESHOLD,
    DensityKernel,
    DensityPNGKernel,
    PeculiarVelocityKernel,
    WeakLensingKernel,
)
from corrtracers.observables import WeakLensing
from corrtracers.params import Parameter
from corrtracers.surveys import NumberCountsSurvey
from tests._helpers import make_bias, make_bphi, make_fnl


class TestWeakLensingKernel:
    """Tests for WeakLensingKernel class."""

    def test_ell_prefactor(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test that ell prefactor computes sqrt((ell+2)!/(ell-2)!)."""
        ells = np.array([2, 3, 10, 100])
        kernel_prefactor = np.sqrt((ells + 2) * (ells + 1) * ells * (ells - 1))

        kernel = WeakLensingKernel.from_survey(survey)
        computed_prefactor = kernel.ell_prefactor(ells)

        np.testing.assert_allclose(computed_prefactor, -kernel_prefactor)

    def test_window_function_shape(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that window function has correct shape."""
        kernel = WeakLensingKernel.from_survey(survey)
        chi = cosmology.comoving_radial_distance(survey.z)
        window = kernel.window_function(cosmology, chi)

        assert window.shape == chi.shape

    def test_window_function_positivity(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that window function is non-negative for chi < chi_star."""
        kernel = WeakLensingKernel.from_survey(survey)
        chi = cosmology.comoving_radial_distance(survey.z)
        window = kernel.window_function(cosmology, chi)

        # Window should be >= 0 everywhere
        assert np.all(window >= 0)

    def test_window_function_zero_at_chi_star(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that lensing efficiency goes to zero at chi_star."""
        kernel = WeakLensingKernel.from_survey(survey)

        # At chi = chi_star, the lensing efficiency (chi_star - chi)/(chi_star * chi) = 0
        chi_star = cosmology.comoving_radial_distance(kernel.z_star)
        chi_near_star = np.array([chi_star * 0.999, chi_star])
        window = kernel.window_function(cosmology, chi_near_star)

        # Window at chi_star should be effectively zero (or very small)
        assert window[-1] < 1e-10

    def test_from_survey_constructor(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test that from_survey class method works correctly."""
        kernel = WeakLensingKernel.from_survey(survey)

        assert kernel.z_star == survey.z[-1]
        assert cosmology.comoving_radial_distance(kernel.z_star) > 0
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
        weak_lensing = WeakLensing(survey)

        assert len(weak_lensing.kernels) == 1
        assert isinstance(weak_lensing.kernels[0], WeakLensingKernel)

    def test_shape_noise_default(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test default shape noise value."""
        weak_lensing = WeakLensing(survey)
        assert weak_lensing.shape_noise == 0.3

    def test_shape_noise_custom(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
    ):
        """Test custom shape noise value."""
        weak_lensing = WeakLensing(survey, shape_noise=0.26)
        assert weak_lensing.shape_noise == 0.26

    def test_noise_spectrum_shape(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
        ells: npt.NDArray,
    ):
        """Test that noise spectrum has correct shape."""
        weak_lensing = WeakLensing(survey)
        noise = weak_lensing.noise_spectrum(ells, cosmology)

        assert noise.shape == ells.shape

    def test_noise_spectrum_value(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
        ells: npt.NDArray,
    ):
        """Test noise spectrum value matches sigma_e^2 / n_angular."""
        shape_noise = 0.3
        weak_lensing = WeakLensing(survey, shape_noise=shape_noise)
        noise = weak_lensing.noise_spectrum(ells, cosmology)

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
        weak_lensing = WeakLensing(survey)
        kernel = weak_lensing.weak_lensing_kernel

        assert isinstance(kernel, WeakLensingKernel)


class TestTransferKPrefactor:
    def test_default_transfer_k_prefactor_is_unity(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        kernel = DensityKernel.from_survey(survey, bias=_bias())
        k = np.array([1e-3, 1e-2, 1e-1])

        np.testing.assert_allclose(kernel.transfer_k_prefactor(k), np.ones_like(k))

    def test_peculiar_velocity_transfer_k_prefactor_is_inverse_k(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        kernel = PeculiarVelocityKernel.from_survey(survey)
        k = np.array([1e-3, 1e-2, 1e-1])

        np.testing.assert_allclose(kernel.transfer_k_prefactor(k), 1.0 / k)

    def test_peculiar_velocity_transfer_function_type_is_newtonian_cdm_velocity(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        kernel = PeculiarVelocityKernel.from_survey(survey)
        assert kernel.transfer_function_type is TransferFunction.NEWTONIAN_CDM_VELOCITY

    def test_peculiar_velocity_transfer_function_includes_inverse_k(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        kernel = PeculiarVelocityKernel.from_survey(survey)
        k = np.array([1e-3, 1e-2, 1e-1])
        z = np.array([0.2, 0.5, 1.0])

        expected = (
            cosmology.transfer_function(k, z, TransferFunction.NEWTONIAN_CDM_VELOCITY)
            / k
        )
        np.testing.assert_allclose(kernel.transfer_function(cosmology, k, z), expected)

    def test_peculiar_velocity_window_does_not_call_growth_rate(
        self,
        cosmology: CAMBCosmology,
        survey: NumberCountsSurvey,
        monkeypatch: pytest.MonkeyPatch,
    ):
        kernel = PeculiarVelocityKernel.from_survey(survey)
        chi = cosmology.comoving_radial_distance(survey.z[:8])

        def _raise_if_called(z: npt.ArrayLike) -> npt.NDArray:
            raise AssertionError(
                "growth_rate should not be used by PeculiarVelocityKernel"
            )

        monkeypatch.setattr(cosmology, "growth_rate", _raise_if_called)

        window = kernel.window_function(cosmology, chi)
        assert window.shape == chi.shape
        assert np.all(np.isfinite(window))


def _bias(value: float = 1.5) -> Parameter:
    return make_bias(value=value)


def _fnl(value: float = 10.0) -> Parameter:
    return make_fnl(value=value)


def _bphi(value: float = 2.5) -> Parameter:
    return make_bphi(value=value)


class TestDensityPNGKernelBphi:
    """Test bphi parameter functionality."""

    def test_bphi_none_uses_universal_relation(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """When bphi=None, amplitude should use universal relation."""
        bias_val = 1.5
        p = 1.0
        f_NL_val = 10.0
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(bias_val), f_NL=_fnl(f_NL_val), p=p, bphi=None
        )

        expected_bphi = 2 * (bias_val - p) * SPHERICAL_COLLAPSE_THRESHOLD
        assert kernel.amplitude() == pytest.approx(expected_bphi * f_NL_val)

    def test_bphi_parameter_bypasses_universal_relation(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """When bphi is provided, amplitude should use it directly."""
        bphi_val = 3.5
        f_NL_val = 10.0
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(f_NL_val), p=1.0, bphi=_bphi(bphi_val)
        )

        assert kernel.amplitude() == pytest.approx(bphi_val * f_NL_val)

    def test_bphi_zero(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test bphi=0.0 produces zero amplitude."""
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(), bphi=_bphi(0.0)
        )

        assert kernel.amplitude() == pytest.approx(0.0)

    def test_negative_bphi(self, cosmology: CAMBCosmology, survey: NumberCountsSurvey):
        """Test negative bphi values work (physically allowed) in amplitude."""
        bphi_val = -2.5
        f_NL_val = 10.0
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(f_NL_val), bphi=_bphi(bphi_val)
        )

        assert kernel.amplitude() == pytest.approx(bphi_val * f_NL_val)
        assert kernel.amplitude() < 0.0

    def test_f_NL_zero_with_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test f_NL=0.0 with non-zero bphi produces zero amplitude."""
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(0.0), bphi=_bphi(3.5)
        )

        assert kernel.amplitude() == pytest.approx(0.0)

    def test_bphi_parameter_with_custom_chi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Parameter bphi should evaluate correctly on custom chi arrays."""
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(), bphi=_bphi()
        )

        chi_custom = cosmology.comoving_radial_distance(kernel.z)[::10]
        window = kernel.window_function(cosmology, chi_custom)
        expected_window = kernel._normalized_dn_dchi(cosmology, chi_custom)

        assert window.shape == chi_custom.shape
        np.testing.assert_allclose(window, expected_window, rtol=1e-10)

    def test_bphi_parameter_value_is_stored(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Parameter bphi should store the Parameter object."""
        bphi_param = _bphi(2.5)
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(), bphi=bphi_param
        )

        assert kernel.bphi is not None
        assert kernel.bphi.name == "bphi"
        assert kernel.bphi.value == pytest.approx(2.5)

    def test_bphi_parameter_with_custom_name(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Parameter bphi with custom name should be stored and accessible."""
        bphi_param = Parameter(
            name="bphi_g1",
            value=3.5,
            parameter_type="bias",
            latex_label=r"$b_{\phi,1}$",
        )
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(), p=1.0, bphi=bphi_param
        )

        assert kernel.bphi is not None
        assert kernel.bphi.name == "bphi_g1"
        assert kernel.bphi.value == pytest.approx(3.5)


class TestDensityPNGKernelFromDensityKernel:
    """Test from_density_kernel factory method."""

    def test_copies_all_density_kernel_attributes(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should copy z, nz, and bias Parameter from density kernel."""
        density = DensityKernel.from_survey(survey, bias=_bias(1.8))

        png = DensityPNGKernel.from_density_kernel(density, f_NL=_fnl(15.0), p=1.2)

        np.testing.assert_array_equal(png.z, density.z)
        np.testing.assert_array_equal(png.nz, density.nz)
        assert png.bias is density.bias

    def test_sets_png_specific_parameters(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should set f_NL, p, and bphi correctly."""
        density = DensityKernel.from_survey(survey, bias=_bias())

        png = DensityPNGKernel.from_density_kernel(
            density, f_NL=_fnl(20.0), p=1.3, bphi=_bphi(2.5)
        )

        assert png.f_NL.value == 20.0
        assert png.p == 1.3
        assert png.bphi is not None
        assert png.bphi.value == pytest.approx(2.5)

    def test_default_png_parameters(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Should use provided f_NL and default p/bphi."""
        density = DensityKernel.from_survey(survey, bias=_bias())

        png = DensityPNGKernel.from_density_kernel(density, f_NL=_fnl(0.0))

        assert png.f_NL.value == 0.0
        assert png.p == 1.0
        assert png.bphi is None

    def test_values_match_after_creation(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """PNG kernel created from density kernel should have matching z/nz/bias."""
        density = DensityKernel.from_survey(survey, bias=_bias())

        png = DensityPNGKernel.from_density_kernel(density, f_NL=_fnl())

        np.testing.assert_array_equal(png.z, density.z)
        np.testing.assert_array_equal(png.nz, density.nz)
        assert png.bias is density.bias

    def test_redshift_dependent_bias_is_rejected(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Array-valued bias is not accepted (TypeError expected)."""
        z = survey.z
        bias_array = 1.0 + 0.5 * z

        with pytest.raises(TypeError):
            DensityKernel.from_survey(survey, bias=bias_array)  # type: ignore[arg-type]

    def test_window_function_consistency(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test that window function works correctly after factory creation."""
        density = DensityKernel.from_survey(survey, bias=_bias())
        png = DensityPNGKernel.from_density_kernel(density, f_NL=_fnl(), p=1.0)

        chi = cosmology.comoving_radial_distance(png.z)
        window = png.window_function(cosmology, chi)

        assert window.shape == chi.shape
        assert np.any(window != 0.0)


class TestDensityPNGKernelIntegration:
    """Integration tests combining multiple features."""

    def test_apply_window_preserves_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test that apply_window preserves bphi Parameter."""
        from corrtracers.windows import TopHatWindow

        bphi_param = _bphi(2.5)
        kernel = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(), p=1.3, bphi=bphi_param
        )

        window = TopHatWindow(z_center=0.5, z_width=0.2)
        binned = kernel.apply_window(window)

        assert isinstance(binned, DensityPNGKernel)
        assert binned.f_NL is kernel.f_NL
        assert binned.p == kernel.p
        if kernel.bphi is not None:
            assert binned.bphi is kernel.bphi

    def test_equivalence_universal_relation_vs_explicit_bphi(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test universal relation gives same amplitude as explicit bphi Parameter."""
        bias_val = 1.5
        p = 1.0
        f_NL_val = 10.0

        kernel_universal = DensityPNGKernel.from_survey(
            survey, bias=_bias(bias_val), f_NL=_fnl(f_NL_val), p=p, bphi=None
        )

        bphi_explicit = 2 * (bias_val - p) * SPHERICAL_COLLAPSE_THRESHOLD
        kernel_explicit = DensityPNGKernel.from_survey(
            survey,
            bias=_bias(bias_val),
            f_NL=_fnl(f_NL_val),
            p=p,
            bphi=_bphi(bphi_explicit),
        )

        assert kernel_universal.amplitude() == pytest.approx(
            kernel_explicit.amplitude()
        )

    def test_from_density_kernel_then_apply_window(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test combining factory method with apply_window."""
        from corrtracers.windows import GaussianWindow

        density = DensityKernel.from_survey(survey, bias=_bias())
        png = DensityPNGKernel.from_density_kernel(density, f_NL=_fnl(), bphi=_bphi())

        window = GaussianWindow(z_center=0.5, sigma=0.1)
        binned = png.apply_window(window)

        assert isinstance(binned, DensityPNGKernel)
        assert binned.f_NL.value == pytest.approx(10.0)
        assert binned.p == 1.0

    def test_different_bphi_produces_different_amplitudes(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        """Test different bphi Parameter values produce different amplitudes."""
        f_NL_val = 10.0

        kernel1 = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(f_NL_val), bphi=_bphi(2.0)
        )
        kernel2 = DensityPNGKernel.from_survey(
            survey, bias=_bias(), f_NL=_fnl(f_NL_val), bphi=_bphi(3.0)
        )

        assert kernel2.amplitude() == pytest.approx(1.5 * kernel1.amplitude())


class TestKernelAmplitudeGradients:
    def test_density_amplitude_and_gradient(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        bias = _bias(1.7)
        kernel = DensityKernel.from_survey(survey, bias=bias)
        assert kernel.amplitude() == pytest.approx(1.7)
        assert kernel.amplitude_gradient(bias) == pytest.approx(1.0)

    def test_png_universal_amplitude_gradients(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        bias = _bias(1.8)
        fnl = _fnl(12.0)
        kernel = DensityPNGKernel.from_survey(survey, bias=bias, f_NL=fnl, p=1.0)

        expected_bphi = 2 * (bias.value - 1.0) * SPHERICAL_COLLAPSE_THRESHOLD
        assert kernel.amplitude_gradient(fnl) == pytest.approx(expected_bphi)
        assert kernel.amplitude_gradient(bias) == pytest.approx(
            2 * SPHERICAL_COLLAPSE_THRESHOLD * fnl.value
        )

    def test_png_explicit_bphi_amplitude_gradients(
        self, cosmology: CAMBCosmology, survey: NumberCountsSurvey
    ):
        bias = _bias(1.2)
        fnl = _fnl(8.0)
        bphi = _bphi(2.5)
        kernel = DensityPNGKernel.from_survey(
            survey, bias=bias, f_NL=fnl, p=1.0, bphi=bphi
        )

        assert kernel.amplitude_gradient(fnl) == pytest.approx(bphi.value)
        assert kernel.amplitude_gradient(bphi) == pytest.approx(fnl.value)
        assert kernel.amplitude_gradient(bias) == pytest.approx(0.0)

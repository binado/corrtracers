"""Tests for Fisher matrix computation."""

import numpy as np
import pytest

from corrtracers.fisher import (
    FisherResult,
    compute_fisher_analysis,
    compute_fisher_matrix,
    fisher_matrix,
)
from corrtracers.params import CosmologyParams, ParameterList


class TestComputeFisherMatrix:
    """Tests for compute_fisher_matrix."""

    def test_fisher_matrix_symmetry(self):
        """Fisher matrix should be symmetric."""
        n_ell = 100
        n_obs = 3
        n_params = 4

        ells = np.arange(2, n_ell + 2)

        # Create random positive definite C_ell matrix
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.1 * np.eye(n_obs)

        # Create random derivatives and symmetrize
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)

        # Check symmetry
        np.testing.assert_allclose(fisher, fisher.T, rtol=1e-10)

    def test_fisher_matrix_positive_semidefinite(self):
        """Fisher matrix should be positive semi-definite."""
        n_ell = 50
        n_obs = 2
        n_params = 3

        ells = np.arange(2, n_ell + 2)

        # Create positive definite C_ell matrix
        rng = np.random.default_rng(123)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # Create random symmetric derivatives
        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)

        # Check positive semi-definite (all eigenvalues >= 0)
        eigenvalues = np.linalg.eigvalsh(fisher)
        assert np.all(eigenvalues >= -1e-10), (
            f"Negative eigenvalue found: {eigenvalues.min()}"
        )

    def test_fisher_single_parameter(self):
        """Test with single parameter (simplest case)."""
        n_ell = 20
        n_obs = 2

        ells = np.arange(2, n_ell + 2)

        # Simple diagonal C_ell
        cl_matrix = np.zeros((n_ell, n_obs, n_obs))
        for l_idx in range(n_ell):
            cl_matrix[l_idx] = np.eye(n_obs)

        # Simple derivative (1 param)
        dC = np.ones((1, n_ell, n_obs, n_obs)) * 0.1
        dC = (dC + dC.swapaxes(-1, -2)) / 2  # Symmetrize

        fisher = compute_fisher_matrix(dC, cl_matrix, ells, f_sky=1.0)

        # Should be 1x1
        assert fisher.shape == (1, 1)
        # Should be positive
        assert fisher[0, 0] > 0

    def test_f_sky_scaling(self):
        """Fisher matrix should scale linearly with f_sky."""
        n_ell = 30
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(456)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.3 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        fisher_full = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)
        fisher_half = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=0.5)

        np.testing.assert_allclose(fisher_half, 0.5 * fisher_full, rtol=1e-10)


class TestFisherResult:
    """Tests for FisherResult dataclass."""

    @pytest.fixture
    def sample_result(self) -> FisherResult:
        """Create a sample FisherResult for testing."""
        # 2x2 Fisher matrix
        fisher_matrix = np.array([[100.0, 10.0], [10.0, 50.0]])

        return FisherResult(
            matrix=fisher_matrix,
            parameter_names=["h", "Omega_c"],
            parameter_values=[0.67, 0.25],
            ells=np.arange(2, 102),
            f_sky=0.5,
        )

    def test_n_params(self, sample_result: FisherResult):
        """Test n_params property."""
        assert sample_result.n_params == 2

    def test_marginalized_errors(self, sample_result: FisherResult):
        """Test marginalized error computation."""
        errors = sample_result.marginalized_errors()

        # Should have errors for both parameters
        assert "h" in errors
        assert "Omega_c" in errors

        # Errors should be positive
        assert errors["h"] > 0
        assert errors["Omega_c"] > 0

    def test_conditional_errors(self, sample_result: FisherResult):
        """Test conditional error computation."""
        errors = sample_result.conditional_errors()

        # Expected: 1/sqrt(F_ii)
        expected_h = 1.0 / np.sqrt(100.0)
        expected_Omega_c = 1.0 / np.sqrt(50.0)

        np.testing.assert_allclose(errors["h"], expected_h)
        np.testing.assert_allclose(errors["Omega_c"], expected_Omega_c)

    def test_marginalized_ge_conditional(self, sample_result: FisherResult):
        """Marginalized errors should be >= conditional errors."""
        marg = sample_result.marginalized_errors()
        cond = sample_result.conditional_errors()

        for name in marg:
            assert marg[name] >= cond[name] - 1e-10

    def test_save_and_load(self, sample_result: FisherResult, tmp_path):
        """Test save and load functionality."""
        filepath = tmp_path / "fisher_test.npz"
        sample_result.to_file(filepath)

        # Load without needing parameters
        loaded = FisherResult.from_file(filepath)

        np.testing.assert_array_equal(loaded.matrix, sample_result.matrix)
        np.testing.assert_array_equal(loaded.ells, sample_result.ells)
        assert loaded.f_sky == sample_result.f_sky
        assert loaded.parameter_names == sample_result.parameter_names
        assert loaded.parameter_values == sample_result.parameter_values

    def test_from_derivatives(self):
        """Test from_derivatives factory method."""
        n_ell = 20
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(789)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        result = FisherResult.from_derivatives(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            parameter_names=["h", "n_s"],
            parameter_values=[0.67, 0.96],
            ells=ells,
            f_sky=0.5,
        )

        assert result.n_params == 2
        assert result.matrix.shape == (2, 2)
        assert np.allclose(result.matrix, result.matrix.T)

    def test_from_derivatives_with_per_observable_ell_limits(self):
        """from_derivatives should honor per-observable ell limits."""
        n_ell = 30
        n_obs = 3
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(11)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        ell_min_per_obs = np.array([2, 10, 15], dtype=float)
        ell_max_per_obs = np.array([31, 25, 20], dtype=float)

        result = FisherResult.from_derivatives(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            parameter_names=["h", "n_s"],
            parameter_values=[0.67, 0.96],
            ells=ells,
            ell_min_per_obs=ell_min_per_obs,
            ell_max_per_obs=ell_max_per_obs,
            f_sky=0.5,
        )

        expected = fisher_matrix(
            cl_matrix=cl_matrix,
            cl_derivatives=cl_derivatives,
            ells=ells,
            ell_min_per_obs=ell_min_per_obs,
            ell_max_per_obs=ell_max_per_obs,
            f_sky=0.5,
        )

        np.testing.assert_allclose(result.matrix, expected, rtol=1e-12, atol=0.0)


class TestCosmologyParamsPerturbation:
    """Tests for CosmologyParams.with_perturbed_parameter."""

    def test_relative_perturbation(self, cosmology_params: CosmologyParams):
        """Test relative perturbation."""
        delta = 0.01  # 1%
        perturbed = cosmology_params.with_perturbed_parameter("h", delta, relative=True)

        expected_h = cosmology_params.h.value * (1 + delta)
        assert perturbed.h.value == pytest.approx(expected_h)

        # Other parameters unchanged
        assert perturbed.Omega_b.value == cosmology_params.Omega_b.value
        assert perturbed.Omega_c.value == cosmology_params.Omega_c.value

    def test_absolute_perturbation(self, cosmology_params: CosmologyParams):
        """Test absolute perturbation."""
        delta = 0.05
        perturbed = cosmology_params.with_perturbed_parameter(
            "h", delta, relative=False
        )

        expected_h = cosmology_params.h.value + delta
        assert perturbed.h.value == pytest.approx(expected_h)

    def test_unknown_parameter_raises(self, cosmology_params: CosmologyParams):
        """Unknown parameter should raise AttributeError."""
        with pytest.raises(AttributeError, match="Unknown cosmology parameter"):
            cosmology_params.with_perturbed_parameter("unknown_param", 0.01)

    def test_bounds_respected(self, cosmology_params: CosmologyParams):
        """Perturbation should respect parameter bounds."""
        # h has bounds (0.4, 1.0) by default
        # Try to perturb way below bounds
        perturbed = cosmology_params.with_perturbed_parameter("h", -1.0, relative=False)
        # Should be clipped to lower bound
        assert perturbed.h.value >= 0.4


class TestParameterListWithActive:
    """Tests for ParameterList.with_active method."""

    def test_with_active_returns_copy(self, cosmology_params: CosmologyParams):
        """with_active should return a new instance, not mutate."""
        param_list = ParameterList(cosmology_params=cosmology_params)
        new_list = param_list.with_active(["h", "n_s"])

        # Original should be unchanged
        assert not cosmology_params.h.is_active
        assert not cosmology_params.n_s.is_active

        # New list should have active params
        assert new_list.cosmology_params.h.is_active
        assert new_list.cosmology_params.n_s.is_active

    def test_with_active_correct_params(self, cosmology_params: CosmologyParams):
        """with_active should mark exactly the specified params."""
        param_list = ParameterList(cosmology_params=cosmology_params)
        new_list = param_list.with_active(["h", "Omega_c"])

        active = new_list.active_params()
        active_names = [p.name for p in active]

        assert "h" in active_names
        assert "Omega_c" in active_names
        assert len(active_names) == 2

    def test_with_active_unknown_param_raises(self, cosmology_params: CosmologyParams):
        """Unknown parameter should raise ValueError."""
        param_list = ParameterList(cosmology_params=cosmology_params)

        with pytest.raises(ValueError, match="Unknown parameters"):
            param_list.with_active(["h", "unknown_param"])

    def test_with_active_tracer_params(self, cosmology_params: CosmologyParams):
        """with_active should work with tracer parameters."""
        from corrtracers.params import Parameter

        f_NL_param = Parameter(
            name="f_NL",
            value=0.0,
            latex_label=r"$f_{\mathrm{NL}}$",
        )
        param_list = ParameterList(
            cosmology_params=cosmology_params,
            tracer_params=[f_NL_param],
        )

        new_list = param_list.with_active(["h", "f_NL"])
        active = new_list.active_params()
        active_names = [p.name for p in active]

        assert "h" in active_names
        assert "f_NL" in active_names
        assert len(active_names) == 2


class TestComputeFisherAnalysis:
    """Tests for compute_fisher_analysis function."""

    def test_parameter_shape_validation_success(
        self, cosmology_params: CosmologyParams
    ):
        """Test that validation passes when shapes match."""
        n_ell = 20
        n_obs = 2
        n_params = 2

        ells = np.arange(2, n_ell + 2)

        # Create C_ell and derivatives
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        cl_derivatives = np.zeros((n_params, n_ell, n_obs, n_obs))
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        # Create parameter list with 2 active parameters
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "Omega_c"])

        # Should not raise
        result = compute_fisher_analysis(
            cl_derivatives=cl_derivatives,
            cl_matrix=cl_matrix,
            ells=ells,
            parameters=param_list,
            f_sky=0.5,
        )

        assert result.n_params == 2
        assert result.parameter_names == ["h", "Omega_c"]

    def test_parameter_shape_validation_mismatch(
        self, cosmology_params: CosmologyParams
    ):
        """Test that validation raises ValueError when shapes don't match."""
        n_ell = 20
        n_obs = 2
        n_params_derivatives = 3  # Wrong number!

        ells = np.arange(2, n_ell + 2)

        # Create C_ell and derivatives with WRONG shape
        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # 3 parameters in derivatives
        cl_derivatives = np.zeros((n_params_derivatives, n_ell, n_obs, n_obs))
        for i in range(n_params_derivatives):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[i] = (d + d.swapaxes(-1, -2)) / 2

        # But only 2 active parameters in param_list
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "Omega_c"])

        # Should raise ValueError with clear message
        with pytest.raises(ValueError, match="Shape mismatch"):
            compute_fisher_analysis(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                ells=ells,
                parameters=param_list,
                f_sky=0.5,
            )

    def test_error_message_contains_parameter_info(
        self, cosmology_params: CosmologyParams
    ):
        """Test that error message includes helpful parameter information."""
        n_ell = 20
        n_obs = 2

        ells = np.arange(2, n_ell + 2)

        rng = np.random.default_rng(42)
        A = rng.random((n_ell, n_obs, n_obs))
        cl_matrix = np.einsum("lij,lkj->lik", A, A) + 0.5 * np.eye(n_obs)

        # 3 parameters in derivatives
        cl_derivatives = np.zeros((3, n_ell, n_obs, n_obs))

        # 2 active parameters
        param_list = ParameterList(cosmology_params=cosmology_params)
        param_list = param_list.with_active(["h", "n_s"])

        # Check error message contains parameter names
        with pytest.raises(ValueError) as exc_info:
            compute_fisher_analysis(
                cl_derivatives=cl_derivatives,
                cl_matrix=cl_matrix,
                ells=ells,
                parameters=param_list,
                f_sky=0.5,
            )

        error_msg = str(exc_info.value)
        assert "3 parameters" in error_msg
        assert "2 active parameters" in error_msg
        assert "h" in error_msg
        assert "n_s" in error_msg

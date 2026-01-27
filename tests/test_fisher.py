"""Tests for Fisher matrix computation."""

from unittest.mock import MagicMock

import numpy as np
import pytest

from corrtracers.derivatives import ObservablePairIndex
from corrtracers.fisher import FisherResult, compute_fisher_matrix
from corrtracers.params import CosmologyParams, ParameterList


class TestObservablePairIndex:
    """Tests for ObservablePairIndex."""

    def test_empty_index(self):
        """Empty observable list should work."""
        index = ObservablePairIndex(observables=[])
        assert index.n_observables == 0

    def test_matrix_indices_symmetric(self):
        """Matrix indices should be symmetric."""
        # Create mock observables
        obs_a = MagicMock()
        obs_b = MagicMock()
        obs_c = MagicMock()
        obs_list = [obs_a, obs_b, obs_c]
        index = ObservablePairIndex(observables=obs_list)

        # Check symmetry
        for i, obs_i in enumerate(obs_list):
            for j, obs_j in enumerate(obs_list):
                idx_ij = index.get_matrix_indices(obs_i, obs_j)
                idx_ji = index.get_matrix_indices(obs_j, obs_i)
                assert idx_ij == idx_ji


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

        # Create random derivatives
        cl_derivatives = {
            f"param_{i}": rng.random((n_ell, n_obs, n_obs)) for i in range(n_params)
        }
        # Make derivatives symmetric
        for key in cl_derivatives:
            cl_derivatives[key] = (
                cl_derivatives[key] + cl_derivatives[key].swapaxes(-1, -2)
            ) / 2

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
        cl_derivatives = {}
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[f"param_{i}"] = (d + d.swapaxes(-1, -2)) / 2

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

        # Simple derivative
        dC = np.ones((n_ell, n_obs, n_obs)) * 0.1
        dC = (dC + dC.swapaxes(-1, -2)) / 2  # Symmetrize
        cl_derivatives = {"theta": dC}

        fisher = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)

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

        cl_derivatives = {}
        for i in range(n_params):
            d = rng.random((n_ell, n_obs, n_obs))
            cl_derivatives[f"param_{i}"] = (d + d.swapaxes(-1, -2)) / 2

        fisher_full = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=1.0)
        fisher_half = compute_fisher_matrix(cl_derivatives, cl_matrix, ells, f_sky=0.5)

        np.testing.assert_allclose(fisher_half, 0.5 * fisher_full, rtol=1e-10)


class TestFisherResult:
    """Tests for FisherResult dataclass."""

    @pytest.fixture
    def sample_result(self, cosmology_params: CosmologyParams) -> FisherResult:
        """Create a sample FisherResult for testing."""
        # Mark some parameters as active
        cosmology_params.h.is_active = True
        cosmology_params.Omega_c.is_active = True

        params = ParameterList(cosmology_params=cosmology_params)

        # 2x2 Fisher matrix
        fisher_matrix = np.array([[100.0, 10.0], [10.0, 50.0]])

        return FisherResult(
            matrix=fisher_matrix,
            parameters=params,
            ells=np.arange(2, 102),
            f_sky=0.5,
        )

    def test_parameter_names(self, sample_result: FisherResult):
        """Test parameter_names property."""
        names = sample_result.parameter_names
        assert "h" in names
        assert "Omega_c" in names
        assert len(names) == 2

    def test_marginalized_errors(self, sample_result: FisherResult):
        """Test marginalized error computation."""
        errors = sample_result.marginalized_errors()

        # Should have errors for both active parameters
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

        # Load with same parameters
        loaded = FisherResult.from_file(filepath, sample_result.parameters)

        np.testing.assert_array_equal(loaded.matrix, sample_result.matrix)
        np.testing.assert_array_equal(loaded.ells, sample_result.ells)
        assert loaded.f_sky == sample_result.f_sky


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

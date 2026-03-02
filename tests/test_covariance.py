"""Tests for covariance utilities."""

import numpy as np
import pytest

from corrtracers.covariance import (
    cl_matrix_covariance,
)


def test_compute_cl_matrix_covariance_numba_matches_numpy():
    n_ell = 5
    n_obs = 4
    f_sky = 0.45
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)

    rng = np.random.default_rng(9)
    a = rng.normal(size=(n_ell, n_obs, n_obs))
    gamma = np.einsum("eik,ejk->eij", a, a) + 0.05 * np.eye(n_obs)[None, :, :]

    cov_numba = cl_matrix_covariance(gamma, ells, f_sky=f_sky, backend="numba")
    cov_numpy = cl_matrix_covariance(gamma, ells, f_sky=f_sky, backend="numpy")

    np.testing.assert_allclose(cov_numba, cov_numpy, rtol=1e-12, atol=1e-12)


def test_compute_cl_matrix_covariance_input_validation():
    ells = np.arange(2, 10, dtype=np.float64)
    gamma = np.zeros((ells.size, 3, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="f_sky"):
        cl_matrix_covariance(gamma, ells, f_sky=0.0)

    with pytest.raises(ValueError, match="1D"):
        cl_matrix_covariance(gamma, ells[:, None])

    with pytest.raises(ValueError, match="square"):
        cl_matrix_covariance(np.zeros((ells.size, 3, 2)), ells)

    with pytest.raises(ValueError, match="backend"):
        cl_matrix_covariance(gamma, ells, backend="bad-backend")  # type: ignore


def test_compute_cl_matrix_covariance_output_pair_symmetry():
    n_ell = 4
    n_obs = 5
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)

    rng = np.random.default_rng(13)
    a = rng.normal(size=(n_ell, n_obs, n_obs))
    gamma = np.einsum("eik,ejk->eij", a, a) + 0.02 * np.eye(n_obs)[None, :, :]

    cov = cl_matrix_covariance(gamma, ells, backend="numba")

    np.testing.assert_allclose(cov, np.swapaxes(cov, 1, 2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov, np.swapaxes(cov, 3, 4), rtol=1e-12, atol=1e-12)

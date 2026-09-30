"""Tests for covariance utilities."""

import numpy as np
import pytest

from corrtracers.covariance import (
    cl_mask_from_pairs,
    cl_matrix_covariance,
    cl_matrix_to_vector,
    cl_pair_indices,
    cl_pairs_from_mask,
    cl_vector_covariance,
    cl_vector_to_matrix,
)


def test_cl_vector_helpers_use_canonical_upper_triangle():
    matrix = np.array([[[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [3.0, 5.0, 6.0]]])

    pair_i, pair_j = cl_pair_indices(3)
    np.testing.assert_array_equal(pair_i, [0, 0, 0, 1, 1, 2])
    np.testing.assert_array_equal(pair_j, [0, 1, 2, 1, 2, 2])

    vector = cl_matrix_to_vector(matrix)
    np.testing.assert_array_equal(vector, [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])
    np.testing.assert_array_equal(cl_vector_to_matrix(vector), matrix)


def test_cl_mask_pair_helpers_canonicalize_pairs():
    mask = cl_mask_from_pairs(3, [(2, 0), (2, 2), (0, 0)])

    np.testing.assert_array_equal(mask, [True, False, True, False, False, True])
    assert cl_pairs_from_mask(3, mask) == ((0, 0), (0, 2), (2, 2))


def test_cl_vector_covariance_matches_full_matrix_covariance():
    n_ell = 4
    n_obs = 3
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)
    rng = np.random.default_rng(34)
    a = rng.normal(size=(n_ell, n_obs, n_obs))
    gamma = np.einsum("eik,ejk->eij", a, a) + 0.2 * np.eye(n_obs)[None]

    vector_covariance = cl_vector_covariance(cl_matrix_to_vector(gamma), ells)
    matrix_covariance = cl_matrix_covariance(
        gamma, ells, np.ones(n_obs), backend="numpy"
    )
    pair_i, pair_j = cl_pair_indices(n_obs)
    expected = matrix_covariance[
        :, pair_i[:, None], pair_j[:, None], pair_i[None, :], pair_j[None, :]
    ]

    np.testing.assert_allclose(vector_covariance, expected, rtol=1e-12, atol=1e-12)


def test_compute_cl_matrix_covariance_numba_matches_numpy():
    n_ell = 5
    n_obs = 4
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)
    f_sky_per_observable = np.full(n_obs, 0.45, dtype=np.float64)

    rng = np.random.default_rng(9)
    a = rng.normal(size=(n_ell, n_obs, n_obs))
    gamma = np.einsum("eik,ejk->eij", a, a) + 0.05 * np.eye(n_obs)[None, :, :]

    cov_numba = cl_matrix_covariance(
        gamma,
        ells,
        f_sky_per_observable=f_sky_per_observable,
        backend="numba",
    )
    cov_numpy = cl_matrix_covariance(
        gamma,
        ells,
        f_sky_per_observable=f_sky_per_observable,
        backend="numpy",
    )

    np.testing.assert_allclose(cov_numba, cov_numpy, rtol=1e-12, atol=1e-12)


def test_compute_cl_matrix_covariance_input_validation():
    ells = np.arange(2, 10, dtype=np.float64)
    gamma = np.zeros((ells.size, 3, 3), dtype=np.float64)
    f_sky_per_observable = np.full(3, 0.5, dtype=np.float64)

    with pytest.raises(TypeError, match="required positional argument"):
        cl_matrix_covariance(gamma, ells)  # type: ignore[call-arg]

    with pytest.raises(ValueError, match="1D"):
        cl_matrix_covariance(gamma, ells[:, None], f_sky_per_observable)

    with pytest.raises(ValueError, match="square"):
        cl_matrix_covariance(np.zeros((ells.size, 3, 2)), ells, f_sky_per_observable)

    with pytest.raises(ValueError, match="backend"):
        cl_matrix_covariance(  # type: ignore[arg-type]
            gamma, ells, f_sky_per_observable, backend="bad-backend"
        )


def test_compute_cl_matrix_covariance_output_pair_symmetry():
    n_ell = 4
    n_obs = 5
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)

    rng = np.random.default_rng(13)
    a = rng.normal(size=(n_ell, n_obs, n_obs))
    gamma = np.einsum("eik,ejk->eij", a, a) + 0.02 * np.eye(n_obs)[None, :, :]

    cov = cl_matrix_covariance(
        gamma, ells, np.ones(n_obs, dtype=np.float64), backend="numba"
    )

    np.testing.assert_allclose(cov, np.swapaxes(cov, 1, 2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(cov, np.swapaxes(cov, 3, 4), rtol=1e-12, atol=1e-12)


def test_compute_cl_matrix_covariance_per_observable_f_sky_manual():
    ells = np.array([10.0], dtype=np.float64)
    gamma = np.array(
        [
            [
                [1.0, 0.3, 0.4],
                [0.3, 2.0, 0.5],
                [0.4, 0.5, 3.0],
            ]
        ],
        dtype=np.float64,
    )
    f_sky_per_observable = np.array([0.8, 0.5, 0.3], dtype=np.float64)

    cov = cl_matrix_covariance(
        gamma,
        ells,
        f_sky_per_observable=f_sky_per_observable,
        backend="numba",
    )

    i, j, ip, jp = 0, 2, 1, 2
    f_sky_min = min(
        f_sky_per_observable[i],
        f_sky_per_observable[j],
        f_sky_per_observable[ip],
        f_sky_per_observable[jp],
    )
    expected = (1.0 / (2.0 * ells[0] + 1.0) / f_sky_min) * (
        gamma[0, i, ip] * gamma[0, j, jp] + gamma[0, i, jp] * gamma[0, ip, j]
    )

    np.testing.assert_allclose(cov[0, i, j, ip, jp], expected, rtol=1e-12, atol=1e-12)


def test_compute_cl_matrix_covariance_per_observable_validation():
    ells = np.arange(2, 8, dtype=np.float64)
    gamma = np.zeros((ells.size, 3, 3), dtype=np.float64)

    with pytest.raises(ValueError, match="shape"):
        cl_matrix_covariance(gamma, ells, f_sky_per_observable=np.array([0.5, 0.3]))

    with pytest.raises(ValueError, match="finite"):
        cl_matrix_covariance(
            gamma,
            ells,
            f_sky_per_observable=np.array([0.5, np.nan, 0.3]),
        )

    with pytest.raises(ValueError, match="> 0"):
        cl_matrix_covariance(
            gamma,
            ells,
            f_sky_per_observable=np.array([0.5, 0.0, 0.3]),
        )

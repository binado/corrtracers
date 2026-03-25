"""Tests for the current low-level numba-backed array API."""

from __future__ import annotations

import numpy as np
import pytest

from corrtracers.core import (
    add_noise_to_cl_matrix,
    invert_cl_matrix_masked,
    upper_triangle_pairs,
)
from corrtracers.fisher import compute_fisher_matrix_masked


def test_upper_triangle_pairs_matches_numpy_triu_indices() -> None:
    pair_i, pair_j = upper_triangle_pairs(4)
    expected_i, expected_j = np.triu_indices(4)

    np.testing.assert_array_equal(pair_i, expected_i.astype(np.int32))
    np.testing.assert_array_equal(pair_j, expected_j.astype(np.int32))


def test_add_noise_to_cl_matrix_modifies_only_the_diagonal() -> None:
    n_ell, n_obs = 4, 3
    cl_matrix = np.ones((n_ell, n_obs, n_obs), dtype=np.float64)
    noise = np.arange(1, n_ell * n_obs + 1, dtype=np.float64).reshape(n_ell, n_obs)

    got = cl_matrix.copy()
    add_noise_to_cl_matrix(got, noise)

    expected = cl_matrix.copy()
    for ell_idx in range(n_ell):
        expected[ell_idx] += np.diag(noise[ell_idx])

    np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)


def test_invert_cl_matrix_masked_matches_manual_active_block_inverse() -> None:
    ells = np.array([2.0, 5.0, 8.0], dtype=np.float64)
    cl_matrix = np.array(
        [
            [[4.0, 1.0, 0.0], [1.0, 3.0, 0.0], [0.0, 0.0, 5.0]],
            [[5.0, 0.5, 0.2], [0.5, 2.5, 0.0], [0.2, 0.0, 4.0]],
            [[3.5, 0.4, 0.0], [0.4, 2.2, 0.1], [0.0, 0.1, 1.7]],
        ],
        dtype=np.float64,
    )
    ell_min = np.array([2.0, 4.0, 7.0], dtype=np.float64)
    ell_max = np.array([8.0, 8.0, 8.0], dtype=np.float64)

    got = invert_cl_matrix_masked(cl_matrix, ells, ell_min, ell_max)

    expected = np.zeros_like(got)
    for ell_idx, ell in enumerate(ells):
        active = np.where((ell_min <= ell) & (ell <= ell_max))[0]
        active_block = cl_matrix[ell_idx][np.ix_(active, active)]
        expected[ell_idx][np.ix_(active, active)] = np.linalg.inv(active_block)

    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_invert_cl_matrix_masked_falls_back_to_pinv_for_singular_active_block() -> None:
    ells = np.array([2.0], dtype=np.float64)
    cl_matrix = np.array([[[1.0, 0.0], [0.0, 0.0]]], dtype=np.float64)
    ell_min = np.array([2.0, 2.0], dtype=np.float64)
    ell_max = np.array([2.0, 2.0], dtype=np.float64)

    with pytest.warns(UserWarning, match="Falling back to pseudo-inverse"):
        got = invert_cl_matrix_masked(cl_matrix, ells, ell_min, ell_max)

    expected = np.linalg.pinv(cl_matrix[0])
    np.testing.assert_allclose(got[0], expected, rtol=1e-12, atol=1e-12)


def _fisher_masked_reference(
    dcl: np.ndarray,
    cl: np.ndarray,
    ells: np.ndarray,
    obs_ell_min: np.ndarray,
    obs_ell_max: np.ndarray,
    f_sky_per_obs: np.ndarray,
) -> np.ndarray:
    n_params = dcl.shape[0]
    out = np.zeros((n_params, n_params), dtype=np.float64)
    for l_idx, ell in enumerate(ells):
        active = np.where((ell >= obs_ell_min) & (ell <= obs_ell_max))[0]
        if active.size == 0:
            continue
        c_sub = cl[l_idx][np.ix_(active, active)]
        c_inv = np.linalg.inv(c_sub)
        weight = (2.0 * ell + 1.0) / 2.0
        for p in range(n_params):
            d_p = dcl[p, l_idx][np.ix_(active, active)]
            a_p = c_inv @ d_p
            for q in range(n_params):
                d_q = dcl[q, l_idx][np.ix_(active, active)]
                a_q = c_inv @ d_q
                val = 0.0
                for r in range(active.size):
                    ar = int(active[r])
                    for c in range(active.size):
                        ac = int(active[c])
                        val += (
                            min(f_sky_per_obs[ar], f_sky_per_obs[ac])
                            * a_p[r, c]
                            * a_q[c, r]
                        )
                out[p, q] += weight * val
    return out


def test_compute_fisher_matrix_masked_matches_reference() -> None:
    rng = np.random.default_rng(123)
    n_ell, n_obs, n_params = 8, 3, 3
    ells = np.arange(2, 2 + n_ell, dtype=np.float64)

    a = rng.normal(size=(n_ell, n_obs, n_obs))
    cl = np.einsum("lij,lkj->lik", a, a) + 0.2 * np.eye(n_obs)

    dcl = np.empty((n_params, n_ell, n_obs, n_obs), dtype=np.float64)
    for p in range(n_params):
        m = rng.normal(size=(n_ell, n_obs, n_obs))
        dcl[p] = 0.5 * (m + m.swapaxes(-1, -2))

    obs_ell_min = np.array([2.0, 5.0, 3.0], dtype=np.float64)
    obs_ell_max = np.array([12.0, 9.0, 6.0], dtype=np.float64)
    f_sky_per_obs = np.array([0.8, 0.6, 0.4], dtype=np.float64)

    got = compute_fisher_matrix_masked(
        dcl, cl, ells, obs_ell_min, obs_ell_max, f_sky_per_obs=f_sky_per_obs
    )
    expected = _fisher_masked_reference(
        dcl, cl, ells, obs_ell_min, obs_ell_max, f_sky_per_obs=f_sky_per_obs
    )

    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

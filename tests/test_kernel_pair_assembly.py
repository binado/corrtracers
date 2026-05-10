import numpy as np

from corrtracers.correlations import (
    assemble_cl_kernel_matrix_from_kernel_pairs,
    assemble_cl_matrix_from_kernel_pairs,
)
from corrtracers.derivatives import assemble_dcl_matrix_from_kernel_pairs


def test_assemble_cl_matrix_from_kernel_pairs_matches_manual() -> None:
    n_kernel = 3
    n_obs = 2
    n_ell = 4

    pair_cl_base = np.zeros((n_ell, n_kernel, n_kernel), dtype=np.float64)
    value = 1.0
    for ell_idx in range(n_ell):
        for ka in range(n_kernel):
            for kb in range(ka, n_kernel):
                pair_cl_base[ell_idx, ka, kb] = value
                pair_cl_base[ell_idx, kb, ka] = value
                value += 1.0
    kernel_to_obs = np.array([0, 0, 1], dtype=np.int32)
    obs_pref = np.array(
        [
            [1.0, 0.9],
            [1.1, 0.8],
            [1.2, 0.7],
            [1.3, 0.6],
        ],
        dtype=np.float64,
    )
    amplitude = np.array([2.0, 3.0, 5.0], dtype=np.float64)

    got = np.empty((n_ell, n_obs, n_obs), dtype=np.float64)
    assemble_cl_matrix_from_kernel_pairs(
        pair_cl_base, kernel_to_obs, obs_pref, amplitude, got
    )

    expected = np.zeros_like(got)
    for ell_idx in range(n_ell):
        for ka in range(n_kernel):
            for kb in range(n_kernel):
                oi = int(kernel_to_obs[ka])
                oj = int(kernel_to_obs[kb])
                pref = obs_pref[ell_idx, oi] * obs_pref[ell_idx, oj]
                expected[ell_idx, oi, oj] += (
                    pair_cl_base[ell_idx, ka, kb] * amplitude[ka] * amplitude[kb] * pref
                )

    np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)


def test_assemble_cl_matrix_from_kernel_pairs_doubles_same_observable_cross_term() -> (
    None
):
    pair_cl_base = np.array([[[10.0, 20.0], [20.0, 30.0]]], dtype=np.float64)
    kernel_to_obs = np.array([0, 0], dtype=np.int32)
    obs_pref = np.ones((1, 1), dtype=np.float64)
    amplitude = np.array([2.0, 3.0], dtype=np.float64)

    got = np.empty((1, 1, 1), dtype=np.float64)
    assemble_cl_matrix_from_kernel_pairs(
        pair_cl_base, kernel_to_obs, obs_pref, amplitude, got
    )

    expected = 10.0 * 2.0 * 2.0 + 2.0 * (20.0 * 2.0 * 3.0) + 30.0 * 3.0 * 3.0
    np.testing.assert_allclose(got[0, 0, 0], expected, rtol=0.0, atol=0.0)


def test_assemble_cl_kernel_matrix_from_kernel_pairs_matches_manual() -> None:
    n_kernel = 3
    n_ell = 4

    pair_cl_base = np.zeros((n_ell, n_kernel, n_kernel), dtype=np.float64)
    value = 1.0
    for ell_idx in range(n_ell):
        for ka in range(n_kernel):
            for kb in range(ka, n_kernel):
                pair_cl_base[ell_idx, ka, kb] = value
                pair_cl_base[ell_idx, kb, ka] = value
                value += 1.0
    kernel_to_obs = np.array([0, 0, 1], dtype=np.int32)
    obs_pref = np.array(
        [
            [1.0, 0.9],
            [1.1, 0.8],
            [1.2, 0.7],
            [1.3, 0.6],
        ],
        dtype=np.float64,
    )
    amplitude = np.array([2.0, 3.0, 5.0], dtype=np.float64)

    got = np.empty((n_ell, n_kernel, n_kernel), dtype=np.float64)
    assemble_cl_kernel_matrix_from_kernel_pairs(
        pair_cl_base, kernel_to_obs, obs_pref, amplitude, got
    )

    expected = np.zeros_like(got)
    for ell_idx in range(n_ell):
        for ka in range(n_kernel):
            for kb in range(n_kernel):
                oi = int(kernel_to_obs[ka])
                oj = int(kernel_to_obs[kb])
                pref = obs_pref[ell_idx, oi] * obs_pref[ell_idx, oj]
                expected[ell_idx, ka, kb] = (
                    pair_cl_base[ell_idx, ka, kb] * amplitude[ka] * amplitude[kb] * pref
                )

    np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)


def test_assemble_dcl_matrix_from_kernel_pairs_matches_manual() -> None:
    n_kernel = 3
    n_obs = 2
    n_ell = 3
    n_param = 2

    pair_cl_base = np.zeros((n_ell, n_kernel, n_kernel), dtype=np.float64)
    value = 1.0
    for ell_idx in range(n_ell):
        for ka in range(n_kernel):
            for kb in range(ka, n_kernel):
                pair_cl_base[ell_idx, ka, kb] = value
                pair_cl_base[ell_idx, kb, ka] = value
                value += 1.0
    kernel_to_obs = np.array([0, 0, 1], dtype=np.int32)
    obs_pref = np.ones((n_ell, n_obs), dtype=np.float64)
    amplitude = np.array([2.0, 3.0, 5.0], dtype=np.float64)
    d_amplitude = np.array(
        [
            [1.0, 0.0, 0.0],  # d/db0
            [0.0, 0.5, 2.0],  # d/dp1
        ],
        dtype=np.float64,
    )

    got = np.empty((n_ell, n_param, n_obs, n_obs), dtype=np.float64)
    assemble_dcl_matrix_from_kernel_pairs(
        pair_cl_base,
        kernel_to_obs,
        obs_pref,
        amplitude,
        d_amplitude,
        got,
    )

    expected = np.zeros_like(got)
    for ell_idx in range(n_ell):
        for p in range(n_param):
            for ka in range(n_kernel):
                for kb in range(n_kernel):
                    oi = int(kernel_to_obs[ka])
                    oj = int(kernel_to_obs[kb])
                    da = d_amplitude[p, ka]
                    db = d_amplitude[p, kb]
                    if da == 0.0 and db == 0.0:
                        continue
                    expected[ell_idx, p, oi, oj] += pair_cl_base[ell_idx, ka, kb] * (
                        da * amplitude[kb] + amplitude[ka] * db
                    )

    np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)


def test_assemble_dcl_matrix_from_kernel_pairs_doubles_same_observable_cross_term() -> (
    None
):
    pair_cl_base = np.array([[[10.0, 20.0], [20.0, 30.0]]], dtype=np.float64)
    kernel_to_obs = np.array([0, 0], dtype=np.int32)
    obs_pref = np.ones((1, 1), dtype=np.float64)
    amplitude = np.array([2.0, 3.0], dtype=np.float64)
    d_amplitude = np.array([[1.0, 0.0]], dtype=np.float64)

    got = np.empty((1, 1, 1, 1), dtype=np.float64)
    assemble_dcl_matrix_from_kernel_pairs(
        pair_cl_base,
        kernel_to_obs,
        obs_pref,
        amplitude,
        d_amplitude,
        got,
    )

    expected = 10.0 * (1.0 * 2.0 + 2.0 * 1.0) + 2.0 * (20.0 * (1.0 * 3.0 + 2.0 * 0.0))
    np.testing.assert_allclose(got[0, 0, 0, 0], expected, rtol=0.0, atol=0.0)

"""Tests for low-level numba API."""

from __future__ import annotations

import numpy as np

from corrtracers.fisher import compute_fisher_matrix_masked
from corrtracers.lowlevel_numba import (
    assemble_cl_matrix_with_bias,
    fill_dcl_dbias_all,
    integrate_pairs_trapz,
    upper_triangle_pairs,
)


def test_integrate_pairs_trapz_matches_numpy() -> None:
    rng = np.random.default_rng(1234)

    n_obs, n_ell, n_x = 3, 5, 9
    delta = rng.normal(size=(n_obs, n_ell, n_x))
    source = rng.uniform(0.1, 2.0, size=(1, n_x))
    x = np.linspace(-2.0, 2.0, n_x)
    dx = np.diff(x)

    pair_i, pair_j = upper_triangle_pairs(n_obs)
    n_pair = pair_i.size
    pair_pref = rng.uniform(0.5, 1.5, size=(n_pair, n_ell))
    got = np.empty((n_pair, n_ell), dtype=np.float64)

    integrate_pairs_trapz(delta, source, dx, pair_i, pair_j, pair_pref, got)

    expected = np.empty_like(got)
    for p in range(n_pair):
        i = int(pair_i[p])
        j = int(pair_j[p])
        for ell_idx in range(n_ell):
            integrand = delta[i, ell_idx] * delta[j, ell_idx] * source[0]
            expected[p, ell_idx] = pair_pref[p, ell_idx] * np.trapezoid(integrand, x=x)

    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-12)


def test_fill_dcl_dbias_all_matches_manual() -> None:
    n_obs, n_ell = 3, 4
    pair_i, pair_j = upper_triangle_pairs(n_obs)
    n_pair = pair_i.size

    pair_cl_base = np.arange(1, n_pair * n_ell + 1, dtype=np.float64).reshape(
        n_pair, n_ell
    )
    obs_bias = np.array([2.0, 3.0, 5.0], dtype=np.float64)
    obs_to_bias_param = np.array([0, 1, -1], dtype=np.int64)

    got = np.empty((2, n_ell, n_obs, n_obs), dtype=np.float64)
    fill_dcl_dbias_all(pair_cl_base, pair_i, pair_j, obs_bias, obs_to_bias_param, got)

    expected = np.zeros_like(got)
    for p in range(n_pair):
        i = int(pair_i[p])
        j = int(pair_j[p])
        bi = obs_bias[i]
        bj = obs_bias[j]
        pi = int(obs_to_bias_param[i])
        pj = int(obs_to_bias_param[j])
        for ell_idx in range(n_ell):
            base = pair_cl_base[p, ell_idx]
            if i == j:
                if pi >= 0:
                    expected[pi, ell_idx, i, i] += 2.0 * bi * base
                continue
            if pi >= 0:
                expected[pi, ell_idx, i, j] += bj * base
                expected[pi, ell_idx, j, i] += bj * base
            if pj >= 0:
                expected[pj, ell_idx, i, j] += bi * base
                expected[pj, ell_idx, j, i] += bi * base

    np.testing.assert_allclose(got, expected, rtol=0.0, atol=0.0)


def test_assemble_cl_matrix_with_bias() -> None:
    n_obs, n_ell = 3, 3
    pair_i, pair_j = upper_triangle_pairs(n_obs)
    n_pair = pair_i.size
    pair_cl_base = np.ones((n_pair, n_ell), dtype=np.float64)
    obs_bias = np.array([2.0, 3.0, 1.0], dtype=np.float64)
    obs_has_bias = np.array([True, True, False])
    noise = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.5, 0.6],
            [0.7, 0.8, 0.9],
        ],
        dtype=np.float64,
    )
    got = np.empty((n_ell, n_obs, n_obs), dtype=np.float64)
    assemble_cl_matrix_with_bias(
        pair_cl_base, pair_i, pair_j, obs_bias, obs_has_bias, noise, got
    )

    for ell_idx in range(n_ell):
        assert got[ell_idx, 0, 1] == 6.0
        assert got[ell_idx, 0, 2] == 2.0
        assert got[ell_idx, 1, 2] == 3.0
        assert got[ell_idx, 0, 0] == 4.0 + noise[0, ell_idx]
        assert got[ell_idx, 1, 1] == 9.0 + noise[1, ell_idx]
        assert got[ell_idx, 2, 2] == 1.0 + noise[2, ell_idx]
        np.testing.assert_allclose(got[ell_idx], got[ell_idx].T)


def _fisher_masked_reference(
    dcl: np.ndarray,
    cl: np.ndarray,
    ells: np.ndarray,
    obs_ell_min: np.ndarray,
    obs_ell_max: np.ndarray,
    f_sky: float,
) -> np.ndarray:
    n_params = dcl.shape[0]
    out = np.zeros((n_params, n_params), dtype=np.float64)
    for l_idx, ell in enumerate(ells):
        active = np.where((ell >= obs_ell_min) & (ell <= obs_ell_max))[0]
        if active.size == 0:
            continue
        c_sub = cl[l_idx][np.ix_(active, active)]
        c_inv = np.linalg.inv(c_sub)
        weight = f_sky * (2.0 * ell + 1.0) / 2.0
        for p in range(n_params):
            d_p = dcl[p, l_idx][np.ix_(active, active)]
            a_p = c_inv @ d_p
            for q in range(n_params):
                d_q = dcl[q, l_idx][np.ix_(active, active)]
                a_q = c_inv @ d_q
                out[p, q] += weight * np.trace(a_p @ a_q)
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
    f_sky = 0.6

    got = compute_fisher_matrix_masked(
        dcl, cl, ells, obs_ell_min, obs_ell_max, f_sky=f_sky
    )
    expected = _fisher_masked_reference(
        dcl, cl, ells, obs_ell_min, obs_ell_max, f_sky=f_sky
    )

    np.testing.assert_allclose(got, expected, rtol=1e-10, atol=1e-10)

"""Tests for per-observable multipole ranges in ``GaussianCovariance`` and ``fisher``."""

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array
from jax.flatten_util import ravel_pytree

import corrtracers as ct

LABELS = ("g[0]", "g[1]", "bbh[0]")
F_SKY = {"g": 0.4, "bbh": 1.0}

ClFn = Callable[[dict], ct.Cl]


@pytest.fixture
def ells() -> np.ndarray:
    return np.arange(2, 30)


@pytest.fixture
def theta() -> dict:
    return {"a": jnp.array([1.0, 1.2, 0.8]), "s": jnp.asarray(1.5)}


@pytest.fixture
def cl_fn(ells: np.ndarray) -> ClFn:
    r"""Synthetic spectra :math:`a_i a_j \rho_{ij} / (\ell + 10)^2` plus constant noise."""
    rho = jnp.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    noise = jnp.broadcast_to(jnp.array([1e-3, 2e-3, 5e-3]), (len(ells), len(LABELS)))
    ell = jnp.asarray(ells, dtype=float)
    shape = 1.0 / (ell + 10.0) ** 2

    def fn(theta: dict) -> ct.Cl:
        amp = theta["a"] * jnp.array([1.0, 1.0, theta["s"]])
        signal = shape[:, None, None] * (amp[:, None] * amp[None, :] * rho)
        return ct.Cl(signal=signal, noise=noise, ells=ell, labels=LABELS)

    return fn


def restricted_fisher(
    cl_fn: ClFn, theta: dict, cov: ct.GaussianCovariance, ells: np.ndarray
) -> np.ndarray:
    """Fisher matrix from the active observables of each multipole, sliced (no padding)."""
    flat, unravel = ravel_pytree(theta)

    def total(x: Array) -> Array:
        return cl_fn(unravel(x)).total

    c_all = np.asarray(total(flat))
    dc_all = np.asarray(jax.jacfwd(total)(flat))  # (n_ell, n_obs, n_obs, P)
    f_sky = cov.f_sky_matrix(LABELS)
    ranges = cov.resolve_ell_ranges(LABELS)
    out = np.zeros((flat.size, flat.size))
    for li, ell in enumerate(ells):
        s = [i for i, (lo, hi) in enumerate(ranges) if lo <= ell <= hi]
        if not s:
            continue
        a = np.einsum(
            "ij,jkp->ikp",
            np.linalg.inv(c_all[li][np.ix_(s, s)]),
            dc_all[li][np.ix_(s, s)],
        )
        out += (ell + 0.5) * np.einsum("rc,rca,crb->ab", f_sky[np.ix_(s, s)], a, a)
    return out


def test_pair_mask_label_range_masks_only_that_observable(ells: np.ndarray) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (5, 20), "g[1]": (8, 12)})
    act = np.stack(
        [
            (ells >= 5) & (ells <= 20),
            (ells >= 8) & (ells <= 12),
            np.ones(len(ells), dtype=bool),
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        np.asarray(cov.pair_mask(ells, LABELS)), act[:, :, None] & act[:, None, :]
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [{"g": (5, 20), "g[1]": (8, 12)}, {"g[1]": (8, 12), "g": (5, 20)}],
    ids=["group-first", "label-first"],
)
def test_resolve_ell_ranges_label_and_group_label_wins(ell_ranges: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    assert cov.resolve_ell_ranges(LABELS) == [(5, 20), (8, 12), (-np.inf, np.inf)]


def test_fisher_group_keys_equal_matching_label_keys(cl_fn: ClFn, theta: dict) -> None:
    by_group = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (4, 25)})
    by_label = ct.GaussianCovariance(
        F_SKY, ell_ranges={"g[0]": (4, 25), "g[1]": (4, 25)}
    )
    np.testing.assert_array_equal(
        ct.fisher(cl_fn, theta, by_group).matrix,
        ct.fisher(cl_fn, theta, by_label).matrix,
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [
        {},
        {"g": (4, 25)},
        {"g": (5, 20), "g[1]": (8, 12), "bbh[0]": (3, 15)},
        {"g[0]": (10, 29), "bbh": (2, 6)},  # disjoint: some multipoles keep one tracer
    ],
    ids=["all", "group", "per-label", "disjoint"],
)
def test_fisher_padded_ranges_equal_sliced_fisher(
    cl_fn: ClFn, theta: dict, ells: np.ndarray, ell_ranges: dict
) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    np.testing.assert_allclose(
        ct.fisher(cl_fn, theta, cov).matrix,
        restricted_fisher(cl_fn, theta, cov, ells),
        rtol=1e-12,
    )


def test_pair_mask_unknown_label_in_present_group_raises(ells: np.ndarray) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g[2]": (5, 20)})
    with pytest.raises(ValueError, match=r"g\[2\]"):
        cov.pair_mask(ells, LABELS)


def test_fisher_unknown_label_in_present_group_raises(cl_fn: ClFn, theta: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g[2]": (5, 20)})
    with pytest.raises(ValueError, match=r"g\[2\]"):
        ct.fisher(cl_fn, theta, cov)


def test_pair_mask_keys_of_absent_group_are_ignored(ells: np.ndarray) -> None:
    cov = ct.GaussianCovariance(
        F_SKY, ell_ranges={"kappa": (8, 500), "kappa[0]": (8, 100)}
    )
    assert np.asarray(cov.pair_mask(ells, LABELS)).all()

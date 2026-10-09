"""Helpers shared by the integrators: term flattening, pair reduction, ℓ map."""

import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest

import corrtracers as ct
from corrtracers.integrate.base import (
    ell_prefactors,
    flatten_terms,
    map_ells,
    pair_spectra,
)


@pytest.fixture
def terms() -> list[list[ct.Term]]:
    """Three observables with two, one and three terms."""
    return [
        [ct.Density(), ct.RSD()],
        [ct.Density()],
        [ct.Density(), ct.Magnification(s=0.4), ct.RSD()],
    ]


def test_flatten_terms_keeps_order_and_observable_index(
    terms: list[list[ct.Term]],
) -> None:
    flat, obs_index = flatten_terms(terms)
    assert flat == tuple(t for obs in terms for t in obs)
    np.testing.assert_array_equal(obs_index, [0, 0, 1, 2, 2, 2])


def test_ell_prefactors_stack_each_term(terms: list[list[ct.Term]]) -> None:
    flat, _ = flatten_terms(terms)
    ells = np.array([2.0, 10.0])
    pref = ell_prefactors(flat, ells)
    assert pref.shape == (2, len(flat))
    np.testing.assert_allclose(pref[:, 1], -1.0)  # RSD
    np.testing.assert_allclose(pref[:, 4], -(5 * 0.4 - 2) * ells * (ells + 1))


def test_pair_spectra_matches_sum_over_term_pairs(terms: list[list[ct.Term]]) -> None:
    _, obs_index = flatten_terms(terms)
    rng = np.random.default_rng(1)
    src = rng.normal(size=(len(obs_index), 50))
    pref = rng.normal(size=len(obs_index))
    weight = rng.uniform(size=50)
    expected = np.zeros((3, 3))
    for a in range(len(obs_index)):
        for b in range(len(obs_index)):
            term_pair = np.sum(weight * pref[a] * src[a] * pref[b] * src[b])
            expected[obs_index[a], obs_index[b]] += term_pair
    got = pair_spectra(
        jnp.asarray(src), jnp.asarray(pref), obs_index, 3, jnp.asarray(weight)
    )
    np.testing.assert_allclose(got, expected, rtol=1e-12)


@pytest.mark.parametrize("ell_batch_size", [1, 4, 100])
def test_map_ells_independent_of_batch_size(ell_batch_size: int) -> None:
    ells = np.arange(2.0, 13.0)
    pref = np.stack([ells, -(ells**2)], axis=1)

    def one_ell(ell: jnp.ndarray, p: jnp.ndarray) -> jnp.ndarray:
        return jnp.outer(p, p) / ell

    expected: npt.NDArray = np.einsum("li,lj->lij", pref, pref) / ells[:, None, None]
    np.testing.assert_allclose(map_ells(one_ell, ells, pref, ell_batch_size), expected)

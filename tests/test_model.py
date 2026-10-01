"""Tests for the per-multipole reduction and slot maps of ``Model``."""

from typing import Callable

import jax
import numpy as np
import pytest

import corrtracers as ct

N_ELL = 23  # not a multiple of the batch sizes below, so lax.map has a remainder

ModelFactory = Callable[..., ct.Model]


@pytest.fixture
def ells() -> np.ndarray:
    return np.arange(2, 2 + N_ELL)


@pytest.fixture
def make_model(ells: np.ndarray) -> ModelFactory:
    """Two galaxy bins and one BBH bin; ``"g"`` precedes ``"bbh"`` (unsorted)."""
    z = np.linspace(1e-3, 2.5, 400)

    def nz(z0: float, sigma: float) -> np.ndarray:
        return np.exp(-0.5 * ((z - z0) / sigma) ** 2)

    def factory(integrator: str = "fftlog", ell_batch_size: int = 8) -> ct.Model:
        if integrator == "limber":
            terms: tuple[ct.Term, ...] = (ct.Density(), ct.Magnification(s=0.3))
            integ = ct.Limber(n_k=256)
        else:
            terms = (ct.Density(), ct.RSD(), ct.PNG())
            integ = ct.FFTLog(n_chi=256)
        tracers = {
            "g": [
                ct.NumberCounts(z, nz(z0, 0.1), terms=terms, bias=ct.bias.Linear(1.5))
                for z0 in (0.5, 1.0)
            ],
            "bbh": [
                ct.NumberCounts(
                    z,
                    nz(0.8, 0.3),
                    terms=(ct.Density(),),
                    bias=ct.bias.Linear(2.0),
                    beam=ct.beam.SkyLocalization(area_deg2=20.0),
                )
            ],
        }
        cosmology = ct.Cosmology(pk=ct.pk.EisensteinHu())
        return ct.Model(tracers, ells, cosmology, integ, ell_batch_size=ell_batch_size)

    return factory


def signal(model: ct.Model) -> np.ndarray:
    return np.asarray(jax.jit(model.cl)(model.default_params()).signal)


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
@pytest.mark.parametrize("ell_batch_size", [1, 7, 100])
def test_cl_any_ell_batch_size_matches_single_batch(
    make_model: ModelFactory, integrator: str, ell_batch_size: int
) -> None:
    reference = signal(make_model(integrator, ell_batch_size=N_ELL))
    np.testing.assert_allclose(
        signal(make_model(integrator, ell_batch_size)), reference, rtol=1e-12, atol=0.0
    )


def test_model_unsorted_groups_slot_obs_follow_insertion_order(
    make_model: ModelFactory,
) -> None:
    model = make_model()
    assert model.labels == ("g[0]", "g[1]", "bbh[0]")
    np.testing.assert_array_equal(model.slot_obs, [0, 0, 0, 1, 1, 1, 2])


def test_model_slot_labels_name_tracer_and_term(make_model: ModelFactory) -> None:
    assert make_model().slot_labels == (
        "g[0].terms[0]",
        "g[0].terms[1]",
        "g[0].terms[2]",
        "g[1].terms[0]",
        "g[1].terms[1]",
        "g[1].terms[2]",
        "bbh[0].terms[0]",
    )


def test_model_slot_terms_follow_tracer_terms(make_model: ModelFactory) -> None:
    kinds = [type(t) for t in make_model().slot_terms]
    assert kinds == [ct.Density, ct.RSD, ct.PNG] * 2 + [ct.Density]


def test_cl_jacfwd_bias_derivative_is_finite_and_nonzero(
    make_model: ModelFactory,
) -> None:
    model = make_model()
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p).signal))(model.default_params())
    db = np.asarray(jac["g"][0]["b"])
    assert db.shape == (N_ELL, 3, 3)
    assert np.all(np.isfinite(db)) and np.any(db != 0.0)


@pytest.mark.parametrize("ell_batch_size", [0, -1])
def test_model_non_positive_ell_batch_size_raises(
    make_model: ModelFactory, ell_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="ell_batch_size"):
        make_model("limber", ell_batch_size)

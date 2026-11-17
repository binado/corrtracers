"""Tests for the per-multipole reduction and slot maps of ``Model``."""

from dataclasses import replace
from typing import Callable

import jax
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, K_RANGE, make_cosmology
from jax import Array
from jax.flatten_util import ravel_pytree

import corrtracers as ct

N_ELL = 23  # not a multiple of the batch sizes below, so lax.map has a remainder

Tracers = dict[str, list[ct.Tracer]]
TracerFactory = Callable[..., Tracers]
ModelFactory = Callable[..., ct.Model]


@pytest.fixture
def ells() -> npt.NDArray:
    return np.arange(2, 2 + N_ELL)


@pytest.fixture
def make_tracers() -> TracerFactory:
    """Two galaxy bins and one BBH bin, inserted unsorted (``"g"`` before ``"bbh"``)."""
    z = np.linspace(1e-3, 2.5, 400)

    def nz(z0: float, sigma: float) -> npt.NDArray:
        return np.exp(-0.5 * ((z - z0) / sigma) ** 2)

    def factory(integrator: str = "fftlog", reverse_terms: bool = False) -> Tracers:
        terms: dict[str, ct.Term]
        if integrator == "limber":
            terms = {
                "density": ct.Density(),
                "magnification": ct.Magnification(s=0.3),
                "rsd": ct.RSD(),
            }
        else:  # inserted unsorted: stored as density, png, rsd
            terms = {
                "density": ct.Density(),
                "rsd": ct.RSD(),
                "png": ct.PNG(bphi=float(ct.bias.universal_bphi(1.5))),
            }
        if reverse_terms:
            terms = dict(reversed(terms.items()))
        return {
            "g": [
                ct.NumberCounts(z, nz(z0, 0.1), terms=terms, bias=ct.bias.Linear(1.5))
                for z0 in (0.5, 1.0)
            ],
            "bbh": [
                ct.NumberCounts(
                    z,
                    nz(0.8, 0.3),
                    terms={"density": ct.Density()},
                    bias=ct.bias.Linear(2.0),
                    beam=ct.beam.SkyLocalization(area_deg2=20.0),
                )
            ],
        }

    return factory


@pytest.fixture
def make_model(ells: npt.NDArray, make_tracers: TracerFactory) -> ModelFactory:
    """Model over ``make_tracers(integrator)``, or over ``tracers`` if given."""

    def factory(
        integrator: str = "fftlog",
        ell_batch_size: int = 8,
        tracers: Tracers | None = None,
    ) -> ct.Model:
        integ = (
            ct.Limber(n_k=256, ell_batch_size=ell_batch_size)
            if integrator == "limber"
            else ct.FFTLog(n_chi=256, ell_batch_size=ell_batch_size)
        )
        if tracers is None:
            tracers = make_tracers(integrator)
        cosmology = make_cosmology
        return ct.Model(
            tracers, ells, cosmology, integ, fiducial=FIDUCIAL, k_range=K_RANGE
        )

    return factory


def signal(model: ct.Model) -> npt.NDArray:
    return np.asarray(jax.jit(model.cl)(model.default_params()).signal)


def reversed_groups(tracers: Tracers) -> Tracers:
    return dict(reversed(tracers.items()))


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
@pytest.mark.parametrize("ell_batch_size", [1, 7, 100])
def test_cl_any_ell_batch_size_matches_single_batch(
    make_model: ModelFactory, integrator: str, ell_batch_size: int
) -> None:
    reference = signal(make_model(integrator, ell_batch_size=N_ELL))
    np.testing.assert_allclose(
        signal(make_model(integrator, ell_batch_size)), reference, rtol=1e-11, atol=0.0
    )


def test_model_dict_tracers_labels_follow_tree_order(
    make_model: ModelFactory,
) -> None:
    assert make_model().labels == ("bbh.0", "g.0", "g.1")


def test_model_dict_tracers_slot_obs_follow_tree_order(
    make_model: ModelFactory,
) -> None:
    np.testing.assert_array_equal(make_model().slot_obs, [0, 1, 1, 1, 2, 2, 2])


def test_model_slot_labels_name_tracer_and_term(make_model: ModelFactory) -> None:
    assert make_model().slot_labels == (
        "bbh.0.terms.density",
        "g.0.terms.density",
        "g.0.terms.png",
        "g.0.terms.rsd",
        "g.1.terms.density",
        "g.1.terms.png",
        "g.1.terms.rsd",
    )


def test_model_slot_terms_follow_tracer_terms(make_model: ModelFactory) -> None:
    kinds = [type(t) for t in make_model().slot_terms]
    assert kinds == [ct.Density] + [ct.Density, ct.PNG, ct.RSD] * 2


def test_model_reversed_term_insertion_same_slot_labels(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    flipped = make_model(tracers=make_tracers(reverse_terms=True))
    assert flipped.slot_labels == make_model().slot_labels


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
def test_cl_reversed_term_insertion_same_signal(
    make_model: ModelFactory, make_tracers: TracerFactory, integrator: str
) -> None:
    flipped = make_model(
        integrator, tracers=make_tracers(integrator, reverse_terms=True)
    )
    np.testing.assert_array_equal(signal(flipped), signal(make_model(integrator)))


def test_tracer_terms_sequence_raises() -> None:
    with pytest.raises(TypeError, match="terms must map names to Terms"):
        ct.CMBLensing(terms=(ct.Lensing(),))  # type: ignore[arg-type]


def test_tracer_terms_non_term_value_raises() -> None:
    with pytest.raises(TypeError, match=r"terms\['lensing'\] must be a Term"):
        ct.CMBLensing(terms={"lensing": 1.0})  # type: ignore[dict-item]


def test_model_reversed_group_insertion_same_slot_labels(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    flipped = make_model(tracers=reversed_groups(make_tracers()))
    assert flipped.slot_labels == make_model().slot_labels


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
def test_cl_reversed_group_insertion_same_signal(
    make_model: ModelFactory, make_tracers: TracerFactory, integrator: str
) -> None:
    flipped = make_model(integrator, tracers=reversed_groups(make_tracers(integrator)))
    np.testing.assert_array_equal(signal(flipped), signal(make_model(integrator)))


def test_cl_tracers_rebuilt_by_tree_map_same_signal(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    # tree.map returns dicts with sorted keys, whatever the insertion order.
    rebuilt = jax.tree.map(
        lambda t: t, make_tracers(), is_leaf=lambda x: isinstance(x, ct.Tracer)
    )
    np.testing.assert_array_equal(
        signal(make_model(tracers=rebuilt)), signal(make_model())
    )


def test_fisher_reversed_group_insertion_same_matrix(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    cov = ct.GaussianCovariance(
        f_sky={"g": 0.4, "bbh": 1.0}, ell_ranges={"bbh": (2, 15), "g.1": (5, 20)}
    )

    def fisher(model: ct.Model) -> Array:
        return ct.fisher(model.cl, model.default_params(), cov)

    reference = fisher(make_model("limber"))
    flipped = fisher(
        make_model("limber", tracers=reversed_groups(make_tracers("limber")))
    )
    np.testing.assert_allclose(flipped, reference, rtol=1e-12)


def test_cl_jacfwd_bias_derivative_is_finite_and_nonzero(
    make_model: ModelFactory,
) -> None:
    model = make_model()
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p).signal))(model.default_params())
    db = np.asarray(jac["tracers"]["g"][0]["b"])
    assert db.shape == (N_ELL, 3, 3)
    assert np.all(np.isfinite(db)) and np.any(db != 0.0)


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
def test_cl_reverse_mode_grad_matches_jacfwd(
    make_model: ModelFactory, integrator: str
) -> None:
    """Reverse mode through the checkpointed multipole map equals forward mode."""
    model = make_model(integrator, ell_batch_size=7)
    params = model.default_params()
    weights = np.random.default_rng(0).normal(size=(N_ELL, 3, 3))

    def scalar(p: dict) -> jax.Array:
        return (model.cl(p).signal * weights).sum()

    grad, _ = ravel_pytree(jax.jit(jax.grad(scalar))(params))
    fwd, _ = ravel_pytree(jax.jit(jax.jacfwd(scalar))(params))
    assert np.any(grad != 0.0)
    np.testing.assert_allclose(
        grad, fwd, rtol=1e-9, atol=1e-12 * float(np.abs(fwd).max())
    )


@pytest.mark.parametrize("integrator", [ct.Limber, ct.FFTLog])
@pytest.mark.parametrize("ell_batch_size", [0, -1])
def test_integrator_non_positive_ell_batch_size_raises(
    integrator: type[ct.Limber] | type[ct.FFTLog], ell_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="ell_batch_size"):
        integrator(ell_batch_size=ell_batch_size)


def distinct_bias_params(model: ct.Model) -> dict:
    """Different bias per bin, so a misaligned params mapping changes the result."""
    params = model.default_params()
    for entry, b in zip(params["tracers"]["g"], (1.3, 1.7)):
        entry["b"] = b
    params["tracers"]["bbh"][0]["b"] = 2.0
    return params


def sum_slots(model: ct.Model, slot_spectra: npt.NDArray) -> npt.NDArray:
    """Sum ``(n_ell, n_slots, n_slots)`` over the slots of each observable."""
    mix = np.zeros((len(model.labels), len(model.slot_labels)))
    mix[model.slot_obs, np.arange(len(model.slot_labels))] = 1.0
    return np.einsum("ia,lab,jb->lij", mix, slot_spectra, mix)


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
def test_cl_slots_summed_per_observable_matches_cl(
    make_model: ModelFactory, integrator: str
) -> None:
    model = make_model(integrator)
    params = distinct_bias_params(model)
    expected = np.asarray(jax.jit(model.cl)(params).signal)
    slots = np.asarray(jax.jit(model.cl_slots)(params).signal)
    assert slots.shape == (N_ELL, len(model.slot_labels), len(model.slot_labels))
    np.testing.assert_allclose(
        sum_slots(model, slots), expected, rtol=0.0, atol=1e-12 * np.abs(expected).max()
    )


def test_cl_slots_labels_are_slot_labels(make_model: ModelFactory) -> None:
    model = make_model()
    assert model.cl_slots(model.default_params()).labels == model.slot_labels


def test_cl_slots_noise_is_zero_when_tracers_have_noise(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    noisy = jax.tree.map(
        lambda t: replace(t, noise=ct.noise.Shot(n_bar=1e6)),
        make_tracers(),
        is_leaf=lambda x: isinstance(x, ct.Tracer),
    )
    model = make_model(tracers=noisy)
    params = model.default_params()
    assert np.all(np.asarray(model.cl(params).noise) > 0)
    noise = np.asarray(model.cl_slots(params).noise)
    assert noise.shape == (N_ELL, len(model.slot_labels))
    assert not np.any(noise)


def is_tracer(x: object) -> bool:
    return isinstance(x, ct.Tracer)


def test_model_mixed_tree_labels_from_paths(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    g = make_tracers("limber")["g"]
    tracers = {"lsst": g, "cmb": ct.CMBLensing()}
    assert make_model("limber", tracers=tracers).labels == (
        "cmb",
        "lsst.0",
        "lsst.1",
    )


def test_model_nested_tuple_tree_labels_from_paths(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    g = make_tracers("limber")["g"]
    tracers = {"a": {"x": g[0], "y": (g[1], ct.CMBLensing())}}
    model = make_model("limber", tracers=tracers)
    assert model.labels == ("a.x", "a.y.0", "a.y.1")
    assert model.slot_labels[0] == "a.x.terms.density"


def test_model_default_params_tracers_mirror_tree(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    g = make_tracers("limber")["g"]
    tracers = {"lsst": g, "cmb": ct.CMBLensing()}
    model = make_model("limber", tracers=tracers)
    params = model.default_params()
    assert set(params) == {"cosmo", "fNL", "tracers"}
    assert set(params["tracers"]) == {"cmb", "lsst"}
    assert params["tracers"]["cmb"] == ct.CMBLensing().default_params()
    assert params["tracers"]["lsst"] == [t.default_params() for t in g]


def test_model_cosmo_is_a_valid_tracer_group_name(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    tracers = {"cosmo": make_tracers("limber")["g"]}
    model = make_model("limber", tracers=tracers)
    assert model.labels == ("cosmo.0", "cosmo.1")
    assert signal(model).shape == (N_ELL, 2, 2)


def test_cl_mixed_tree_matches_dict_of_lists_on_shared_block(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    base = make_tracers("limber")
    renamed = make_model("limber", tracers={"lsst": base["g"], "bbh": base["bbh"]})
    original = make_model("limber")
    # Same tracers, same sorted order (bbh, g/lsst): identical signal.
    np.testing.assert_array_equal(signal(renamed), signal(original))


def test_model_params_structure_mismatch_raises(make_model: ModelFactory) -> None:
    model = make_model("limber")
    params = model.default_params()
    params["tracers"]["g"] = params["tracers"]["g"][:1]
    with pytest.raises(ValueError):
        model.cl(params)


def test_model_bare_root_tracer_raises(make_model: ModelFactory) -> None:
    with pytest.raises(ValueError, match="label"):
        make_model("limber", tracers=ct.CMBLensing())  # type: ignore[arg-type]


def test_model_non_tracer_leaf_raises(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    tracers = {**make_tracers("limber"), "oops": 1.0}
    with pytest.raises(TypeError, match="oops"):
        make_model("limber", tracers=tracers)  # type: ignore[arg-type]


def test_model_no_tracers_raises(make_model: ModelFactory) -> None:
    with pytest.raises(ValueError, match="at least one"):
        make_model("limber", tracers={})


@pytest.mark.parametrize("bad_key", ["", "lsst.g", "g[0]", "g]", "g*", "lsst g", "g-0"])
def test_model_invalid_dict_key_in_tracers_raises(
    make_model: ModelFactory, bad_key: str
) -> None:
    with pytest.raises(ValueError, match="pytree dict key"):
        make_model("limber", tracers={bad_key: ct.CMBLensing()})


def test_model_non_string_dict_key_in_tracers_raises(make_model: ModelFactory) -> None:
    with pytest.raises(TypeError, match="pytree dict keys must be strings"):
        make_model("limber", tracers={0: ct.CMBLensing()})  # type: ignore[arg-type]

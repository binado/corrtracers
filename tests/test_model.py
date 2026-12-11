"""Tests for the per-multipole reduction and slot maps of ``Model``."""

from dataclasses import replace
from typing import Callable

import jax
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, make_cosmology
from jax.flatten_util import ravel_pytree

import ellx

N_ELL = 23  # not a multiple of the batch sizes below, so lax.map has a remainder

Tracers = list[ellx.Tracer]
TracerFactory = Callable[..., Tracers]
ModelFactory = Callable[..., ellx.Model]


@pytest.fixture
def ells() -> npt.NDArray:
    return np.arange(2, 2 + N_ELL)


@pytest.fixture
def make_tracers() -> TracerFactory:
    """Two galaxy bins (``g_0``, ``g_1``) and one BBH bin (``bbh_0``), in that order."""
    z = np.linspace(1e-3, 2.5, 400)
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl

    def nz(z0: float, sigma: float) -> npt.NDArray:
        return np.exp(-0.5 * ((z - z0) / sigma) ** 2)

    def factory(integrator: str = "fftlog") -> Tracers:
        switches: dict[str, bool | float]
        if integrator == "limber":
            switches = {"magnification": 0.3, "rsd": True}
        else:
            switches = {"rsd": True, "png": float(ellx.bias.universal_bphi(1.5))}
        return [
            *(
                ellx.galaxy_clustering(
                    f"g_{i}", z, nz(z0, 0.1), ellx.bias.Linear(1.5), **switches
                )
                for i, z0 in enumerate((0.5, 1.0))
            ),
            ellx.gw_cbc_clustering(
                "bbh_0", dl, ndl, ellx.bias.Linear(2.0), area_deg2=20.0
            ),
        ]

    return factory


@pytest.fixture
def make_model(ells: npt.NDArray, make_tracers: TracerFactory) -> ModelFactory:
    """Model over ``make_tracers(integrator)``, or over ``tracers`` if given."""

    def factory(
        integrator: str = "fftlog",
        ell_batch_size: int = 8,
        tracers: Tracers | None = None,
        zmax: float = 3.0,
    ) -> ellx.Model:
        integ = (
            ellx.Limber(n_k=256, ell_batch_size=ell_batch_size, zmax=zmax)
            if integrator == "limber"
            else ellx.FFTLog(n_chi=256, ell_batch_size=ell_batch_size, zmax=zmax)
        )
        if tracers is None:
            tracers = make_tracers(integrator)
        cosmology = make_cosmology
        return ellx.Model(tracers, ells, cosmology, integ, fiducial=FIDUCIAL)

    return factory


def signal(model: ellx.Model) -> npt.NDArray:
    return np.asarray(jax.jit(model.cl)(model.default_params()).signal)


@pytest.mark.parametrize("integrator", ["limber", "fftlog"])
@pytest.mark.parametrize("ell_batch_size", [1, 7, 100])
def test_cl_any_ell_batch_size_matches_single_batch(
    make_model: ModelFactory, integrator: str, ell_batch_size: int
) -> None:
    reference = signal(make_model(integrator, ell_batch_size=N_ELL))
    np.testing.assert_allclose(
        signal(make_model(integrator, ell_batch_size)), reference, rtol=1e-11, atol=0.0
    )


def test_model_labels_follow_sequence_order(make_model: ModelFactory) -> None:
    assert make_model().labels == ("g_0", "g_1", "bbh_0")


def test_model_labels_reversed_sequence_reverses_labels(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    model = make_model(tracers=make_tracers()[::-1])
    assert model.labels == ("bbh_0", "g_1", "g_0")


def test_model_slot_obs_follow_sequence_order(make_model: ModelFactory) -> None:
    np.testing.assert_array_equal(make_model().slot_obs, [0, 0, 0, 1, 1, 1, 2])


def test_model_slot_labels_name_tracer_and_term(make_model: ModelFactory) -> None:
    assert make_model().slot_labels == (
        "g_0.density",
        "g_0.png",
        "g_0.rsd",
        "g_1.density",
        "g_1.png",
        "g_1.rsd",
        "bbh_0.density",
    )


def test_model_slot_terms_follow_tracer_terms(make_model: ModelFactory) -> None:
    assert make_model().slot_terms == ("density", "png", "rsd") * 2 + ("density",)


def test_cl_reordered_tracers_permute_signal(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    flipped = signal(make_model("limber", tracers=make_tracers("limber")[::-1]))
    reference = signal(make_model("limber"))
    np.testing.assert_allclose(flipped, reference[:, ::-1, ::-1], rtol=1e-12)


def test_cl_jacfwd_bias_derivative_is_finite_and_nonzero(
    make_model: ModelFactory,
) -> None:
    model = make_model()
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p).signal))(model.default_params())
    db = np.asarray(jac["tracers"]["g_0"]["b"])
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


@pytest.mark.parametrize("integrator", [ellx.Limber, ellx.FFTLog])
@pytest.mark.parametrize("ell_batch_size", [0, -1])
def test_integrator_non_positive_ell_batch_size_raises(
    integrator: type[ellx.Limber] | type[ellx.FFTLog], ell_batch_size: int
) -> None:
    with pytest.raises(ValueError, match="ell_batch_size"):
        integrator(zmax=3.0, ell_batch_size=ell_batch_size)


@pytest.mark.parametrize("integrator", [ellx.Limber, ellx.FFTLog])
@pytest.mark.parametrize(
    ("zmin", "zmax"), [(1.0, 1.0), (2.0, 1.0), (0.0, 1.0), (-1.0, 1.0)]
)
def test_integrator_invalid_redshift_range_raises(
    integrator: type[ellx.Limber] | type[ellx.FFTLog], zmin: float, zmax: float
) -> None:
    with pytest.raises(ValueError, match="zmin < zmax"):
        integrator(zmin=zmin, zmax=zmax)


@pytest.mark.parametrize("integrator", [ellx.Limber, ellx.FFTLog])
def test_integrator_without_zmax_raises(
    integrator: type[ellx.Limber] | type[ellx.FFTLog],
) -> None:
    with pytest.raises(TypeError, match="zmax"):
        integrator()  # type: ignore[call-arg]


def distinct_bias_params(model: ellx.Model) -> dict:
    """Different bias per bin, so a misaligned params mapping changes the result."""
    params = model.default_params()
    for label, b in zip(("g_0", "g_1", "bbh_0"), (1.3, 1.7, 2.0)):
        params["tracers"][label]["b"] = b
    return params


def sum_slots(model: ellx.Model, slot_spectra: npt.NDArray) -> npt.NDArray:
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
    labels = model.cl_slots(model.default_params()).labels
    assert labels == model.slot_labels
    assert labels[0] == "g_0.density"


def test_cl_slots_noise_is_zero_when_tracers_have_noise(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    noisy = [replace(t, noise=ellx.noise.Shot(n_bar=1e6)) for t in make_tracers()]
    model = make_model(tracers=noisy)
    params = model.default_params()
    assert np.all(np.asarray(model.cl(params).noise) > 0)
    noise = np.asarray(model.cl_slots(params).noise)
    assert noise.shape == (N_ELL, len(model.slot_labels))
    assert not np.any(noise)


def test_model_default_params_tracers_keyed_by_label(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    g = make_tracers("limber")[:2]
    cmb = ellx.cmb_lensing("cmb")
    model = make_model("limber", tracers=[*g, cmb], zmax=1090.0)
    params = model.default_params()
    assert set(params) == {"cosmo", "fNL", "tracers"}
    assert list(params["tracers"]) == ["g_0", "g_1", "cmb"]
    assert params["tracers"]["cmb"] == cmb.default_params()
    assert params["tracers"]["g_0"] == g[0].default_params()


def test_model_label_cosmo_is_valid(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    g = replace(make_tracers("limber")[0], label="cosmo")
    model = make_model("limber", tracers=[g], zmax=1090.0)
    assert model.labels == ("cosmo",)
    assert signal(model).shape == (N_ELL, 1, 1)


def test_model_default_params_round_trip_to_fisher_names(
    make_model: ModelFactory,
) -> None:
    model = make_model("limber")
    params = model.default_params()
    cl = jax.jit(model.cl)(params)
    assert cl.labels == ("g_0", "g_1", "bbh_0")
    names = ellx.path_names(params)
    assert "tracers.g_0.b" in names
    assert "tracers.bbh_0.b" in names
    pytest.importorskip("fimx")
    matrix = ellx.to_fimx(np.eye(len(names)), names)
    assert "tracers.g_0.b" in list(matrix.coords["row"].values)


def test_model_params_missing_label_raises(make_model: ModelFactory) -> None:
    model = make_model("limber")
    params = model.default_params()
    del params["tracers"]["g_1"]
    with pytest.raises(KeyError, match="g_1"):
        model.cl(params)


def test_model_params_extra_label_raises(make_model: ModelFactory) -> None:
    model = make_model("limber")
    params = model.default_params()
    params["tracers"]["stray"] = {}
    with pytest.raises(KeyError, match="stray"):
        model.cl(params)


def test_model_duplicate_labels_raise(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    first, second, _ = make_tracers("limber")
    with pytest.raises(ValueError, match="duplicate.*g_0"):
        make_model("limber", tracers=[first, replace(second, label="g_0")])


def test_model_non_tracer_element_raises(
    make_model: ModelFactory, make_tracers: TracerFactory
) -> None:
    with pytest.raises(TypeError, match="float"):
        make_model("limber", tracers=[*make_tracers("limber"), 1.0])  # type: ignore[list-item]


def test_model_no_tracers_raises(make_model: ModelFactory) -> None:
    with pytest.raises(ValueError, match="at least one"):
        make_model("limber", tracers=[])


BAD_LABELS = ["", "lsst.g", "g[0]", "g]", "g*", "lsst g", "g-0"]


@pytest.mark.parametrize("bad_label", BAD_LABELS)
def test_model_invalid_label_raises(
    make_model: ModelFactory, make_tracers: TracerFactory, bad_label: str
) -> None:
    tracer = replace(make_tracers("limber")[0], label=bad_label)
    with pytest.raises(ValueError, match="label"):
        make_model("limber", tracers=[tracer])


@pytest.mark.parametrize("bad_label", BAD_LABELS)
def test_factory_invalid_label_raises(bad_label: str) -> None:
    with pytest.raises(ValueError, match="label"):
        ellx.cmb_lensing(bad_label)


class CountingBackground:
    """Background that counts its ``redshift_at_comoving_distance`` calls."""

    def __init__(self, background, counts: dict[str, int]) -> None:
        self._background = background
        self._counts = counts

    def redshift_at_comoving_distance(self, chi):
        self._counts["redshift_at_comoving_distance"] += 1
        return self._background.redshift_at_comoving_distance(chi)

    def __getattr__(self, name: str):
        return getattr(self._background, name)


class CountingPerturbations:
    """Perturbations that count their growth calls and their background's inversions."""

    def __init__(self, perturbations, counts: dict[str, int]) -> None:
        self._perturbations = perturbations
        self._counts = counts
        self.background = CountingBackground(perturbations.background, counts)

    def growth_function(self, z, *, k=None):
        self._counts["growth_function"] += 1
        return self._perturbations.growth_function(z, k=k)

    def growth_rate(self, z, *, k=None):
        self._counts["growth_rate"] += 1
        return self._perturbations.growth_rate(z, k=k)

    def __getattr__(self, name: str):
        return getattr(self._perturbations, name)


@pytest.mark.parametrize("copies", [1, 4])
@pytest.mark.parametrize(
    ("integrator", "n_grids"),
    [
        (ellx.Limber(n_k=64, n_chi=64, zmax=3.0), 1),
        (ellx.FFTLog(n_chi=64, zmax=3.0), 1),
        (
            ellx.Hybrid(
                low=ellx.FFTLog(n_chi=64, zmax=3.0),
                high=ellx.Limber(n_k=64, n_chi=64, zmax=3.0),
                ell_split=10.0,
            ),
            2,
        ),
    ],
    ids=["limber", "fftlog", "hybrid"],
)
def test_cl_evaluates_radial_cosmology_once_per_grid_for_any_number_of_tracers(
    ells: npt.NDArray,
    make_tracers: TracerFactory,
    integrator: ellx.integrate.base.Integrator,
    n_grids: int,
    copies: int,
) -> None:
    tracers = [
        replace(t, label=f"{t.label}_{c}")
        for c in range(copies)
        for t in make_tracers()
    ]
    counts = {
        "redshift_at_comoving_distance": 0,
        "growth_function": 0,
        "growth_rate": 0,
    }
    model = ellx.Model(
        tracers,
        ells,
        lambda p: CountingPerturbations(make_cosmology(p), counts),
        integrator,
        fiducial=FIDUCIAL,
    )
    counts.update(dict.fromkeys(counts, 0))
    jax.make_jaxpr(model.cl)(model.default_params())
    assert counts == dict.fromkeys(counts, n_grids)

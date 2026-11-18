"""Tests for ``DistanceCounts``, number counts binned in luminosity distance."""

from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, K_RANGE, make_cosmology
from cosmograd import Perturbations

import corrtracers as ct

StateFactory = Callable[..., Perturbations]
DistanceFactory = Callable[..., ct.DistanceCounts]


@pytest.fixture
def ells() -> npt.NDArray:
    return np.arange(2, 40)


@pytest.fixture
def cosmology() -> Callable:
    return make_cosmology


@pytest.fixture
def z() -> npt.NDArray:
    return np.linspace(1e-3, 3.0, 3000)


@pytest.fixture
def dl() -> npt.NDArray:
    """Luminosity-distance grid in Mpc."""
    return np.geomspace(100.0, 3.0e4, 2000)


@pytest.fixture
def chi() -> jax.Array:
    """Fine :math:`\\chi` grid (Mpc) well past the distance bin."""
    return jnp.asarray(np.linspace(1.0, 8000.0, 40_000))


@pytest.fixture
def state_at(cosmology: Callable) -> StateFactory:
    """Native perturbations at the explicit fiducial with some parameters overridden."""

    def factory(**cosmo: float) -> Perturbations:
        params = {k: jnp.asarray(v) for k, v in {**FIDUCIAL, **cosmo}.items()}
        return cosmology(params)

    return factory


@pytest.fixture
def fiducial_dl_of_z(z: npt.NDArray, state_at: StateFactory) -> npt.NDArray:
    """Fiducial :math:`d_L(z) = (1 + z)\\chi(z)` on ``z``."""
    return (1.0 + z) * np.asarray(
        state_at().background.comoving_distance(jnp.asarray(z))
    )


@pytest.fixture
def ndl(
    z: npt.NDArray, fiducial_dl_of_z: npt.NDArray
) -> Callable[[npt.NDArray], npt.NDArray]:
    """A bin log-normal in :math:`d_L`, centred on the fiducial :math:`d_L(z = 0.8)`."""
    centre = float(np.interp(0.8, z, fiducial_dl_of_z))

    def fn(dl: npt.NDArray) -> npt.NDArray:
        return np.exp(-0.5 * (np.log(dl / centre) / 0.1) ** 2) / dl

    return fn


@pytest.fixture
def make_distance_tracer(
    dl: npt.NDArray, ndl: Callable[[npt.NDArray], npt.NDArray]
) -> DistanceFactory:
    def factory(**terms: bool | float) -> ct.DistanceCounts:
        return ct.gw_cbc_clustering(dl, ndl(dl), ct.bias.Linear(2.0), **terms)

    return factory


@pytest.fixture
def redshift_twin(
    z: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> ct.NumberCounts:
    r"""``NumberCounts`` with :math:`n(z) = n(d_L(z))\, dd_L/dz` frozen at the fiducial."""
    nz = ndl(fiducial_dl_of_z) * np.gradient(fiducial_dl_of_z, z)
    return ct.galaxy_clustering(z, nz, ct.bias.Linear(2.0))


@pytest.fixture
def galaxies(z: npt.NDArray) -> ct.NumberCounts:
    return ct.galaxy_clustering(
        z, np.exp(-0.5 * ((z - 0.8) / 0.05) ** 2), ct.bias.Linear(1.5)
    )


@pytest.fixture
def model(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ct.NumberCounts,
    make_distance_tracer: DistanceFactory,
    redshift_twin: ct.NumberCounts,
) -> ct.Model:
    """Galaxies, the distance tracer and its fiducial redshift-space twin."""
    tracers = {
        "g": [galaxies],
        "gw": [make_distance_tracer()],
        "nc": [redshift_twin],
    }
    return ct.Model(
        tracers,
        ells,
        cosmology,
        ct.Limber(n_chi=2048, zmax=3.0),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )


@pytest.mark.parametrize(
    ("distance_pair", "twin_pair"),
    [
        (("gw.0", "gw.0"), ("nc.0", "nc.0")),
        (("g.0", "gw.0"), ("g.0", "nc.0")),
    ],
    ids=["auto", "cross"],
)
def test_distance_counts_cl_at_fiducial_matches_redshift_twin(
    model: ct.Model, distance_pair: tuple[str, str], twin_pair: tuple[str, str]
) -> None:
    cl = jax.jit(model.cl)(model.default_params())
    np.testing.assert_allclose(cl[distance_pair], cl[twin_pair], rtol=2e-3)


@pytest.mark.parametrize("h", [0.64, 0.6736, 0.71])
def test_distance_counts_selection_any_h_integrates_to_one(
    h: float,
    chi: jax.Array,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    cosmology = state_at(h=h)
    sel = make_distance_tracer().selection(
        chi, cosmology.background.redshift_at_comoving_distance(chi), cosmology
    )
    assert float(jnp.trapezoid(sel, chi)) == pytest.approx(1.0, rel=1e-3)


def test_distance_counts_selection_lower_h_moves_window_outward(
    chi: jax.Array, state_at: StateFactory, make_distance_tracer: DistanceFactory
) -> None:
    """A fixed :math:`d_L` sits at a larger :math:`\\chi` for smaller :math:`h`."""
    tracer = make_distance_tracer()

    def mean_chi(h: float) -> float:
        cosmology = state_at(h=h)
        sel = tracer.selection(
            chi, cosmology.background.redshift_at_comoving_distance(chi), cosmology
        )
        return float(jnp.trapezoid(chi * sel, chi) / jnp.trapezoid(sel, chi))

    assert mean_chi(0.64) > mean_chi(0.6736) > mean_chi(0.71)


def test_distance_counts_h_derivative_differs_from_redshift_twin(
    model: ct.Model,
) -> None:
    """The galaxy cross-spectrum also responds to :math:`h` through the moving window."""

    def cross(p: dict) -> jax.Array:
        cl = model.cl(p)
        return jnp.stack([cl["g.0", "gw.0"], cl["g.0", "nc.0"]])

    jac = jax.jit(jax.jacfwd(cross))(model.default_params())
    d_gw, d_twin = np.asarray(jac["cosmo"]["h"])
    assert np.max(np.abs(d_gw - d_twin)) > 0.1 * np.max(np.abs(d_twin))


def test_distance_counts_h_derivative_is_finite(model: ct.Model) -> None:
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p)["g.0", "gw.0"]))(
        model.default_params()
    )
    assert np.all(np.isfinite(np.asarray(jac["cosmo"]["h"])))


def test_model_chi_range_equals_comoving_distances_of_integrator_redshifts(
    ells: npt.NDArray,
    cosmology: Callable,
    state_at: StateFactory,
    galaxies: ct.NumberCounts,
) -> None:
    model = ct.Model(
        {"g": [galaxies]},
        ells,
        cosmology,
        ct.Limber(zmin=1e-2, zmax=3.0),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    expected = np.asarray(
        state_at().background.comoving_distance(jnp.asarray([1e-2, 3.0]))
    )
    np.testing.assert_allclose(model.chi_range, expected, rtol=1e-12)


@pytest.mark.parametrize("tracer_name", ["galaxies", "distance"])
def test_model_window_unfinished_at_zmax_raises(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ct.NumberCounts,
    make_distance_tracer: DistanceFactory,
    tracer_name: str,
) -> None:
    tracers = {"galaxies": galaxies, "distance": make_distance_tracer()}
    with pytest.raises(ValueError, match="raise the integrator's zmax"):
        ct.Model(
            {"x": tracers[tracer_name]},
            ells,
            cosmology,
            ct.Limber(zmax=0.9),
            fiducial=FIDUCIAL,
            k_range=K_RANGE,
        )


def test_distance_counts_with_redshift_space_terms_gives_positive_auto_cl(
    ells: npt.NDArray,
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
) -> None:
    tracer = make_distance_tracer(rsd=True, magnification=0.3)
    model = ct.Model(
        {"gw": [tracer]},
        ells,
        cosmology,
        ct.Limber(n_chi=1024, zmax=3.0),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    cl = jax.jit(model.cl)(model.default_params())
    assert np.all(np.asarray(cl["gw.0", "gw.0"]) > 0)


def test_gw_cbc_clustering_area_deg2_damps_signal_only(
    ells: npt.NDArray,
    cosmology: Callable,
    galaxies: ct.NumberCounts,
    dl: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> None:
    area_deg2 = 25.0
    noise = ct.noise.Shot(n_bar=1e5)
    undamped = ct.gw_cbc_clustering(dl, ndl(dl), ct.bias.Linear(2.0), noise=noise)
    damped = ct.gw_cbc_clustering(
        dl, ndl(dl), ct.bias.Linear(2.0), noise=noise, area_deg2=area_deg2
    )
    model = ct.Model(
        {"g": galaxies, "u": undamped, "d": damped},
        ells,
        cosmology,
        ct.Limber(n_chi=1024, zmax=3.0),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    cl = jax.jit(model.cl)(model.default_params())
    area_sr = area_deg2 * (np.pi / 180.0) ** 2
    beam = np.exp(-ells * (ells + 1.0) / (np.pi**1.5 / area_sr))
    i_g, i_u, i_d = (model.labels.index(k) for k in ("g", "u", "d"))
    np.testing.assert_allclose(
        cl.signal[:, i_d, i_d], cl.signal[:, i_u, i_u] * beam**2, rtol=1e-12
    )
    np.testing.assert_allclose(
        cl.signal[:, i_g, i_d], cl.signal[:, i_g, i_u] * beam, rtol=1e-12
    )
    np.testing.assert_array_equal(cl.noise[:, i_d], cl.noise[:, i_u])

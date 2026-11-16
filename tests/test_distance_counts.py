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
    def factory(terms: dict[str, ct.Term] | None = None) -> ct.DistanceCounts:
        return ct.DistanceCounts(
            dl,
            ndl(dl),
            terms=terms or {"density": ct.Density()},
            bias=ct.bias.Linear(2.0),
        )

    return factory


@pytest.fixture
def redshift_twin(
    z: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    ndl: Callable[[npt.NDArray], npt.NDArray],
) -> ct.NumberCounts:
    r"""``NumberCounts`` with :math:`n(z) = n(d_L(z))\, dd_L/dz` frozen at the fiducial."""
    nz = ndl(fiducial_dl_of_z) * np.gradient(fiducial_dl_of_z, z)
    return ct.NumberCounts(
        z, nz, terms={"density": ct.Density()}, bias=ct.bias.Linear(2.0)
    )


@pytest.fixture
def galaxies(z: npt.NDArray) -> ct.NumberCounts:
    return ct.NumberCounts(
        z,
        np.exp(-0.5 * ((z - 0.8) / 0.05) ** 2),
        terms={"density": ct.Density()},
        bias=ct.bias.Linear(1.5),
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
        ct.Limber(n_chi=2048),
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
    state = state_at(h=h)
    sel = make_distance_tracer().selection(
        chi, state.background.redshift_at_comoving_distance(chi), state
    )
    assert float(jnp.trapezoid(sel, chi)) == pytest.approx(1.0, rel=1e-3)


def test_distance_counts_selection_lower_h_moves_window_outward(
    chi: jax.Array, state_at: StateFactory, make_distance_tracer: DistanceFactory
) -> None:
    """A fixed :math:`d_L` sits at a larger :math:`\\chi` for smaller :math:`h`."""
    tracer = make_distance_tracer()

    def mean_chi(h: float) -> float:
        state = state_at(h=h)
        sel = tracer.selection(
            chi, state.background.redshift_at_comoving_distance(chi), state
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


def test_model_chi_range_with_distance_counts_covers_support_with_margin(
    ells: npt.NDArray,
    cosmology: Callable,
    z: npt.NDArray,
    fiducial_dl_of_z: npt.NDArray,
    state_at: StateFactory,
    make_distance_tracer: DistanceFactory,
) -> None:
    tracer = make_distance_tracer()
    model = ct.Model(
        {"gw": [tracer]},
        ells,
        cosmology,
        ct.Limber(),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    z_edge = np.interp(tracer.dl_max, fiducial_dl_of_z, z)
    chi_edge = float(state_at().background.comoving_distance(jnp.asarray(z_edge)))
    assert model.chi_range[1] > 1.1 * chi_edge


def test_model_chi_range_with_redshift_tracers_ends_at_z_max(
    ells: npt.NDArray,
    cosmology: Callable,
    state_at: StateFactory,
    galaxies: ct.NumberCounts,
) -> None:
    model = ct.Model(
        {"g": [galaxies]},
        ells,
        cosmology,
        ct.Limber(),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    expected = float(
        state_at().background.comoving_distance(jnp.asarray(galaxies.z_max))
    )
    assert model.chi_range[1] == pytest.approx(expected, rel=1e-12)


def test_distance_counts_with_redshift_space_terms_gives_positive_auto_cl(
    ells: npt.NDArray,
    cosmology: Callable,
    make_distance_tracer: DistanceFactory,
) -> None:
    tracer = make_distance_tracer(
        {
            "density": ct.Density(),
            "rsd": ct.RSD(),
            "magnification": ct.Magnification(s=0.3),
        }
    )
    model = ct.Model(
        {"gw": [tracer]},
        ells,
        cosmology,
        ct.Limber(n_chi=1024),
        fiducial=FIDUCIAL,
        k_range=K_RANGE,
    )
    cl = jax.jit(model.cl)(model.default_params())
    assert np.all(np.asarray(cl["gw.0", "gw.0"]) > 0)

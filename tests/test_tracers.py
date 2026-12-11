"""Tracer term switches, per-term functions and the term checks of ``Model``."""

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from conftest import FIDUCIAL, make_cosmology
from cosmograd import Perturbations

import ellx

TRACER_NAMES = ["galaxies", "distance", "shear", "cmb", "velocity"]


@pytest.fixture
def z() -> npt.NDArray:
    return np.linspace(1e-3, 2.5, 400)


@pytest.fixture
def nz(z: npt.NDArray) -> npt.NDArray:
    return np.exp(-0.5 * ((z - 0.8) / 0.1) ** 2)


@pytest.fixture
def cosmology() -> Perturbations:
    return make_cosmology(FIDUCIAL)


@pytest.fixture
def tracer_zoo(z: npt.NDArray, nz: npt.NDArray) -> dict[str, ellx.Tracer]:
    """One tracer of every kind, the number counts with all terms switched on."""
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl
    bias = ellx.bias.Linear(1.5)
    return {
        "galaxies": ellx.galaxy_clustering(
            "galaxies", z, nz, bias, rsd=True, magnification=0.3, png=2.0
        ),
        "distance": ellx.gw_cbc_clustering(
            "distance", dl, ndl, bias, rsd=True, magnification=0.2
        ),
        "shear": ellx.weak_lensing("shear", z, nz),
        "cmb": ellx.cmb_lensing("cmb"),
        "velocity": ellx.peculiar_velocity("velocity", z, nz),
    }


@pytest.mark.parametrize(
    ("switches", "expected"),
    [
        ({}, ("density",)),
        ({"rsd": True}, ("density", "rsd")),
        ({"density": False, "rsd": True}, ("rsd",)),
        (
            {"magnification": 0.3, "png": 2.0, "rsd": True},
            ("density", "magnification", "png", "rsd"),
        ),
    ],
)
def test_galaxy_clustering_switches_give_sorted_enabled_terms(
    z: npt.NDArray,
    nz: npt.NDArray,
    switches: dict[str, bool | float],
    expected: tuple[str, ...],
) -> None:
    tracer = ellx.galaxy_clustering("g", z, nz, ellx.bias.Linear(1.5), **switches)
    assert tracer.terms == expected


def test_galaxy_clustering_without_any_term_raises(
    z: npt.NDArray, nz: npt.NDArray
) -> None:
    with pytest.raises(ValueError, match="at least one term"):
        ellx.galaxy_clustering("g", z, nz, ellx.bias.Linear(1.5), density=False)


@pytest.mark.parametrize("name", TRACER_NAMES)
def test_tracer_windows_keys_match_terms(
    tracer_zoo: dict[str, ellx.Tracer], cosmology: Perturbations, name: str
) -> None:
    tracer = tracer_zoo[name]
    chi = jnp.linspace(100.0, 3000.0, 50)
    windows = tracer.windows_from(cosmology, chi, tracer.default_params(), 1.0)
    assert set(windows) == set(tracer.terms)
    assert all(w.shape == (50,) for w in windows.values())


@pytest.mark.parametrize("name", TRACER_NAMES)
def test_tracer_ell_factors_keys_match_terms(
    tracer_zoo: dict[str, ellx.Tracer], name: str
) -> None:
    tracer = tracer_zoo[name]
    assert set(tracer.ell_factors(10.0, tracer.default_params())) == set(tracer.terms)


@pytest.mark.parametrize("name", TRACER_NAMES)
def test_tracer_only_each_term_carries_just_that_term_without_noise(
    tracer_zoo: dict[str, ellx.Tracer], name: str
) -> None:
    tracer = tracer_zoo[name]
    for term in tracer.terms:
        single = tracer.only(term)
        assert single.terms == (term,)
        assert single.noise is None


def test_tracer_only_unknown_term_raises(tracer_zoo: dict[str, ellx.Tracer]) -> None:
    with pytest.raises(KeyError, match="no term 'rsd'"):
        tracer_zoo["cmb"].only("rsd")


def test_galaxy_clustering_default_params_are_flat_and_follow_enabled_terms(
    tracer_zoo: dict[str, ellx.Tracer],
) -> None:
    assert tracer_zoo["galaxies"].default_params() == {"b": 1.5, "s": 0.3, "bphi": 2.0}
    assert tracer_zoo["distance"].default_params() == {"b": 1.5, "s": 0.2, "be": 0.0}
    assert tracer_zoo["cmb"].default_params() == {}


def test_gw_cbc_clustering_evolution_bias_default_param() -> None:
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl
    bias = ellx.bias.Linear(1.5)
    with_mag = ellx.gw_cbc_clustering(
        "gw", dl, ndl, bias, magnification=0.2, evolution_bias=-1.2
    )
    without_mag = ellx.gw_cbc_clustering("gw", dl, ndl, bias, evolution_bias=-1.2)
    assert with_mag.default_params() == {"b": 1.5, "s": 0.2, "be": -1.2}
    assert without_mag.default_params() == {"b": 1.5}


@pytest.mark.parametrize(
    ("name", "term", "ell", "expected"),
    [
        ("galaxies", "magnification", 10.0, -(5 * 0.3 - 2) * 10 * 11),
        ("galaxies", "density", 10.0, 1.0),
        ("distance", "magnification", 10.0, -110.0),
        ("distance", "rsd", 10.0, 1.0),
        ("cmb", "lensing", 10.0, -110.0),
        ("shear", "shear", 3.0, -np.sqrt(120.0)),
        ("velocity", "velocity", 10.0, 1.0),
    ],
)
def test_tracer_ell_factor_at_known_multipole_equals_expected(
    tracer_zoo: dict[str, ellx.Tracer],
    name: str,
    term: str,
    ell: float,
    expected: float,
) -> None:
    tracer = tracer_zoo[name]
    factors = tracer.ell_factors(ell, tracer.default_params())
    assert float(factors[term]) == pytest.approx(expected)


def test_galaxy_clustering_ell_factor_follows_runtime_slope(
    tracer_zoo: dict[str, ellx.Tracer],
) -> None:
    factors = tracer_zoo["galaxies"].ell_factors(10.0, {"s": 0.6})
    assert float(factors["magnification"]) == pytest.approx(-(5 * 0.6 - 2) * 110.0)


def test_gw_cbc_clustering_area_deg2_damps_all_term_ell_factors() -> None:
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl
    undamped = ellx.gw_cbc_clustering(
        "u", dl, ndl, ellx.bias.Linear(2.0), rsd=True, magnification=0.2
    )
    damped = ellx.gw_cbc_clustering(
        "d", dl, ndl, ellx.bias.Linear(2.0), rsd=True, magnification=0.2, area_deg2=20.0
    )
    ell = 10.0
    # Reference B_10 for ΔΩ = 20 deg^2 (0.006092348395734171 sr, ell_d^2 = 913.9882480851958).
    expected_damping = 0.8866084688259759
    u_factors = undamped.ell_factors(ell, undamped.default_params())
    d_factors = damped.ell_factors(ell, damped.default_params())
    np.testing.assert_allclose(d_factors["density"], expected_damping)
    for term in damped.terms:
        np.testing.assert_allclose(d_factors[term], u_factors[term] * expected_damping)


@pytest.mark.parametrize("area_deg2", [0.0, -5.0])
def test_gw_cbc_clustering_non_positive_area_deg2_raises(area_deg2: float) -> None:
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl
    with pytest.raises(ValueError, match="area_deg2"):
        ellx.gw_cbc_clustering(
            "gw", dl, ndl, ellx.bias.Linear(2.0), area_deg2=area_deg2
        )


def test_galaxy_clustering_rsd_window_is_negative_where_selection_is_positive(
    tracer_zoo: dict[str, ellx.Tracer], cosmology: Perturbations
) -> None:
    tracer = tracer_zoo["galaxies"]
    chi = jnp.linspace(1000.0, 3000.0, 50)
    sel = tracer.selection(ellx.DirectLineOfSight(chi, cosmology))
    rsd = tracer.windows_from(cosmology, chi, tracer.default_params())["rsd"]
    assert np.all(np.asarray(rsd)[np.asarray(sel) > 0] < 0)


@dataclass(frozen=True)
class MissingWindow(ellx.NumberCounts):
    """Drops the window of ``rsd`` although it still lists the term."""

    def windows(self, los, p, fnl=0.0):
        out = super().windows(los, p, fnl)
        out.pop("rsd")
        return out


@dataclass(frozen=True)
class UnknownTerm(ellx.NumberCounts):
    """Lists a term that is not in the term table."""

    @property
    def terms(self) -> tuple[str, ...]:
        return ("density", "mystery")


@pytest.fixture
def model_of() -> Callable[[ellx.Tracer], ellx.Model]:
    def factory(tracer: ellx.Tracer) -> ellx.Model:
        return ellx.Model(
            [tracer],
            [10, 20],
            make_cosmology,
            ellx.Limber(n_chi=64, n_k=64, zmax=3.0),
            FIDUCIAL,
        )

    return factory


def test_model_tracer_window_keys_differing_from_terms_raises(
    z: npt.NDArray,
    nz: npt.NDArray,
    model_of: Callable[[ellx.Tracer], ellx.Model],
) -> None:
    tracer = MissingWindow("g", z, nz, ellx.bias.Linear(1.5), rsd=True)
    with pytest.raises(ValueError, match=r"windows\(\) returned keys"):
        model_of(tracer)


def test_model_tracer_term_missing_from_table_raises(
    z: npt.NDArray,
    nz: npt.NDArray,
    model_of: Callable[[ellx.Tracer], ellx.Model],
) -> None:
    tracer = UnknownTerm("g", z, nz, ellx.bias.Linear(1.5))
    with pytest.raises(ValueError, match="mystery"):
        model_of(tracer)


def test_cl_derivative_wrt_slope_and_bphi_is_finite_and_nonzero(
    z: npt.NDArray,
    nz: npt.NDArray,
    model_of: Callable[[ellx.Tracer], ellx.Model],
) -> None:
    tracer = ellx.galaxy_clustering(
        "g", z, nz, ellx.bias.Linear(1.5), magnification=0.3, png=2.0
    )
    model = model_of(tracer)
    params = {**model.default_params(), "fNL": 1.0}
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p).signal))(params)
    for name in ("s", "bphi"):
        d = np.asarray(jac["tracers"]["g"][name])
        assert np.all(np.isfinite(d)) and np.any(d != 0.0)


def test_distance_counts_cl_derivative_wrt_s_and_be_is_finite_and_nonzero(
    model_of: Callable[[ellx.Tracer], ellx.Model],
) -> None:
    dl = np.geomspace(100.0, 3.0e4, 500)
    ndl = np.exp(-0.5 * (np.log(dl / 5000.0) / 0.15) ** 2) / dl
    tracer = ellx.gw_cbc_clustering(
        "gw", dl, ndl, ellx.bias.Linear(1.5), magnification=0.2, evolution_bias=-1.1
    )
    model = model_of(tracer)
    jac = jax.jit(jax.jacfwd(lambda p: model.cl(p).signal))(model.default_params())
    for name in ("s", "be"):
        d = np.asarray(jac["tracers"]["gw"][name])
        assert np.all(np.isfinite(d)) and np.any(d != 0.0)


@pytest.mark.parametrize("name", TRACER_NAMES)
def test_line_of_sight_built_outside_jit_is_reusable_inside_and_after(
    tracer_zoo: dict[str, ellx.Tracer], cosmology: Perturbations, name: str
) -> None:
    tracer = tracer_zoo[name]
    p = tracer.default_params()
    los = ellx.DirectLineOfSight(jnp.linspace(100.0, 3000.0, 50), cosmology)
    closed_over = jax.jit(lambda: tracer.windows(los, p, 1.0))()
    as_argument = jax.jit(lambda x: tracer.windows(x, p, 1.0))(los)
    eager = tracer.windows(los, p, 1.0)
    for term in tracer.terms:
        np.testing.assert_allclose(closed_over[term], eager[term], rtol=1e-12)
        np.testing.assert_allclose(as_argument[term], eager[term], rtol=1e-12)

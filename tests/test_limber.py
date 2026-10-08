"""Limber on the χ grid, with the extended stencil for Bessel-derivative terms (RSD, Velocity)."""

from typing import Callable

import interpax
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import spherical_jn

import corrtracers as ct
from corrtracers.integrate.limber import _hermite, bessel_stencil

Z = np.linspace(1e-3, 2.5, 600)


def gaussian_nz(z0: float, sigma: float) -> npt.NDArray:
    return np.exp(-0.5 * ((Z - z0) / sigma) ** 2)


def tracers(sigma_z: float = 0.1) -> dict[str, ct.Tracer]:
    return {
        "g": ct.NumberCounts(
            Z,
            gaussian_nz(0.8, sigma_z),
            terms={"density": ct.Density(), "rsd": ct.RSD()},
            bias=ct.bias.Linear(1.5),
        ),
        "v": ct.PeculiarVelocity(Z, gaussian_nz(0.3, 0.1)),
        "cmb": ct.CMBLensing(),
    }


def model(integrator: str, ells: npt.ArrayLike, sigma_z: float = 0.1) -> ct.Model:
    integ = ct.Limber(n_k=1024) if integrator == "limber" else ct.FFTLog(n_chi=2048)
    cosmology = ct.Cosmology(pk=ct.pk.EisensteinHu())
    return ct.Model(tracers(sigma_z), ells, cosmology, integ)


def slot_spectrum(m: ct.Model, a: str, b: str) -> npt.NDArray:
    """Slot spectrum ``a`` x ``b`` (``"g.rsd"`` style labels)."""
    signal = np.asarray(m.cl_slots(m.default_params()).signal)
    i, j = (m.slot_labels.index(s.replace(".", ".terms.")) for s in (a, b))
    return signal[:, i, j]


def bessel_second_derivative(ell: int, x: npt.NDArray) -> npt.NDArray:
    r""":math:`j''_\ell` from the spherical Bessel equation."""
    j = spherical_jn(ell, x)
    dj = spherical_jn(ell, x, derivative=True)
    return -2.0 / x * dj - (1.0 - ell * (ell + 1) / x**2) * j


@pytest.mark.parametrize(
    ("order", "exact"),
    [
        (1, lambda ell, x: spherical_jn(ell, x, derivative=True)),
        (2, bessel_second_derivative),
    ],
    ids=["first", "second"],
)
def test_bessel_stencil_reproduces_derivative(
    order: int, exact: Callable[[int, npt.NDArray], npt.NDArray]
) -> None:
    x = np.linspace(0.5, 60.0, 400)
    for ell in range(21):
        stencil = bessel_stencil(ell, order)
        approx = sum(
            float(c) * spherical_jn(ell + m, x)
            for m, c in stencil.items()
            if ell + m >= 0
        )
        np.testing.assert_allclose(approx, exact(ell, x), rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("order", [1, 2])
def test_bessel_stencil_negative_orders_have_zero_weight(order: int) -> None:
    for ell in range(2):
        for m, c in bessel_stencil(ell, order).items():
            if ell + m < 0:
                assert float(c) == 0.0


def test_bessel_stencil_unsupported_order_raises() -> None:
    with pytest.raises(NotImplementedError, match="order 3"):
        bessel_stencil(10.0, 3)


@pytest.fixture(scope="module")
def limber_vs_fftlog() -> tuple[ct.Model, ct.Model]:
    ells = np.array([100.0, 400.0])
    return model("limber", ells), model("fftlog", ells)


@pytest.mark.parametrize(
    ("a", "b", "rtol"),
    [
        ("g.density", "g.rsd", 0.03),
        ("g.rsd", "g.rsd", 0.06),
        ("v.velocity", "v.velocity", 0.03),
        ("g.density", "v.velocity", 0.04),
        ("v.velocity", "cmb.lensing", 0.01),
    ],
)
def test_limber_derivative_terms_match_fftlog_at_high_ell(
    limber_vs_fftlog: tuple[ct.Model, ct.Model], a: str, b: str, rtol: float
) -> None:
    limber, fftlog = limber_vs_fftlog
    np.testing.assert_allclose(
        slot_spectrum(limber, a, b), slot_spectrum(fftlog, a, b), rtol=rtol
    )


def test_limber_rsd_fraction_falls_as_bin_widens() -> None:
    """Projected RSD survives only through the window's structure; broad bins wash it out."""
    ells = np.array([50.0])
    ratios = [
        slot_spectrum(m, "g.rsd", "g.rsd") / slot_spectrum(m, "g.density", "g.density")
        for m in (model("limber", ells, s) for s in (0.03, 0.1, 0.3))
    ]
    assert ratios[0] > ratios[1] > ratios[2] > 0.0


def test_limber_derivative_terms_finite_with_gradient_below_ell_2() -> None:
    m = model("limber", np.arange(0.0, 4.0))
    params = m.default_params()
    signal = m.cl(params).signal
    assert np.all(np.isfinite(signal))

    def total(omega_cdm: jax.Array) -> jax.Array:
        p = {**params, "cosmo": {**params["cosmo"], "omega_cdm": omega_cdm}}
        return m.cl(p).signal.sum()

    grad = jax.grad(total)(params["cosmo"]["omega_cdm"])
    assert np.isfinite(grad) and grad != 0.0


def ell_roughness(cl: npt.NDArray) -> float:
    """Median second difference across consecutive multipoles, relative to the spectrum."""
    return float(np.median(np.abs(np.diff(cl, 2)) / np.abs(cl[1:-1])))


def test_limber_narrow_window_smooth_in_ell() -> None:
    """Windows are read at their χ nodes, so a narrow bin does not alias across ℓ."""
    ells = np.arange(200.0, 240.0)
    m = ct.Model(
        tracers(sigma_z=0.01),
        ells,
        ct.Cosmology(pk=ct.pk.EisensteinHu()),
        ct.Limber(n_k=256),
    )
    assert ell_roughness(slot_spectrum(m, "g.density", "g.rsd")) < 1e-3


@pytest.fixture
def window_rows() -> tuple[npt.NDArray, npt.NDArray]:
    """Two windows on a uniform ``ln χ`` grid: a smooth bump and a sharp-edged bin."""
    x = np.linspace(np.log(10.0), np.log(9000.0), 300)
    bump = np.exp(-0.5 * ((x - 7.5) / 0.3) ** 2)
    edges = 1.0 / (1.0 + np.exp(-(x - 7.4) / 0.01)) / (1.0 + np.exp((x - 7.6) / 0.01))
    return x, np.stack([bump, edges])


def test_hermite_matches_interpax_cubic(
    window_rows: tuple[npt.NDArray, npt.NDArray],
) -> None:
    x, w = window_rows
    h = float(x[1] - x[0])
    dw = np.gradient(w, h, axis=-1)
    xq = np.random.default_rng(0).uniform(x[0], x[-1], 2000)
    expected = interpax.interp1d(xq, x, w.T, method="cubic", fx=dw.T).T
    got = _hermite(jnp.asarray((xq - x[0]) / h), jnp.asarray(w), jnp.asarray(dw), h)
    np.testing.assert_allclose(got, expected, rtol=0.0, atol=1e-10)


def test_hermite_outside_grid_is_zero(
    window_rows: tuple[npt.NDArray, npt.NDArray],
) -> None:
    x, w = window_rows
    t = jnp.array([-1.5, -1e-9, len(x) - 1 + 1e-9, len(x) + 3.0])
    got = _hermite(t, jnp.asarray(w), jnp.asarray(np.ones_like(w)), 0.1)
    np.testing.assert_array_equal(got, 0.0)

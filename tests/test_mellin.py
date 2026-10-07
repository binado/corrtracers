"""Tests for the Mellin-space integrator."""

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from scipy.special import spherical_jn

import corrtracers as ct
from corrtracers.cosmology.state import CosmoState
from corrtracers.integrate.mellin import amplitude_slopes, contour

Z = np.linspace(1e-3, 3.0, 1500)
ELLS = np.array([2.0, 5.0, 20.0, 80.0])


def gaussian_nz(z0: float, sigma: float) -> npt.NDArray:
    return np.exp(-0.5 * ((Z - z0) / sigma) ** 2)


FNL = 10.0  # nonzero, so PNG terms contribute


def fiducial(model: ct.Model) -> dict:
    params = model.default_params()
    params["cosmo"]["fNL"] = FNL
    return params


def auto_spectrum(
    tracer: ct.Tracer, integrator: Any, ells: npt.NDArray = ELLS
) -> npt.NDArray:
    model = ct.Model(
        {"t": tracer}, ells, ct.Cosmology(pk=ct.pk.EisensteinHu()), integrator
    )
    return np.asarray(jax.jit(model.cl)(fiducial(model)).signal)[:, 0, 0]


def brute_force(tracer: ct.Tracer, ells: npt.NDArray) -> npt.NDArray:
    r"""Direct :math:`j_\ell` quadrature in :math:`\chi`, then a dense :math:`\ln k` sum."""
    model = ct.Model(
        {"t": tracer},
        ells,
        ct.Cosmology(pk=ct.pk.EisensteinHu()),
        ct.FFTLog(n_chi=16384),
    )
    params = fiducial(model)
    state: CosmoState = model.cosmology(params["cosmo"], model.grids)
    chi = np.asarray(model.grids.chi)
    win = np.asarray(
        tracer.windows(jnp.asarray(chi), state, params["tracers"]["t"], limber=False)
    )[0]
    (term,) = tracer.terms.values()
    support = chi[win != 0]
    chi_q = np.linspace(support.min(), support.max(), 4000)
    win_q = np.interp(chi_q, chi, win)
    k = np.geomspace(1e-5, 2.0, 8000)
    k_j = jnp.asarray(k)
    amp = np.asarray(state.transfer_factors(term.transfer)[0](k_j)) * np.asarray(
        term.k_prefactor(k_j, state)
    )
    weight = 4.0 * np.pi * np.asarray(state.primordial(k_j))
    out = []
    for ell in ells:
        x = np.outer(k, chi_q)
        j = spherical_jn(int(ell), x)
        dj = spherical_jn(int(ell), x, derivative=True)
        # Spherical Bessel equation: x^2 j'' + 2 x j' + (x^2 - l(l+1)) j = 0.
        bessel = [j, dj, -2.0 * dj / x - (1.0 - ell * (ell + 1.0) / x**2) * j][
            term.derivative_order
        ] * x**term.fftlog_shift
        source = np.trapezoid(win_q * bessel, chi_q, axis=1) * amp
        source = source * k ** (-term.fftlog_shift)
        pref = term.ell_prefactor(np.array([ell]))[0]
        out.append(np.trapezoid(weight * source**2, np.log(k)) * pref**2)
    return np.asarray(out)


@pytest.mark.parametrize(
    "tracer",
    [
        ct.NumberCounts(
            Z,
            gaussian_nz(0.8, 0.01),
            terms={"density": ct.Density()},
            bias=ct.bias.Linear(1.2),
        ),
        # FFTLog's paired k grid starts near sqrt(l(l+1))/chi_max and misses the
        # flat low-k tail of PNG at l = 2 (5e-4); the Mellin k grid does not.
        ct.NumberCounts(
            Z, gaussian_nz(1.0, 0.2), terms={"png": ct.PNG()}, bias=ct.bias.Linear(1.5)
        ),
        # j_2''(0) != 0: the same low-k tail, which FFTLog misses by 2e-3 at l = 2.
        ct.NumberCounts(
            Z, gaussian_nz(1.0, 0.2), terms={"rsd": ct.RSD()}, bias=ct.bias.Linear(1.5)
        ),
        ct.PeculiarVelocity(Z, gaussian_nz(0.15, 0.05)),
        ct.WeakLensing(Z, gaussian_nz(0.9, 0.3)),
    ],
    ids=["narrow-density", "png", "rsd", "velocity", "shear"],
)
def test_mellin_matches_brute_force(tracer: ct.Tracer) -> None:
    cl = auto_spectrum(tracer, ct.Mellin(n_chi=4096))
    np.testing.assert_allclose(cl, brute_force(tracer, ELLS), rtol=2e-4)


def test_mellin_matches_converged_fftlog_on_broad_bin() -> None:
    tracer = ct.NumberCounts(
        Z,
        gaussian_nz(1.0, 0.2),
        terms={"density": ct.Density()},
        bias=ct.bias.Linear(1.5),
    )
    np.testing.assert_allclose(
        auto_spectrum(tracer, ct.Mellin(n_chi=1024)),
        auto_spectrum(tracer, ct.FFTLog(n_chi=8192)),
        rtol=1e-4,
    )


TERMS = [
    ct.Density(),
    ct.RSD(),
    ct.PNG(),
    ct.Magnification(s=0.3),
    ct.Lensing(),
    ct.Lensing(source="galaxies"),
    ct.Velocity(),
]


@pytest.mark.parametrize("term", TERMS, ids=lambda t: type(t).__name__)
def test_amplitude_slopes_match_measured(term: ct.Term) -> None:
    """The declared asymptotic slopes place the contours; check them against the model."""
    model = ct.Model(
        {"t": ct.CMBLensing()},
        ELLS,
        ct.Cosmology(pk=ct.pk.EisensteinHu()),
        ct.FFTLog(),
    )
    params = model.default_params()
    params["cosmo"]["fNL"] = 1.0
    state = model.cosmology(params["cosmo"], model.grids)
    k = jnp.asarray([1e-6, 2e-6, 50.0, 100.0])
    amp = (
        state.transfer_factors(term.transfer)[0](k)
        * term.k_prefactor(k, state)
        * k ** (-term.fftlog_shift)
    )
    amp = np.abs(np.asarray(amp))
    measured = (
        np.log(amp[1] / amp[0]) / np.log(2.0),
        np.log(amp[3] / amp[2]) / np.log(2.0),
    )
    # High-k slopes carry logarithms of the transfer function.
    np.testing.assert_allclose(measured, amplitude_slopes(term), atol=0.3)


@pytest.mark.parametrize("term", TERMS, ids=lambda t: type(t).__name__)
def test_contour_inside_kernel_strip(term: ct.Term) -> None:
    from corrtracers.integrate.fftlog import bessel_kernel

    c = contour(term, 2.0)
    lower, upper = bessel_kernel(2.0, term.derivative_order, term.fftlog_shift).domain
    assert float(lower) < c < float(upper)


def test_mellin_jacfwd_matches_finite_differences() -> None:
    tracers = {
        "g": ct.NumberCounts(
            Z,
            gaussian_nz(1.0, 0.2),
            terms={"density": ct.Density(), "rsd": ct.RSD(), "png": ct.PNG()},
            bias=ct.bias.Linear(1.5),
        ),
        # Lensing windows are left out: their jacfwd and finite differences differ
        # by 1e-4 to 5e-4 at l = 2 for every integrator (window discretization).
        "n": ct.NumberCounts(
            Z,
            gaussian_nz(0.5, 0.05),
            terms={"density": ct.Density()},
            bias=ct.bias.Linear(1.2),
        ),
    }
    model = ct.Model(
        tracers, ELLS, ct.Cosmology(pk=ct.pk.EisensteinHu()), ct.Mellin(n_chi=512)
    )
    params = fiducial(model)

    def signal(omega_cdm: jax.Array) -> jax.Array:
        cosmo = {**params["cosmo"], "omega_cdm": omega_cdm}
        return model.cl({**params, "cosmo": cosmo}).signal

    x0 = jnp.asarray(params["cosmo"]["omega_cdm"])
    h = 1e-4 * x0
    jac = jax.jacfwd(signal)(x0)
    fd = (signal(x0 + h) - signal(x0 - h)) / (2 * h)
    # d C_ij / d ln x in units of sqrt(C_ii C_jj): cross spectra may cross zero.
    diag = jnp.abs(jnp.einsum("lii->li", signal(x0)))
    norm = x0 / jnp.sqrt(diag[:, :, None] * diag[:, None, :])
    np.testing.assert_allclose(jac * norm, fd * norm, atol=1e-4)


@pytest.mark.parametrize("ell_batch_size", [1, 3])
def test_mellin_any_ell_batch_size_matches_single_batch(ell_batch_size: int) -> None:
    tracers = {
        "g": [
            ct.NumberCounts(
                Z,
                gaussian_nz(z0, 0.1),
                terms={"density": ct.Density()},
                bias=ct.bias.Linear(1.5),
            )
            for z0 in (0.5, 1.0)
        ]
    }

    def run(batch: int) -> npt.NDArray:
        model = ct.Model(
            tracers,
            ELLS,
            ct.Cosmology(pk=ct.pk.EisensteinHu()),
            ct.Mellin(n_chi=512),
            ell_batch_size=batch,
        )
        return np.asarray(model.cl(model.default_params()).signal)

    np.testing.assert_allclose(run(ell_batch_size), run(100), rtol=1e-12)


def test_window_resolution_flags_unresolved_window() -> None:
    integrator = ct.Mellin(n_chi=256)
    tracer = ct.NumberCounts(
        Z,
        gaussian_nz(0.8, 0.005),
        terms={"density": ct.Density()},
        bias=ct.bias.Linear(1.0),
    )
    model = ct.Model(
        {"t": tracer}, ELLS, ct.Cosmology(pk=ct.pk.EisensteinHu()), integrator
    )
    params = model.default_params()
    state = model.cosmology(params["cosmo"], model.grids)
    chi = jnp.asarray(model.grids.chi)
    win = tracer.windows(chi, state, params["tracers"]["t"], limber=False)
    coarse = integrator.window_resolution(win, model.slot_terms, ELLS, model.grids)
    assert coarse.max() > 1e-6

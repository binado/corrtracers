"""Tests for the Gaussian (Knox) log-likelihood."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
import pytest
from conftest import F_SKY, LABELS, ClFn
from jax.flatten_util import ravel_pytree

import ellx

RANGES = [{}, {"g_0": (5, 20), "g_1": (8, 12), "bbh_0": (3, 15)}]
RANGE_IDS = ["all", "per-label"]
PAIRS = np.triu_indices(len(LABELS))


@pytest.fixture
def shifted(theta: dict) -> dict:
    """Parameters away from ``theta``, where the residuals are non-zero."""
    return {"a": theta["a"] * 1.05, "s": theta["s"] * 0.9}


def flat_loglike(loglike, theta: dict):
    """``loglike`` as a function of the raveled parameters, and the raveled point."""
    flat, unravel = ravel_pytree(theta)
    return (lambda x: loglike(unravel(x))), flat


def reference_loglike(
    model: ellx.Cl, data: ellx.Cl, cov: ellx.GaussianCovariance, keep: npt.NDArray
) -> float:
    """Sum over multipoles of the Knox chi^2 on the sliced active pairs (no padding)."""
    a, b = PAIRS
    knox = ellx.knox_covariance(data.total, data.ells, cov.f_sky_vector(LABELS))
    act_obs = np.asarray(cov.pair_mask(data.ells, LABELS))[:, a, b] & keep[a] & keep[b]
    r_all = np.asarray(data.total - model.total)[:, a, b]
    out = 0.0
    for li in range(len(data.ells)):
        s = np.flatnonzero(act_obs[li])
        if s.size:
            r = r_all[li, s]
            out += r @ np.linalg.solve(knox[li][np.ix_(s, s)], r)
    return -0.5 * out


def test_gaussian_loglike_asimov_data_value_and_grad_vanish(
    cl_fn: ClFn, theta: dict
) -> None:
    loglike = ellx.gaussian_loglike(cl_fn, cl_fn(theta), ellx.GaussianCovariance(F_SKY))
    value, grad = jax.value_and_grad(loglike)(theta)
    assert value == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(ravel_pytree(grad)[0], 0.0, atol=1e-12)


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
def test_gaussian_loglike_uniform_f_sky_hessian_equals_fisher(
    cl_fn: ClFn, theta: dict, ell_ranges: dict
) -> None:
    cov = ellx.GaussianCovariance(0.4, ell_ranges=ell_ranges)
    loglike = ellx.gaussian_loglike(cl_fn, cl_fn(theta), cov)
    f, x = flat_loglike(loglike, theta)
    np.testing.assert_allclose(
        -jax.hessian(f)(x), ellx.fisher(cl_fn, theta, cov), rtol=1e-10
    )


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
@pytest.mark.parametrize("glob", ["g*", "bbh*"])
def test_gaussian_loglike_observable_subset_hessian_equals_fisher_from_jacobian(
    cl_fn: ClFn, theta: dict, ell_ranges: dict, glob: str
) -> None:
    cov = ellx.GaussianCovariance(0.4, ell_ranges=ell_ranges)
    loglike = ellx.gaussian_loglike(cl_fn, cl_fn(theta), cov, observables=glob)
    f, x = flat_loglike(loglike, theta)
    expected = ellx.fisher_from_jacobian(
        ellx.jacobian(cl_fn, theta), cov, observables=glob
    )
    np.testing.assert_allclose(-jax.hessian(f)(x), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
@pytest.mark.parametrize("observables", [None, "g*"])
def test_gaussian_loglike_masked_pairs_matches_sliced_reference(
    cl_fn: ClFn, theta: dict, shifted: dict, ell_ranges: dict, observables: str | None
) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    data = cl_fn(theta)
    loglike = ellx.gaussian_loglike(cl_fn, data, cov, observables=observables)
    keep = np.array([observables is None or lbl.startswith("g") for lbl in LABELS])
    np.testing.assert_allclose(
        loglike(shifted),
        reference_loglike(cl_fn(shifted), data, cov, keep),
        rtol=1e-10,
    )


def test_knox_covariance_unequal_f_sky_diagonal_uses_pair_f_sky(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    c = np.asarray(cl_fn(theta).total)
    f = np.array([0.4, 0.3, 1.0])
    knox = ellx.knox_covariance(c, ells, f)
    a, b = PAIRS
    f_ab = np.minimum(f[a], f[b])
    expected = (c[:, a, a] * c[:, b, b] + c[:, a, b] ** 2) / (
        (2 * ells[:, None] + 1) * f_ab
    )
    np.testing.assert_allclose(
        np.diagonal(knox, axis1=1, axis2=2), expected, rtol=1e-14
    )


def test_knox_covariance_unequal_f_sky_symmetric_positive_definite(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    knox = ellx.knox_covariance(cl_fn(theta).total, ells, np.array([0.4, 0.3, 1.0]))
    assert knox.shape == (len(ells), 6, 6)
    np.testing.assert_array_equal(knox, np.swapaxes(knox, 1, 2))
    assert np.all(np.linalg.eigvalsh(knox) > 0)


def perturb(data: ellx.Cl, ell_sel: npt.NDArray, obs: int) -> ellx.Cl:
    """``data`` with every spectrum involving observable ``obs`` shifted at ``ell_sel``."""
    hit = np.zeros(data.signal.shape, dtype=bool)
    hit[ell_sel, obs, :] = hit[ell_sel, :, obs] = True
    return replace(data, signal=jnp.where(hit, data.signal + 1.0, data.signal))


@pytest.mark.parametrize("inside", [False, True], ids=["outside", "inside"])
def test_gaussian_loglike_perturbed_data_matters_only_inside_ell_range(
    cl_fn: ClFn, theta: dict, shifted: dict, ells: npt.NDArray, inside: bool
) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_1": (8, 12)})
    data = cl_fn(theta)
    in_range = (ells >= 8) & (ells <= 12)
    base = ellx.gaussian_loglike(cl_fn, data, cov)
    moved = ellx.gaussian_loglike(
        cl_fn, perturb(data, in_range == inside, 1), cov, fiducial=data
    )
    assert (moved(shifted) != base(shifted)) == inside


def test_gaussian_loglike_excluded_observable_data_ignored(
    cl_fn: ClFn, theta: dict, shifted: dict, ells: npt.NDArray
) -> None:
    cov = ellx.GaussianCovariance(F_SKY)
    data = cl_fn(theta)
    every = np.ones(len(ells), dtype=bool)
    base = ellx.gaussian_loglike(cl_fn, data, cov, observables="g*")
    moved = ellx.gaussian_loglike(
        cl_fn, perturb(data, every, 2), cov, fiducial=data, observables="g*"
    )
    np.testing.assert_allclose(moved(shifted), base(shifted), rtol=1e-14)


def test_gaussian_loglike_cl_fn_label_mismatch_raises(cl_fn: ClFn, theta: dict) -> None:
    relabelled = lambda t: replace(cl_fn(t), labels=("g_0", "g_1", "bbh_1"))  # noqa: E731
    bad = ellx.gaussian_loglike(
        relabelled, cl_fn(theta), ellx.GaussianCovariance(F_SKY)
    )
    with pytest.raises(ValueError, match="cl_fn labels"):
        jax.jit(bad)(theta)


def test_gaussian_loglike_fiducial_label_mismatch_raises(
    cl_fn: ClFn, theta: dict
) -> None:
    data = cl_fn(theta)
    fiducial = replace(data, labels=("g_0", "g_1", "bbh_1"))
    with pytest.raises(ValueError, match="fiducial labels"):
        ellx.gaussian_loglike(
            cl_fn, data, ellx.GaussianCovariance(F_SKY), fiducial=fiducial
        )


def test_gaussian_loglike_observables_no_match_raises(cl_fn: ClFn, theta: dict) -> None:
    with pytest.raises(ValueError, match="match none of the observables"):
        ellx.gaussian_loglike(
            cl_fn, cl_fn(theta), ellx.GaussianCovariance(F_SKY), observables="kappa*"
        )


def test_gaussian_loglike_singular_covariance_raises_naming_ell(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    data = cl_fn(theta)
    zero = np.zeros(data.signal.shape, dtype=bool)
    zero[3] = True
    fiducial = replace(
        data,
        signal=jnp.where(zero, 0.0, data.signal),
        noise=jnp.where(zero[:, :, 0], 0.0, data.noise),
    )
    with pytest.raises(ValueError, match=rf"ell = \[{float(ells[3])}\]"):
        ellx.gaussian_loglike(
            cl_fn, data, ellx.GaussianCovariance(F_SKY), fiducial=fiducial
        )


@pytest.mark.parametrize("observables", [None, "g*"])
def test_gaussian_loglike_hessian_equals_fisher_from_spectra_with_pair_cuts_and_f_sky(
    cl_fn: ClFn, theta: dict, observables: str | None
) -> None:
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g_0", "g_0"): (12, 26),
            ("g_1", "g_1"): (12, 26),
            ("g_*", "bbh_*"): (4, 26),
            ("bbh_*", "bbh_*"): (4, 26),
            ("g_0", "g_1"): (8, 22),
        },
        pair_f_sky={
            ("g_*", "g_*"): 0.4,
            ("g_0", "bbh_*"): 0.2,
            ("g_1", "bbh_*"): 0.15,
            ("bbh_*", "bbh_*"): 0.6,
        },
        footprint_model="nested",
    )
    loglike = ellx.gaussian_loglike(cl_fn, cl_fn(theta), cov, observables=observables)
    f, x = flat_loglike(loglike, theta)
    jac = ellx.jacobian(cl_fn, theta)
    expected = ellx.fisher_from_spectra(jac, cov, observables=observables)
    np.testing.assert_allclose(-jax.hessian(f)(x), expected, rtol=1e-10, atol=1e-12)


def test_gaussian_loglike_hessian_equals_fisher_from_spectra_with_parameter_dependent_noise(
    ells: npt.NDArray, theta: dict
) -> None:
    rho = jnp.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    ell = jnp.asarray(ells, dtype=float)
    shape = 1.0 / (ell + 10.0) ** 2

    def noisy_cl_fn(th: dict) -> ellx.Cl:
        amp = th["a"] * jnp.array([1.0, 1.0, th["s"]])
        signal = shape[:, None, None] * (amp[:, None] * amp[None, :] * rho)
        noise = jnp.broadcast_to(
            jnp.array([1e-3 * th["s"], 2e-3, 5e-3 * th["a"][2]]),
            (len(ells), len(LABELS)),
        )
        return ellx.Cl(signal=signal, noise=noise, ells=ell, labels=LABELS)

    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={("g_*", "g_*"): (10, 25), ("g_*", "bbh_*"): (3, 25)},
        pair_f_sky={("g_*", "bbh_*"): 0.2},
        footprint_model="nested",
    )
    loglike = ellx.gaussian_loglike(noisy_cl_fn, noisy_cl_fn(theta), cov)
    f, x = flat_loglike(loglike, theta)
    jac = ellx.jacobian(noisy_cl_fn, theta, differentiate_noise=True)
    expected = ellx.fisher_from_spectra(jac, cov)
    np.testing.assert_allclose(-jax.hessian(f)(x), expected, rtol=1e-10, atol=1e-12)


def test_knox_covariance_pair_geometry_matches_per_field_when_inferred(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    cov_field = ellx.GaussianCovariance(f_sky={"g_0": 0.4, "g_1": 0.3, "bbh_*": 0.8})
    cov_pair = ellx.GaussianCovariance(
        pair_f_sky={
            ("g_0", "g_0"): 0.4,
            ("g_0", "g_1"): 0.3,
            ("g_1", "g_1"): 0.3,
            ("g_0", "bbh_*"): 0.4,
            ("g_1", "bbh_*"): 0.3,
            ("bbh_*", "bbh_*"): 0.8,
        },
        footprint_model="nested",
    )
    total = cl_fn(theta).total
    knox_field = ellx.knox_covariance(total, ells, cov_field.f_sky_vector(LABELS))
    knox_pair = ellx.knox_covariance(
        total, ells, geometry=cov_pair.pair_geometry(LABELS)
    )
    np.testing.assert_allclose(knox_pair, knox_field, rtol=1e-14)

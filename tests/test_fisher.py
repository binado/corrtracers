"""Tests for per-observable multipole ranges in ``GaussianCovariance`` and ``fisher``."""

import jax
import numpy as np
import numpy.typing as npt
import pytest
from conftest import F_SKY, LABELS, ClFn
from jax import Array
from jax.flatten_util import ravel_pytree

import corrtracers as ct


def restricted_fisher(
    cl_fn: ClFn, theta: dict, cov: ct.GaussianCovariance, ells: npt.NDArray
) -> npt.NDArray:
    """Fisher matrix from the active observables of each multipole, sliced (no padding)."""
    flat, unravel = ravel_pytree(theta)

    def total(x: Array) -> Array:
        return cl_fn(unravel(x)).total

    c_all = np.asarray(total(flat))
    dc_all = np.asarray(jax.jacfwd(total)(flat))  # (n_ell, n_obs, n_obs, P)
    f_sky = cov.f_sky_matrix(LABELS)
    ranges = cov.resolve_ell_ranges(LABELS)
    out = np.zeros((flat.size, flat.size))
    for li, ell in enumerate(ells):
        s = [i for i, (lo, hi) in enumerate(ranges) if lo <= ell <= hi]
        if not s:
            continue
        a = np.einsum(
            "ij,jkp->ikp",
            np.linalg.inv(c_all[li][np.ix_(s, s)]),
            dc_all[li][np.ix_(s, s)],
        )
        out += (ell + 0.5) * np.einsum("rc,rca,crb->ab", f_sky[np.ix_(s, s)], a, a)
    return out


def test_pair_mask_label_range_masks_only_that_observable(ells: npt.NDArray) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (5, 20), "g[1]": (8, 12)})
    act = np.stack(
        [
            (ells >= 5) & (ells <= 20),
            (ells >= 8) & (ells <= 12),
            np.ones(len(ells), dtype=bool),
        ],
        axis=1,
    )
    np.testing.assert_array_equal(
        np.asarray(cov.pair_mask(ells, LABELS)), act[:, :, None] & act[:, None, :]
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [{"g": (5, 20), "g[1]": (8, 12)}, {"g[1]": (8, 12), "g": (5, 20)}],
    ids=["group-first", "label-first"],
)
def test_resolve_ell_ranges_label_and_group_label_wins(ell_ranges: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    assert cov.resolve_ell_ranges(LABELS) == [(5, 20), (8, 12), (-np.inf, np.inf)]


def test_fisher_group_keys_equal_matching_label_keys(cl_fn: ClFn, theta: dict) -> None:
    by_group = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (4, 25)})
    by_label = ct.GaussianCovariance(
        F_SKY, ell_ranges={"g[0]": (4, 25), "g[1]": (4, 25)}
    )
    np.testing.assert_array_equal(
        ct.fisher(cl_fn, theta, by_group),
        ct.fisher(cl_fn, theta, by_label),
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [
        {},
        {"g": (4, 25)},
        {"g": (5, 20), "g[1]": (8, 12), "bbh[0]": (3, 15)},
        {"g[0]": (10, 29), "bbh": (2, 6)},  # disjoint: some multipoles keep one tracer
    ],
    ids=["all", "group", "per-label", "disjoint"],
)
def test_fisher_padded_ranges_equal_sliced_fisher(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray, ell_ranges: dict
) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    np.testing.assert_allclose(
        ct.fisher(cl_fn, theta, cov),
        restricted_fisher(cl_fn, theta, cov, ells),
        rtol=1e-12,
    )


def test_pair_mask_unknown_label_in_present_group_raises(ells: npt.NDArray) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g[2]": (5, 20)})
    with pytest.raises(ValueError, match=r"g\[2\]"):
        cov.pair_mask(ells, LABELS)


def test_fisher_unknown_label_in_present_group_raises(cl_fn: ClFn, theta: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g[2]": (5, 20)})
    with pytest.raises(ValueError, match=r"g\[2\]"):
        ct.fisher(cl_fn, theta, cov)


def test_pair_mask_keys_of_absent_group_are_ignored(ells: npt.NDArray) -> None:
    cov = ct.GaussianCovariance(
        F_SKY, ell_ranges={"kappa": (8, 500), "kappa[0]": (8, 100)}
    )
    assert np.asarray(cov.pair_mask(ells, LABELS)).all()


NESTED = ("lsst.g[0]", "lsst.g[1]", "lsst.n[0]", "cmb")
INF = (-np.inf, np.inf)


def test_resolve_ell_ranges_prefix_key_covers_nested_labels() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst": (5, 20)})
    assert cov.resolve_ell_ranges(NESTED) == [(5, 20)] * 3 + [INF]


def test_resolve_ell_ranges_longest_prefix_wins() -> None:
    cov = ct.GaussianCovariance(
        F_SKY,
        ell_ranges={"lsst": (5, 20), "lsst.g": (6, 21), "lsst.g[1]": (7, 22)},
    )
    assert cov.resolve_ell_ranges(NESTED) == [(6, 21), (7, 22), (5, 20), INF]


def test_resolve_ell_ranges_prefix_is_not_substring() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst.g": (5, 20), "cm": (1, 2)})
    assert cov.resolve_ell_ranges(NESTED) == [(5, 20), (5, 20), INF, INF]


def test_resolve_ell_ranges_unknown_nested_label_raises() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst.g[5]": (5, 20)})
    with pytest.raises(ValueError, match=r"lsst\.g\[5\]"):
        cov.resolve_ell_ranges(NESTED)


def test_resolve_ell_ranges_keys_of_absent_nested_prefix_ignored() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"des.g[5]": (5, 20)})
    assert cov.resolve_ell_ranges(NESTED) == [INF] * 4


def test_f_sky_vector_prefix_keys_longest_wins() -> None:
    cov = ct.GaussianCovariance(
        {"lsst": 0.4, "lsst.g": 0.3, "lsst.g[1]": 0.2, "cmb": 1.0}
    )
    np.testing.assert_array_equal(cov.f_sky_vector(NESTED), [0.3, 0.2, 0.4, 1.0])


def test_f_sky_vector_missing_prefix_raises() -> None:
    cov = ct.GaussianCovariance({"lsst": 0.4})
    with pytest.raises(ValueError, match="cmb"):
        cov.f_sky_vector(NESTED)


def sliced(cl_fn: ClFn, keep: tuple[str, ...]) -> ClFn:
    """``cl_fn`` restricted to the observables ``keep``."""
    idx = np.array([LABELS.index(lbl) for lbl in keep])

    def fn(theta: dict) -> ct.Cl:
        cl = cl_fn(theta)
        return ct.Cl(
            signal=cl.signal[:, idx][:, :, idx],
            noise=cl.noise[:, idx],
            ells=cl.ells,
            labels=keep,
        )

    return fn


RANGES = [{}, {"g": (5, 20), "g[1]": (8, 12), "bbh[0]": (3, 15)}]
RANGE_IDS = ["all", "per-label"]


def test_jacobian_shapes_labels_names(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    total, derivatives, jac_ells, labels, names = ct.jacobian(cl_fn, theta)
    assert total.shape == (len(ells), 3, 3)
    assert derivatives.shape == (len(ells), 3, 3, 4)
    np.testing.assert_array_equal(jac_ells, ells)
    assert labels == LABELS
    assert names == ("a[0]", "a[1]", "a[2]", "s")
    np.testing.assert_array_equal(total, cl_fn(theta).total)


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
def test_fisher_from_jacobian_subsets_equal_sliced_fisher(
    cl_fn: ClFn, theta: dict, ell_ranges: dict
) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    jac = ct.jacobian(cl_fn, theta)
    for glob, keep in [("g*", ("g[0]", "g[1]")), ("bbh*", ("bbh[0]",))]:
        np.testing.assert_allclose(
            ct.fisher_from_jacobian(jac, cov, observables=glob),
            ct.fisher(sliced(cl_fn, keep), theta, cov),
            rtol=1e-12,
        )


def test_fisher_from_jacobian_excluded_parameter_has_zero_row(
    cl_fn: ClFn, theta: dict
) -> None:
    jac = ct.jacobian(cl_fn, theta)
    gg = ct.fisher_from_jacobian(jac, ct.GaussianCovariance(F_SKY), observables="g*")
    s = jac[-1].index("s")  # only scales bbh[0]
    assert not gg[s].any() and not gg[:, s].any()


@pytest.mark.parametrize(
    "a, b",
    [("g*", ("g[[]0]", "g[[]1]")), ("*", None)],
    ids=["group-vs-bins", "star-vs-none"],
)
def test_fisher_from_jacobian_equivalent_globs(
    cl_fn: ClFn, theta: dict, a: str, b: tuple[str, ...] | None
) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g[1]": (8, 12)})
    jac = ct.jacobian(cl_fn, theta)
    np.testing.assert_array_equal(
        ct.fisher_from_jacobian(jac, cov, observables=a),
        ct.fisher_from_jacobian(jac, cov, observables=b),
    )


def test_fisher_from_jacobian_no_match_raises(cl_fn: ClFn, theta: dict) -> None:
    jac = ct.jacobian(cl_fn, theta)
    # fnmatch reads "[*]" as a character class, so this matches no label.
    with pytest.raises(ValueError, match="match none of the labels"):
        ct.fisher_from_jacobian(jac, ct.GaussianCovariance(F_SKY), observables="g[*]")


def test_fisher_is_a_jax_array_over_path_names(cl_fn: ClFn, theta: dict) -> None:
    F = ct.fisher(cl_fn, theta, ct.GaussianCovariance(F_SKY))
    n = len(ct.path_names(theta))
    assert isinstance(F, jax.Array) and F.shape == (n, n)


def test_matching_selects_names_by_glob() -> None:
    names = ("a[0]", "a[1]", "s", "b")
    assert ct.matching(names, "a*") == ["a[0]", "a[1]"]
    assert ct.matching(names, "s", "b") == ["s", "b"]
    assert ct.matching(names, "nothing*") == []


def test_to_fimx_labels_matrix_and_roundtrips_netcdf(
    cl_fn: ClFn, theta: dict, tmp_path
) -> None:
    fimx = pytest.importorskip("fimx")
    xr = pytest.importorskip("xarray")
    names = ct.path_names(theta)
    F = ct.to_fimx(ct.fisher(cl_fn, theta, ct.GaussianCovariance(F_SKY)), names)
    assert F.dims == ("row", "col") and F.row.values.tolist() == list(names)
    fiducials = xr.DataArray(
        np.asarray(ravel_pytree(theta)[0]), dims="row", coords={"row": list(names)}
    )
    path = tmp_path / "forecast.nc"
    fimx.dataset(F, {"fiducials": fiducials}).to_netcdf(path, engine="h5netcdf")
    loaded = xr.load_dataset(path, engine="h5netcdf")
    np.testing.assert_array_equal(loaded["fisher"].values, F.values)
    np.testing.assert_array_equal(loaded["fiducials"].values, fiducials.values)
    errors = fimx.errors(fimx.fix(F, ct.matching(names, "s")))
    assert errors.parameter.values.tolist() == ["a[0]", "a[1]", "a[2]"]
    assert np.all(errors.values > 0)

"""Tests for per-observable multipole ranges in ``GaussianCovariance`` and ``fisher``."""

from fnmatch import fnmatchcase

import jax
import numpy as np
import numpy.typing as npt
import pytest
from conftest import F_SKY, LABELS, ClFn
from jax import Array
from jax.flatten_util import ravel_pytree

import ellx
from ellx.fisher import observable_mask


def restricted_fisher(
    cl_fn: ClFn, theta: dict, cov: ellx.GaussianCovariance, ells: npt.NDArray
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
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_0": (5, 20), "g_1": (8, 12)})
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


def test_fisher_group_glob_equals_matching_exact_keys(cl_fn: ClFn, theta: dict) -> None:
    by_glob = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_*": (4, 25)})
    by_label = ellx.GaussianCovariance(
        F_SKY, ell_ranges={"g_0": (4, 25), "g_1": (4, 25)}
    )
    np.testing.assert_array_equal(
        ellx.fisher(cl_fn, theta, by_glob),
        ellx.fisher(cl_fn, theta, by_label),
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [
        {},
        {"g_*": (4, 25)},
        {"g_0": (5, 20), "g_1": (8, 12), "bbh_0": (3, 15)},
        {"g_0": (10, 29), "bbh_*": (2, 6)},  # disjoint: some multipoles keep one tracer
    ],
    ids=["all", "group", "per-label", "disjoint"],
)
def test_fisher_padded_ranges_equal_sliced_fisher(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray, ell_ranges: dict
) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    np.testing.assert_allclose(
        ellx.fisher(cl_fn, theta, cov),
        restricted_fisher(cl_fn, theta, cov, ells),
        rtol=1e-12,
    )


INF = (-np.inf, np.inf)


def test_resolve_ell_ranges_exact_key_resolves() -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_1": (8, 12)})
    assert cov.resolve_ell_ranges(LABELS) == [INF, (8, 12), INF]


def test_resolve_ell_ranges_glob_covers_group() -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_*": (5, 20)})
    assert cov.resolve_ell_ranges(LABELS) == [(5, 20), (5, 20), INF]


def test_resolve_ell_ranges_character_class_glob() -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"[gb]*_0": (5, 20)})
    assert cov.resolve_ell_ranges(LABELS) == [(5, 20), INF, (5, 20)]


def test_resolve_ell_ranges_exact_key_overlapping_glob_raises() -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_*": (5, 20), "g_1": (8, 12)})
    with pytest.raises(ValueError, match="g_1"):
        cov.resolve_ell_ranges(LABELS)


def test_resolve_ell_ranges_overlapping_globs_raise() -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_*": (5, 20), "*_1": (8, 12)})
    with pytest.raises(ValueError, match="g_1"):
        cov.resolve_ell_ranges(LABELS)


def test_f_sky_vector_exact_keys_and_globs_resolve() -> None:
    cov = ellx.GaussianCovariance({"g_0": 0.3, "g_1": 0.2, "bbh_*": 1.0})
    np.testing.assert_array_equal(cov.f_sky_vector(LABELS), [0.3, 0.2, 1.0])


def test_f_sky_vector_overlapping_rules_raise() -> None:
    cov = ellx.GaussianCovariance({"g_*": 0.4, "g_0": 0.3, "bbh_*": 1.0})
    with pytest.raises(ValueError, match="g_0"):
        cov.f_sky_vector(LABELS)


def test_f_sky_vector_missing_observable_raises() -> None:
    cov = ellx.GaussianCovariance({"g_*": 0.4})
    with pytest.raises(ValueError, match="bbh_0"):
        cov.f_sky_vector(LABELS)


@pytest.mark.parametrize(
    ("cov", "method"),
    [
        (
            ellx.GaussianCovariance({"g_*": 0.4, "bbh_*": 1.0, "kappa": 0.5}),
            "f_sky_vector",
        ),
        (
            ellx.GaussianCovariance(F_SKY, ell_ranges={"g_5": (5, 20)}),
            "resolve_ell_ranges",
        ),
        (
            ellx.GaussianCovariance(0.4, pair_ell_ranges={("g_5", "bbh_*"): (5, 20)}),
            "resolve_pair_ell_ranges",
        ),
        (
            ellx.GaussianCovariance(
                0.4, pair_f_sky={("kappa", "bbh_*"): 0.2}, footprint_model="nested"
            ),
            "f_sky_matrix",
        ),
    ],
    ids=["f_sky", "ell_ranges", "pair_ell_ranges", "pair_f_sky"],
)
def test_covariance_rule_matching_nothing_raises(
    cov: ellx.GaussianCovariance, method: str
) -> None:
    with pytest.raises(ValueError, match="match none"):
        getattr(cov, method)(LABELS)


def test_fisher_rule_matching_nothing_raises(cl_fn: ClFn, theta: dict) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_5": (5, 20)})
    with pytest.raises(ValueError, match="g_5"):
        ellx.fisher(cl_fn, theta, cov)


def restricted_cov(
    cov: ellx.GaussianCovariance, keep: tuple[str, ...]
) -> ellx.GaussianCovariance:
    """``cov`` without the field rules that match none of the observables ``keep``."""

    def used(rules: dict) -> dict:
        return {
            k: v for k, v in rules.items() if any(fnmatchcase(lbl, k) for lbl in keep)
        }

    assert isinstance(cov.f_sky, dict)
    return ellx.GaussianCovariance(
        used(cov.f_sky), ell_ranges=used(dict(cov.ell_ranges))
    )


def sliced(cl_fn: ClFn, keep: tuple[str, ...]) -> ClFn:
    """``cl_fn`` restricted to the observables ``keep``."""
    idx = np.array([LABELS.index(lbl) for lbl in keep])

    def fn(theta: dict) -> ellx.Cl:
        cl = cl_fn(theta)
        return ellx.Cl(
            signal=cl.signal[:, idx][:, :, idx],
            noise=cl.noise[:, idx],
            ells=cl.ells,
            labels=keep,
        )

    return fn


RANGES = [{}, {"g_0": (5, 20), "g_1": (8, 12), "bbh_0": (3, 15)}]
RANGE_IDS = ["all", "per-label"]


def test_jacobian_shapes_labels_names(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    jac = ellx.jacobian(cl_fn, theta)
    assert isinstance(jac, ellx.Jacobian)

    # Attribute access
    assert jac.total.shape == (len(ells), 3, 3)
    assert jac.derivatives.shape == (len(ells), 3, 3, 4)
    np.testing.assert_array_equal(jac.ells, ells)
    assert jac.labels == LABELS
    assert jac.names == ("a.0", "a.1", "a.2", "s")
    np.testing.assert_array_equal(jac.total, cl_fn(theta).total)

    # Positional indexing and unpacking
    assert jac[-1] == jac.names
    assert jac[0] is jac.total
    total, derivatives, jac_ells, labels, names = jac
    assert total is jac.total
    assert derivatives is jac.derivatives
    assert jac_ells is jac.ells
    assert labels is jac.labels
    assert names is jac.names


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
def test_fisher_from_jacobian_subsets_equal_sliced_fisher(
    cl_fn: ClFn, theta: dict, ell_ranges: dict
) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    jac = ellx.jacobian(cl_fn, theta)
    for glob, keep in [("g*", ("g_0", "g_1")), ("bbh*", ("bbh_0",))]:
        np.testing.assert_allclose(
            ellx.fisher_from_jacobian(jac, cov, observables=glob),
            ellx.fisher(sliced(cl_fn, keep), theta, restricted_cov(cov, keep)),
            rtol=1e-12,
        )


def test_fisher_from_jacobian_excluded_parameter_has_zero_row(
    cl_fn: ClFn, theta: dict
) -> None:
    jac = ellx.jacobian(cl_fn, theta)
    gg = ellx.fisher_from_jacobian(
        jac, ellx.GaussianCovariance(F_SKY), observables="g*"
    )
    s = jac[-1].index("s")  # only scales bbh_0
    assert not gg[s].any() and not gg[:, s].any()


@pytest.mark.parametrize(
    "a, b",
    [("g*", ("g_0", "g_1")), ("g_*", ("g_0", "g_1")), ("*", None)],
    ids=["group-vs-bins", "underscore-glob-vs-bins", "star-vs-none"],
)
def test_fisher_from_jacobian_equivalent_globs(
    cl_fn: ClFn, theta: dict, a: str, b: tuple[str, ...] | None
) -> None:
    cov = ellx.GaussianCovariance(F_SKY, ell_ranges={"g_1": (8, 12)})
    jac = ellx.jacobian(cl_fn, theta)
    np.testing.assert_array_equal(
        ellx.fisher_from_jacobian(jac, cov, observables=a),
        ellx.fisher_from_jacobian(jac, cov, observables=b),
    )


def test_fisher_from_jacobian_no_match_raises(cl_fn: ClFn, theta: dict) -> None:
    jac = ellx.jacobian(cl_fn, theta)
    with pytest.raises(ValueError, match="match none of the observables"):
        ellx.fisher_from_jacobian(
            jac, ellx.GaussianCovariance(F_SKY), observables="kappa*"
        )


def test_fisher_is_a_jax_array_over_path_names(cl_fn: ClFn, theta: dict) -> None:
    F = ellx.fisher(cl_fn, theta, ellx.GaussianCovariance(F_SKY))
    n = len(ellx.path_names(theta))
    assert isinstance(F, jax.Array) and F.shape == (n, n)


def test_matching_selects_names_by_glob() -> None:
    names = ("a.0", "a.1", "s", "b")
    assert ellx.matching(names, "a*") == ["a.0", "a.1"]
    assert ellx.matching(names, "a.*") == ["a.0", "a.1"]
    assert ellx.matching(names, "a.0") == ["a.0"]
    assert ellx.matching(names, "s", "b") == ["s", "b"]
    assert ellx.matching(names, "nothing*") == []


def test_to_fimx_labels_matrix_and_roundtrips_hdf5(
    cl_fn: ClFn, theta: dict, tmp_path
) -> None:
    fimx = pytest.importorskip("fimx")
    xr = pytest.importorskip("xarray")
    names = ellx.path_names(theta)
    F = ellx.to_fimx(ellx.fisher(cl_fn, theta, ellx.GaussianCovariance(F_SKY)), names)
    assert F.dims == ("row", "col") and F.row.values.tolist() == list(names)
    fiducials = xr.DataArray(
        np.asarray(ravel_pytree(theta)[0]), dims="row", coords={"row": list(names)}
    )
    path = tmp_path / "forecast.h5"
    fimx.dataset(F, {"fiducials": fiducials}).to_netcdf(path, engine="h5netcdf")
    loaded = xr.load_dataset(path, engine="h5netcdf")
    np.testing.assert_array_equal(loaded["fisher"].values, F.values)
    np.testing.assert_array_equal(loaded["fiducials"].values, fiducials.values)
    errors = fimx.errors(fimx.fix(F, ellx.matching(names, "s")))
    assert errors.parameter.values.tolist() == ["a.0", "a.1", "a.2"]
    assert np.all(errors.values > 0)


def reference_spectra_fisher(
    cl_fn: ClFn,
    theta: dict,
    cov: ellx.GaussianCovariance,
    ells: npt.NDArray,
    *,
    observables: str | tuple[str, ...] | None = None,
    differentiate_noise: bool = True,
) -> npt.NDArray:
    """Independent dense-covariance reference for ``fisher_from_spectra``."""
    flat, unravel = ravel_pytree(theta)

    def total(x: Array) -> Array:
        cl = cl_fn(unravel(x))
        noise = cl.noise if differentiate_noise else jax.lax.stop_gradient(cl.noise)
        return cl.signal + noise[:, :, None] * jax.numpy.eye(len(cl.labels))

    c_all = np.asarray(total(flat), dtype=float)
    dc_all = np.asarray(jax.jacfwd(total)(flat), dtype=float)
    a, b, active = cov.unique_pair_selection(ells, LABELS, observables)
    f_pair = cov.pair_f_sky_vector(LABELS)
    overlap = np.minimum(f_pair[:, None], f_pair[None, :])
    geom = overlap / np.outer(f_pair, f_pair)

    out = np.zeros((flat.size, flat.size), dtype=float)
    for li, ell in enumerate(ells):
        sel = np.flatnonzero(active[li])
        if sel.size == 0:
            continue
        ia, ib = a[sel], b[sel]
        c = c_all[li]
        # Full fiducial spectra (including excluded pairs) enter the Knox covariance
        knox_block = (
            (
                c[ia[:, None], ia[None, :]] * c[ib[:, None], ib[None, :]]
                + c[ia[:, None], ib[None, :]] * c[ib[:, None], ia[None, :]]
            )
            / (2.0 * ell + 1.0)
            * geom[np.ix_(sel, sel)]
        )
        j_block = dc_all[li, ia, ib, :]
        out += j_block.T @ np.linalg.solve(knox_block, j_block)
    return out


def test_pair_ell_ranges_issue_example_and_symmetry(ells: npt.NDArray) -> None:
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g_*", "g_*"): (10, 25),
            ("g_*", "bbh_*"): (4, 25),
            ("bbh_*", "bbh_*"): (4, 25),
        },
    )
    mask = np.asarray(cov.pair_mask(ells, LABELS))
    np.testing.assert_array_equal(mask, np.swapaxes(mask, 1, 2))
    gg_expected = (ells >= 10) & (ells <= 25)
    gb_expected = (ells >= 4) & (ells <= 25)
    for i in (0, 1):
        for j in (0, 1):
            np.testing.assert_array_equal(mask[:, i, j], gg_expected)
        np.testing.assert_array_equal(mask[:, i, 2], gb_expected)
        np.testing.assert_array_equal(mask[:, 2, i], gb_expected)
    np.testing.assert_array_equal(mask[:, 2, 2], gb_expected)


def test_pair_ell_ranges_rule_overrides_field_intersection() -> None:
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        ell_ranges={"g_*": (2, 100), "bbh_*": (8, 200)},
        pair_ell_ranges={("g_*", "g_*"): (10, 90)},
    )
    ranges = cov.resolve_pair_ell_ranges(LABELS)
    assert tuple(ranges[0, 1]) == (10.0, 90.0)
    assert tuple(ranges[0, 2]) == (8.0, 100.0)


def test_pair_ell_ranges_unordered_pair_matches_either_orientation() -> None:
    forward = ellx.GaussianCovariance(0.4, pair_ell_ranges={("g_*", "bbh_*"): (4, 25)})
    backward = ellx.GaussianCovariance(0.4, pair_ell_ranges={("bbh_*", "g_*"): (4, 25)})
    np.testing.assert_array_equal(
        forward.resolve_pair_ell_ranges(LABELS),
        backward.resolve_pair_ell_ranges(LABELS),
    )
    assert tuple(forward.resolve_pair_ell_ranges(LABELS)[2, 0]) == (4.0, 25.0)


def test_pair_ell_ranges_exact_rule_overlapping_glob_rule_raises() -> None:
    cov = ellx.GaussianCovariance(
        0.4, pair_ell_ranges={("g_*", "g_*"): (5, 20), ("g_0", "g_1"): (8, 20)}
    )
    with pytest.raises(ValueError, match="g_0"):
        cov.resolve_pair_ell_ranges(LABELS)


def test_pair_f_sky_overlapping_rules_raise() -> None:
    cov = ellx.GaussianCovariance(
        0.4,
        pair_f_sky={("g_*", "bbh_*"): 0.2, ("g_0", "*"): 0.3},
        footprint_model="nested",
    )
    with pytest.raises(ValueError, match="bbh_0"):
        cov.f_sky_matrix(LABELS)


def test_pair_mapping_reversed_duplicate_keys_raise_as_ambiguous() -> None:
    cov_ell = ellx.GaussianCovariance(
        0.4,
        pair_ell_ranges={("g_*", "bbh_*"): (5, 20), ("bbh_*", "g_*"): (5, 20)},
    )
    with pytest.raises(ValueError, match="all match pair"):
        cov_ell.resolve_pair_ell_ranges(LABELS)

    cov_f = ellx.GaussianCovariance(
        0.4,
        pair_f_sky={("g_*", "bbh_*"): 0.2, ("bbh_*", "g_*"): 0.3},
        footprint_model="nested",
    )
    with pytest.raises(ValueError, match="all match pair"):
        cov_f.f_sky_matrix(LABELS)


def test_pair_mapping_reversed_duplicate_keys_matching_nothing_raise_as_unused() -> (
    None
):
    cov = ellx.GaussianCovariance(
        0.4, pair_ell_ranges={("g_5", "bbh_*"): (5, 20), ("bbh_*", "g_5"): (5, 20)}
    )
    with pytest.raises(ValueError, match="match none"):
        cov.resolve_pair_ell_ranges(LABELS)


def test_pair_mapping_non_pair_key_raises() -> None:
    cov = ellx.GaussianCovariance(0.4, pair_ell_ranges={"g_*": (5, 20)})  # type: ignore[dict-item]
    with pytest.raises(ValueError, match="pairs"):
        cov.resolve_pair_ell_ranges(LABELS)


def test_pair_f_sky_requires_explicit_footprint_model() -> None:
    cov_missing_model = ellx.GaussianCovariance(
        f_sky=0.4, pair_f_sky={("g_*", "bbh_*"): 0.2}
    )
    with pytest.raises(ValueError, match="footprint_model='nested'"):
        cov_missing_model.f_sky_matrix(LABELS)

    cov_bad_model = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_f_sky={("g_*", "bbh_*"): 0.2},
        footprint_model="arbitrary",  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="footprint_model"):
        cov_bad_model.f_sky_matrix(LABELS)


def test_pair_f_sky_resolution_and_geometry() -> None:
    cov = ellx.GaussianCovariance(
        f_sky={"g_*": 0.4},
        pair_f_sky={
            ("g_*", "bbh_*"): 0.2,
            ("bbh_*", "bbh_*"): 0.6,
            ("g_1", "g_1"): 0.35,
        },
        footprint_model="nested",
    )
    mat = cov.f_sky_matrix(LABELS)
    expected_mat = np.array(
        [
            [0.4, 0.4, 0.2],
            [0.4, 0.35, 0.2],
            [0.2, 0.2, 0.6],
        ]
    )
    np.testing.assert_allclose(mat, expected_mat)

    f_pair = cov.pair_f_sky_vector(LABELS)
    np.testing.assert_allclose(f_pair, [0.4, 0.4, 0.2, 0.35, 0.2, 0.6])
    geom = cov.pair_geometry(LABELS)
    expected_geom = np.minimum(f_pair[:, None], f_pair[None, :]) / np.outer(
        f_pair, f_pair
    )
    np.testing.assert_allclose(geom, expected_geom)
    assert np.all(np.linalg.eigvalsh(geom) >= -1e-14)


def test_fisher_from_jacobian_rejects_pair_settings(cl_fn: ClFn, theta: dict) -> None:
    jac = ellx.jacobian(cl_fn, theta)
    for kw in [
        {"pair_ell_ranges": {("g_*", "g_*"): (10, 20)}},
        {"pair_f_sky": {("g_*", "bbh_*"): 0.2}, "footprint_model": "nested"},
        {"footprint_model": "nested"},
    ]:
        cov = ellx.GaussianCovariance(0.4, **kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fisher_from_spectra"):
            ellx.fisher_from_jacobian(jac, cov)


def test_fisher_from_spectra_matches_dense_reference_mixed_cuts_and_pair_f_sky(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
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
    jac = ellx.jacobian(cl_fn, theta)
    F = ellx.fisher_from_spectra(jac, cov)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    np.testing.assert_allclose(F, ref, rtol=1e-12)


def test_fisher_from_spectra_retains_excluded_spectra_in_active_covariance(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    """Excluding gg below ell=15 still uses gg to form the variance of gb."""
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g_*", "g_*"): (15, 25),
            ("g_*", "bbh_*"): (2, 10),
            ("bbh_*", "bbh_*"): (15, 25),
        },
    )
    jac = ellx.jacobian(cl_fn, theta)
    F = ellx.fisher_from_spectra(jac, cov)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    np.testing.assert_allclose(F, ref, rtol=1e-12)

    total, derivatives, jac_ells, labels, names = jac
    low_ell = jac_ells < 15
    total_modified = total.at[:, 0, 0].set(
        jax.numpy.where(low_ell, total[:, 0, 0] * 2.0, total[:, 0, 0])
    )
    jac_modified = (total_modified, derivatives, jac_ells, labels, names)
    F_modified = ellx.fisher_from_spectra(jac_modified, cov)
    assert not np.allclose(F, F_modified)


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
@pytest.mark.parametrize("observables", [None, "g*", "bbh*"])
def test_fisher_from_spectra_agrees_with_trace_for_uniform_f_sky_and_complete_subsets(
    cl_fn: ClFn, theta: dict, ell_ranges: dict, observables: str | None
) -> None:
    cov = ellx.GaussianCovariance(0.4, ell_ranges=ell_ranges)
    jac = ellx.jacobian(cl_fn, theta)
    np.testing.assert_allclose(
        ellx.fisher_from_spectra(jac, cov, observables=observables),
        ellx.fisher_from_jacobian(jac, cov, observables=observables),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("batch_size", [1, 3, 7, 32, None])
def test_fisher_from_spectra_batch_sizes_and_empty_selections(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray, batch_size: int | None
) -> None:
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g_*", "g_*"): (14, 24),
            ("g_*", "bbh_*"): (5, 18),
            ("bbh_*", "bbh_*"): (8, 22),
        },
        pair_f_sky={
            ("g_*", "g_*"): 0.4,
            ("g_*", "bbh_*"): 0.25,
            ("bbh_*", "bbh_*"): 0.7,
        },
        footprint_model="nested",
    )
    jac = ellx.jacobian(cl_fn, theta)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    F = ellx.fisher_from_spectra(jac, cov, ell_batch_size=batch_size)
    np.testing.assert_allclose(F, ref, rtol=1e-12)

    cov_empty = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g_*", "g_*"): (100, 200),
            ("g_*", "bbh_*"): (100, 200),
            ("bbh_*", "bbh_*"): (100, 200),
        },
    )
    F_empty = ellx.fisher_from_spectra(jac, cov_empty, ell_batch_size=batch_size)
    np.testing.assert_array_equal(F_empty, np.zeros_like(ref))


def test_fisher_from_spectra_reusable_jacobian_and_noise_derivatives(
    ells: npt.NDArray, theta: dict
) -> None:
    """Reusable Jacobian with parameter-dependent noise matches dense reference."""
    rho = jax.numpy.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    ell = jax.numpy.asarray(ells, dtype=float)
    shape = 1.0 / (ell + 10.0) ** 2

    def noisy_cl_fn(th: dict) -> ellx.Cl:
        amp = th["a"] * jax.numpy.array([1.0, 1.0, th["s"]])
        signal = shape[:, None, None] * (amp[:, None] * amp[None, :] * rho)
        noise = jax.numpy.broadcast_to(
            jax.numpy.array([1e-3 * th["s"], 2e-3, 5e-3 * th["a"][2]]),
            (len(ells), len(LABELS)),
        )
        return ellx.Cl(signal=signal, noise=noise, ells=ell, labels=LABELS)

    for diff_noise in (True, False):
        jac = ellx.jacobian(noisy_cl_fn, theta, differentiate_noise=diff_noise)
        cov_a = ellx.GaussianCovariance(
            f_sky=0.4,
            pair_ell_ranges={("g_*", "g_*"): (10, 25), ("g_*", "bbh_*"): (3, 25)},
            pair_f_sky={("g_*", "bbh_*"): 0.2},
            footprint_model="nested",
        )
        cov_b = ellx.GaussianCovariance(
            f_sky={"g_*": 0.3, "bbh_*": 0.8},
            ell_ranges={"bbh_*": (5, 20)},
        )
        np.testing.assert_allclose(
            ellx.fisher_from_spectra(jac, cov_a),
            reference_spectra_fisher(
                noisy_cl_fn, theta, cov_a, ells, differentiate_noise=diff_noise
            ),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            ellx.fisher_from_spectra(jac, cov_b, observables="g*"),
            reference_spectra_fisher(
                noisy_cl_fn,
                theta,
                cov_b,
                ells,
                observables="g*",
                differentiate_noise=diff_noise,
            ),
            rtol=1e-12,
        )


def test_fisher_from_spectra_singular_covariance_raises_naming_ell(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    jac = ellx.jacobian(cl_fn, theta)
    bad_total = jac.total.at[4].set(0.0)
    bad_jac = jac._replace(total=bad_total)
    cov = ellx.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={("g_*", "g_*"): (10, 25), ("g_*", "bbh_*"): (2, 25)},
    )
    with pytest.raises(ValueError, match=rf"ell = \[{float(ells[4])}\]"):
        ellx.fisher_from_spectra(bad_jac, cov)


def test_format_path_and_path_names_dot_notation() -> None:
    from jax.tree_util import DictKey, FlattenedIndexKey, GetAttrKey, SequenceKey

    from ellx.params import format_path

    assert (
        format_path((DictKey("lsst"), DictKey("g"), SequenceKey(3), GetAttrKey("b")))
        == ".lsst.g.3.b"
    )
    assert format_path((SequenceKey(3), DictKey("terms"), FlattenedIndexKey(1))) == (
        ".3.terms.1"
    )

    tree = {
        "cosmo": {"fNL": 0.0},
        "g": [{"b": 1.2}, {"b": 1.5}],
        "mat": np.zeros((2, 2)),
    }
    assert ellx.path_names(tree) == (
        "cosmo.fNL",
        "g.0.b",
        "g.1.b",
        "mat.0.0",
        "mat.0.1",
        "mat.1.0",
        "mat.1.1",
    )


@pytest.mark.parametrize("bad_key", ["", "a.b", "g[0]", "g]", "g*", "a b", "a-b"])
def test_path_names_invalid_dict_key_raises(bad_key: str) -> None:
    with pytest.raises(ValueError, match="letters, digits and underscores"):
        ellx.path_names({bad_key: 1.0})


def test_path_names_non_string_dict_key_raises() -> None:
    with pytest.raises(TypeError, match="pytree dict keys must be strings"):
        ellx.path_names({1: 1.0})


def test_select_and_observables_single_bin_and_wildcard_globs(
    cl_fn: ClFn, theta: dict
) -> None:
    np.testing.assert_array_equal(ellx.select(LABELS, "g_0"), [True, False, False])
    np.testing.assert_array_equal(ellx.select(LABELS, "g_*"), [True, True, False])
    jac = ellx.jacobian(cl_fn, theta)
    cov = ellx.GaussianCovariance(F_SKY)
    np.testing.assert_allclose(
        ellx.fisher_from_jacobian(jac, cov, observables="g_0"),
        ellx.fisher(sliced(cl_fn, ("g_0",)), theta, restricted_cov(cov, ("g_0",))),
        rtol=1e-12,
    )


def test_observable_mask_matches_globs() -> None:
    np.testing.assert_array_equal(
        observable_mask(LABELS, ["g_0", "bbh_*"]), [True, False, True]
    )


def test_observable_mask_dead_glob_among_live_ones_raises() -> None:
    with pytest.raises(ValueError, match="kappa"):
        observable_mask(LABELS, ["g_*", "kappa*"])


@pytest.mark.parametrize("empty", [[], ()])
def test_observable_mask_empty_selection_raises(empty: list | tuple) -> None:
    with pytest.raises(ValueError, match="at least one glob"):
        observable_mask(LABELS, empty)

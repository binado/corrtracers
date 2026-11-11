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
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (5, 20), "g.1": (8, 12)})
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
    [{"g": (5, 20), "g.1": (8, 12)}, {"g.1": (8, 12), "g": (5, 20)}],
    ids=["group-first", "label-first"],
)
def test_resolve_ell_ranges_label_and_group_label_wins(ell_ranges: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    assert cov.resolve_ell_ranges(LABELS) == [(5, 20), (8, 12), (-np.inf, np.inf)]


def test_fisher_group_keys_equal_matching_label_keys(cl_fn: ClFn, theta: dict) -> None:
    by_group = ct.GaussianCovariance(F_SKY, ell_ranges={"g": (4, 25)})
    by_label = ct.GaussianCovariance(F_SKY, ell_ranges={"g.0": (4, 25), "g.1": (4, 25)})
    np.testing.assert_array_equal(
        ct.fisher(cl_fn, theta, by_group),
        ct.fisher(cl_fn, theta, by_label),
    )


@pytest.mark.parametrize(
    "ell_ranges",
    [
        {},
        {"g": (4, 25)},
        {"g": (5, 20), "g.1": (8, 12), "bbh.0": (3, 15)},
        {"g.0": (10, 29), "bbh": (2, 6)},  # disjoint: some multipoles keep one tracer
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
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g.2": (5, 20)})
    with pytest.raises(ValueError, match=r"g\.2"):
        cov.pair_mask(ells, LABELS)


def test_fisher_unknown_label_in_present_group_raises(cl_fn: ClFn, theta: dict) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g.2": (5, 20)})
    with pytest.raises(ValueError, match=r"g\.2"):
        ct.fisher(cl_fn, theta, cov)


def test_pair_mask_keys_of_absent_group_are_ignored(ells: npt.NDArray) -> None:
    cov = ct.GaussianCovariance(
        F_SKY, ell_ranges={"kappa": (8, 500), "kappa.0": (8, 100)}
    )
    assert np.asarray(cov.pair_mask(ells, LABELS)).all()


NESTED = ("lsst.g.0", "lsst.g.1", "lsst.n.0", "cmb")
INF = (-np.inf, np.inf)


def test_resolve_ell_ranges_prefix_key_covers_nested_labels() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst": (5, 20)})
    assert cov.resolve_ell_ranges(NESTED) == [(5, 20)] * 3 + [INF]


def test_resolve_ell_ranges_longest_prefix_wins() -> None:
    cov = ct.GaussianCovariance(
        F_SKY,
        ell_ranges={"lsst": (5, 20), "lsst.g": (6, 21), "lsst.g.1": (7, 22)},
    )
    assert cov.resolve_ell_ranges(NESTED) == [(6, 21), (7, 22), (5, 20), INF]


def test_resolve_ell_ranges_prefix_is_not_substring() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst.g": (5, 20), "cm": (1, 2)})
    assert cov.resolve_ell_ranges(NESTED) == [(5, 20), (5, 20), INF, INF]


def test_resolve_ell_ranges_unknown_nested_label_raises() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"lsst.g.5": (5, 20)})
    with pytest.raises(ValueError, match=r"lsst\.g\.5"):
        cov.resolve_ell_ranges(NESTED)


def test_resolve_ell_ranges_keys_of_absent_nested_prefix_ignored() -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"des.g.5": (5, 20)})
    assert cov.resolve_ell_ranges(NESTED) == [INF] * 4


def test_f_sky_vector_prefix_keys_longest_wins() -> None:
    cov = ct.GaussianCovariance(
        {"lsst": 0.4, "lsst.g": 0.3, "lsst.g.1": 0.2, "cmb": 1.0}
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


RANGES = [{}, {"g": (5, 20), "g.1": (8, 12), "bbh.0": (3, 15)}]
RANGE_IDS = ["all", "per-label"]


def test_jacobian_shapes_labels_names(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    jac = ct.jacobian(cl_fn, theta)
    assert isinstance(jac, ct.Jacobian)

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
    cov = ct.GaussianCovariance(F_SKY, ell_ranges=ell_ranges)
    jac = ct.jacobian(cl_fn, theta)
    for glob, keep in [("g*", ("g.0", "g.1")), ("bbh*", ("bbh.0",))]:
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
    s = jac[-1].index("s")  # only scales bbh.0
    assert not gg[s].any() and not gg[:, s].any()


@pytest.mark.parametrize(
    "a, b",
    [("g*", ("g.0", "g.1")), ("g.*", ("g.0", "g.1")), ("*", None)],
    ids=["group-vs-bins", "dot-glob-vs-bins", "star-vs-none"],
)
def test_fisher_from_jacobian_equivalent_globs(
    cl_fn: ClFn, theta: dict, a: str, b: tuple[str, ...] | None
) -> None:
    cov = ct.GaussianCovariance(F_SKY, ell_ranges={"g.1": (8, 12)})
    jac = ct.jacobian(cl_fn, theta)
    np.testing.assert_array_equal(
        ct.fisher_from_jacobian(jac, cov, observables=a),
        ct.fisher_from_jacobian(jac, cov, observables=b),
    )


def test_fisher_from_jacobian_no_match_raises(cl_fn: ClFn, theta: dict) -> None:
    jac = ct.jacobian(cl_fn, theta)
    with pytest.raises(ValueError, match="match none of the labels"):
        ct.fisher_from_jacobian(jac, ct.GaussianCovariance(F_SKY), observables="kappa*")


def test_fisher_is_a_jax_array_over_path_names(cl_fn: ClFn, theta: dict) -> None:
    F = ct.fisher(cl_fn, theta, ct.GaussianCovariance(F_SKY))
    n = len(ct.path_names(theta))
    assert isinstance(F, jax.Array) and F.shape == (n, n)


def test_matching_selects_names_by_glob() -> None:
    names = ("a.0", "a.1", "s", "b")
    assert ct.matching(names, "a*") == ["a.0", "a.1"]
    assert ct.matching(names, "a.*") == ["a.0", "a.1"]
    assert ct.matching(names, "a.0") == ["a.0"]
    assert ct.matching(names, "s", "b") == ["s", "b"]
    assert ct.matching(names, "nothing*") == []


def test_to_fimx_labels_matrix_and_roundtrips_hdf5(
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
    path = tmp_path / "forecast.h5"
    fimx.dataset(F, {"fiducials": fiducials}).to_netcdf(path, engine="h5netcdf")
    loaded = xr.load_dataset(path, engine="h5netcdf")
    np.testing.assert_array_equal(loaded["fisher"].values, F.values)
    np.testing.assert_array_equal(loaded["fiducials"].values, fiducials.values)
    errors = fimx.errors(fimx.fix(F, ct.matching(names, "s")))
    assert errors.parameter.values.tolist() == ["a.0", "a.1", "a.2"]
    assert np.all(errors.values > 0)


def reference_spectra_fisher(
    cl_fn: ClFn,
    theta: dict,
    cov: ct.GaussianCovariance,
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
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g", "g"): (10, 25),
            ("g", "bbh"): (4, 25),
            ("bbh", "bbh"): (4, 25),
        },
    )
    mask = np.asarray(cov.pair_mask(ells, LABELS))
    # Symmetric across observable axes
    np.testing.assert_array_equal(mask, np.swapaxes(mask, 1, 2))
    gg_expected = (ells >= 10) & (ells <= 25)
    gb_expected = (ells >= 4) & (ells <= 25)
    # (g, g) applies to both auto-bins and cross-bins (g[0], g[1])
    for i in (0, 1):
        for j in (0, 1):
            np.testing.assert_array_equal(mask[:, i, j], gg_expected)
        np.testing.assert_array_equal(mask[:, i, 2], gb_expected)
        np.testing.assert_array_equal(mask[:, 2, i], gb_expected)
    np.testing.assert_array_equal(mask[:, 2, 2], gb_expected)


def test_pair_precedence_partial_order_and_field_fallback() -> None:
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        ell_ranges={"lsst": (2, 100), "cmb": (8, 200)},
        pair_ell_ranges={
            ("lsst", "lsst"): (10, 90),
            ("lsst", "lsst.g"): (20, 80),
            ("lsst.g", "lsst.g.1"): (30, 70),
            ("lsst.g.1", "lsst.g.1"): (40, 60),
        },
    )
    ranges = cov.resolve_pair_ell_ranges(NESTED)
    # ("lsst.g.0", "lsst.g.0") -> matches ("lsst", "lsst") and ("lsst", "lsst.g"); latter wins
    assert tuple(ranges[0, 0]) == (20.0, 80.0)
    # ("lsst.g.0", "lsst.g.1") -> ("lsst.g", "lsst.g.1") beats ("lsst", "lsst.g")
    assert tuple(ranges[0, 1]) == (30.0, 70.0)
    assert tuple(ranges[1, 0]) == (30.0, 70.0)
    # ("lsst.g.1", "lsst.g.1") -> exact ("lsst.g.1", "lsst.g.1") wins
    assert tuple(ranges[1, 1]) == (40.0, 60.0)
    # ("lsst.n.0", "lsst.n.0") -> ("lsst", "lsst") wins
    assert tuple(ranges[2, 2]) == (10.0, 90.0)
    # ("lsst.g.0", "cmb") -> no pair rule matches; falls back to intersection of (2, 100) and (8, 200)
    assert tuple(ranges[0, 3]) == (8.0, 100.0)


def test_pair_precedence_incomparable_rules_raise() -> None:
    labels = ("lsst.g.0", "lsst.g.1", "des.k.0")
    incomparable_1 = {
        ("lsst.g.0", "lsst.g"): (5, 20),
        ("lsst.g", "lsst.g.1"): (8, 20),
    }
    cov1 = ct.GaussianCovariance(0.4, pair_ell_ranges=incomparable_1)
    with pytest.raises(ValueError, match="conflicting incomparable rules"):
        cov1.resolve_pair_ell_ranges(labels)

    incomparable_2 = {("lsst.g.0", "des"): (5, 20), ("lsst", "des.k"): (8, 20)}
    cov2 = ct.GaussianCovariance(0.4, pair_ell_ranges=incomparable_2)
    with pytest.raises(ValueError, match="conflicting incomparable rules"):
        cov2.resolve_pair_ell_ranges(labels)


def test_pair_mapping_duplicate_reversed_keys_raise() -> None:
    cov_ell = ct.GaussianCovariance(
        0.4, pair_ell_ranges={("g", "bbh"): (5, 20), ("bbh", "g"): (5, 20)}
    )
    with pytest.raises(ValueError, match="duplicate reversed pair keys"):
        cov_ell.resolve_pair_ell_ranges(LABELS)

    cov_f = ct.GaussianCovariance(
        0.4,
        pair_f_sky={("g", "bbh"): 0.2, ("bbh", "g"): 0.3},
        footprint_model="nested",
    )
    with pytest.raises(ValueError, match="duplicate reversed pair keys"):
        cov_f.f_sky_matrix(LABELS)


def test_pair_mapping_unknown_and_absent_keys() -> None:
    # Unknown bin in a present prefix raises
    cov_bad = ct.GaussianCovariance(0.4, pair_ell_ranges={("g.5", "bbh"): (5, 20)})
    with pytest.raises(ValueError, match=r"g\.5"):
        cov_bad.resolve_pair_ell_ranges(LABELS)

    # Absent prefix is ignored
    cov_absent = ct.GaussianCovariance(
        0.4,
        pair_ell_ranges={("kappa.0", "g"): (5, 20)},
        pair_f_sky={("kappa", "bbh"): 0.2},
        footprint_model="nested",
    )
    assert np.all(cov_absent.f_sky_matrix(LABELS) == 0.4)


def test_pair_f_sky_requires_explicit_footprint_model() -> None:
    cov_missing_model = ct.GaussianCovariance(f_sky=0.4, pair_f_sky={("g", "bbh"): 0.2})
    with pytest.raises(ValueError, match="footprint_model='nested'"):
        cov_missing_model.f_sky_matrix(LABELS)

    cov_bad_model = ct.GaussianCovariance(
        f_sky=0.4,
        pair_f_sky={("g", "bbh"): 0.2},
        footprint_model="arbitrary",  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="footprint_model"):
        cov_bad_model.f_sky_matrix(LABELS)


def test_pair_f_sky_resolution_and_geometry() -> None:
    cov = ct.GaussianCovariance(
        f_sky={"g": 0.4},
        pair_f_sky={("g", "bbh"): 0.2, ("bbh", "bbh"): 0.6, ("g.1", "g.1"): 0.35},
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
    jac = ct.jacobian(cl_fn, theta)
    for kw in [
        {"pair_ell_ranges": {("g", "g"): (10, 20)}},
        {"pair_f_sky": {("g", "bbh"): 0.2}, "footprint_model": "nested"},
        {"footprint_model": "nested"},
    ]:
        cov = ct.GaussianCovariance(0.4, **kw)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="fisher_from_spectra"):
            ct.fisher_from_jacobian(jac, cov)


def test_fisher_from_spectra_matches_dense_reference_mixed_cuts_and_pair_f_sky(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g", "g"): (12, 26),
            ("g", "bbh"): (4, 26),
            ("bbh", "bbh"): (4, 26),
            ("g.0", "g.1"): (8, 22),
        },
        pair_f_sky={
            ("g", "g"): 0.4,
            ("g", "bbh"): 0.2,
            ("bbh", "bbh"): 0.6,
            ("g.1", "bbh.0"): 0.15,
        },
        footprint_model="nested",
    )
    jac = ct.jacobian(cl_fn, theta)
    F = ct.fisher_from_spectra(jac, cov)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    np.testing.assert_allclose(F, ref, rtol=1e-12)


def test_fisher_from_spectra_retains_excluded_spectra_in_active_covariance(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray
) -> None:
    """Excluding gg below ell=15 still uses gg to form the variance of gb."""
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g", "g"): (15, 25),
            ("g", "bbh"): (2, 10),
            ("bbh", "bbh"): (15, 25),
        },
    )
    jac = ct.jacobian(cl_fn, theta)
    F = ct.fisher_from_spectra(jac, cov)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    np.testing.assert_allclose(F, ref, rtol=1e-12)

    # Perturbing fiducial C_gg at ell < 15 (while keeping dC unchanged) must change F!
    total, derivatives, jac_ells, labels, names = jac
    low_ell = jac_ells < 15
    total_modified = total.at[:, 0, 0].set(
        jax.numpy.where(low_ell, total[:, 0, 0] * 2.0, total[:, 0, 0])
    )
    jac_modified = (total_modified, derivatives, jac_ells, labels, names)
    F_modified = ct.fisher_from_spectra(jac_modified, cov)
    assert not np.allclose(F, F_modified)


@pytest.mark.parametrize("ell_ranges", RANGES, ids=RANGE_IDS)
@pytest.mark.parametrize("observables", [None, "g*", "bbh*"])
def test_fisher_from_spectra_agrees_with_trace_for_uniform_f_sky_and_complete_subsets(
    cl_fn: ClFn, theta: dict, ell_ranges: dict, observables: str | None
) -> None:
    cov = ct.GaussianCovariance(0.4, ell_ranges=ell_ranges)
    jac = ct.jacobian(cl_fn, theta)
    np.testing.assert_allclose(
        ct.fisher_from_spectra(jac, cov, observables=observables),
        ct.fisher_from_jacobian(jac, cov, observables=observables),
        rtol=1e-12,
        atol=1e-14,
    )


@pytest.mark.parametrize("batch_size", [1, 3, 7, 32, None])
def test_fisher_from_spectra_batch_sizes_and_empty_selections(
    cl_fn: ClFn, theta: dict, ells: npt.NDArray, batch_size: int | None
) -> None:
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g", "g"): (14, 24),
            ("g", "bbh"): (5, 18),
            ("bbh", "bbh"): (8, 22),
        },
        pair_f_sky={
            ("g", "g"): 0.4,
            ("g", "bbh"): 0.25,
            ("bbh", "bbh"): 0.7,
        },
        footprint_model="nested",
    )
    jac = ct.jacobian(cl_fn, theta)
    ref = reference_spectra_fisher(cl_fn, theta, cov, ells)
    F = ct.fisher_from_spectra(jac, cov, ell_batch_size=batch_size)
    np.testing.assert_allclose(F, ref, rtol=1e-12)

    # Completely empty selection returns a zero matrix of the right shape
    cov_empty = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={
            ("g", "g"): (100, 200),
            ("g", "bbh"): (100, 200),
            ("bbh", "bbh"): (100, 200),
        },
    )
    F_empty = ct.fisher_from_spectra(jac, cov_empty, ell_batch_size=batch_size)
    np.testing.assert_array_equal(F_empty, np.zeros_like(ref))


def test_fisher_from_spectra_reusable_jacobian_and_noise_derivatives(
    ells: npt.NDArray, theta: dict
) -> None:
    """Reusable Jacobian with parameter-dependent noise matches dense reference."""
    rho = jax.numpy.array([[1.0, 0.6, 0.3], [0.6, 1.0, 0.4], [0.3, 0.4, 1.0]])
    ell = jax.numpy.asarray(ells, dtype=float)
    shape = 1.0 / (ell + 10.0) ** 2

    def noisy_cl_fn(th: dict) -> ct.Cl:
        amp = th["a"] * jax.numpy.array([1.0, 1.0, th["s"]])
        signal = shape[:, None, None] * (amp[:, None] * amp[None, :] * rho)
        noise = jax.numpy.broadcast_to(
            jax.numpy.array([1e-3 * th["s"], 2e-3, 5e-3 * th["a"][2]]),
            (len(ells), len(LABELS)),
        )
        return ct.Cl(signal=signal, noise=noise, ells=ell, labels=LABELS)

    for diff_noise in (True, False):
        jac = ct.jacobian(noisy_cl_fn, theta, differentiate_noise=diff_noise)
        cov_a = ct.GaussianCovariance(
            f_sky=0.4,
            pair_ell_ranges={("g", "g"): (10, 25), ("g", "bbh"): (3, 25)},
            pair_f_sky={("g", "bbh"): 0.2},
            footprint_model="nested",
        )
        cov_b = ct.GaussianCovariance(
            f_sky={"g": 0.3, "bbh": 0.8},
            ell_ranges={"bbh": (5, 20)},
        )
        np.testing.assert_allclose(
            ct.fisher_from_spectra(jac, cov_a),
            reference_spectra_fisher(
                noisy_cl_fn, theta, cov_a, ells, differentiate_noise=diff_noise
            ),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            ct.fisher_from_spectra(jac, cov_b, observables="g*"),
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
    jac = ct.jacobian(cl_fn, theta)
    bad_total = jac.total.at[4].set(0.0)
    bad_jac = jac._replace(total=bad_total)
    cov = ct.GaussianCovariance(
        f_sky=0.4,
        pair_ell_ranges={("g", "g"): (10, 25), ("g", "bbh"): (2, 25)},
    )
    with pytest.raises(ValueError, match=rf"ell = \[{float(ells[4])}\]"):
        ct.fisher_from_spectra(bad_jac, cov)


def test_format_path_and_path_names_dot_notation() -> None:
    from jax.tree_util import DictKey, FlattenedIndexKey, GetAttrKey, SequenceKey

    from corrtracers.params import format_path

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
    assert ct.path_names(tree) == (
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
    with pytest.raises(ValueError, match="pytree dict key"):
        ct.path_names({bad_key: 1.0})


def test_path_names_non_string_dict_key_raises() -> None:
    with pytest.raises(TypeError, match="pytree dict keys must be strings"):
        ct.path_names({1: 1.0})


def test_select_and_observables_single_bin_and_wildcard_globs(
    cl_fn: ClFn, theta: dict
) -> None:
    labels = ("g.0", "g.1", "bbh.0")
    np.testing.assert_array_equal(ct.select(labels, "g.0"), [True, False, False])
    np.testing.assert_array_equal(ct.select(labels, "g.*"), [True, True, False])
    jac = ct.jacobian(cl_fn, theta)
    cov = ct.GaussianCovariance(F_SKY)
    np.testing.assert_allclose(
        ct.fisher_from_jacobian(jac, cov, observables="g.0"),
        ct.fisher(sliced(cl_fn, ("g.0",)), theta, cov),
        rtol=1e-12,
    )


def test_gaussian_covariance_unknown_leaf_with_five_bins_raises() -> None:
    five_bins = tuple(f"g.{i}" for i in range(5))
    cov = ct.GaussianCovariance(0.4, ell_ranges={"g.5": (5, 20)})
    with pytest.raises(ValueError, match=r"g\.5"):
        cov.resolve_ell_ranges(five_bins)
